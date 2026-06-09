# -*- coding: utf-8 -*-

import json
import math
import os
import pickle
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.loss import BPRLoss


class E2LayerNorm(nn.Module):
    def __init__(self, features, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.weight * (x - mean) / (std + self.eps) + self.bias


class SublayerConnection(nn.Module):
    def __init__(self, hidden_size, dropout):
        super().__init__()
        self.norm = E2LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


class AuxiliarySublayerConnection(nn.Module):
    def __init__(self, hidden_size, dropout):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_in, x_out):
        return x_in + self.dropout(x_out)


class PositionwiseFeedForwardLight(nn.Module):
    def __init__(self, hidden_size, seq_len, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Linear(hidden_size, hidden_size)
        self.scale_w = nn.Parameter(torch.empty(seq_len, 1))
        self.dropout = nn.Dropout(dropout)
        self.init_weights()

    def init_weights(self):
        nn.init.xavier_normal_(self.w_1.weight)
        nn.init.xavier_normal_(self.scale_w)

    def forward(self, hidden):
        hidden = self.scale_w.unsqueeze(0) * self.w_1(hidden)
        activation = 0.5 * hidden * (
            1
            + torch.tanh(
                math.sqrt(2 / math.pi)
                * (hidden + 0.044715 * torch.pow(hidden, 3))
            )
        )
        return self.dropout(activation)


class AuxiliaryMultiHeadedAttentionLight(nn.Module):
    def __init__(self, heads, hidden_size, seq_len, dropout):
        super().__init__()
        if hidden_size % heads != 0:
            raise ValueError(
                f"hidden_size [{hidden_size}] should be divisible by attn_head [{heads}]."
            )
        self.size_head = hidden_size // heads
        self.num_heads = heads
        self.scale_w = nn.Parameter(torch.empty(heads, seq_len))
        self.linear_layer_b = nn.Linear(hidden_size, hidden_size)
        self.w_layer = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(p=dropout)
        self.init_weights()

    def init_weights(self):
        nn.init.xavier_normal_(self.scale_w)
        nn.init.xavier_normal_(self.linear_layer_b.weight)
        nn.init.xavier_normal_(self.w_layer.weight)
        if self.linear_layer_b.bias is not None:
            self.linear_layer_b.bias.data.zero_()
        if self.w_layer.bias is not None:
            self.w_layer.bias.data.zero_()

    def forward(self, q, k, v, k_b, mask=None):
        batch_size = q.shape[0]
        q, k, v = [
            x.view(batch_size, -1, self.num_heads, self.size_head).transpose(1, 2)
            for x in (q, k, v)
        ]
        k_b = self.linear_layer_b(k_b)
        k_b = k_b.view(batch_size, -1, self.num_heads, self.size_head).transpose(1, 2)

        corr = torch.matmul(q, k.transpose(-2, -1))
        corr = corr + torch.matmul(q, k_b.transpose(-2, -1))
        corr = corr / math.sqrt(q.size(-1))
        corr = corr * self.scale_w.unsqueeze(-1).unsqueeze(0)

        if mask is not None:
            attn_mask = (
                mask.unsqueeze(1)
                .repeat(1, mask.shape[1], 1)
                .unsqueeze(1)
                .repeat(1, corr.shape[1], 1, 1)
            )
            corr = corr.masked_fill(attn_mask == 0, -1e9)

        prob_attn = F.softmax(corr, dim=-1)
        prob_attn = self.dropout(prob_attn)
        hidden = torch.matmul(prob_attn, v)
        hidden = hidden.transpose(1, 2).contiguous()
        hidden = hidden.view(batch_size, -1, self.num_heads * self.size_head)
        return self.w_layer(hidden)


class AuxiliaryTransformerBlock(nn.Module):
    def __init__(self, hidden_size, attn_heads, seq_len, dropout):
        super().__init__()
        self.auxiliary_attention = AuxiliaryMultiHeadedAttentionLight(
            heads=attn_heads,
            hidden_size=hidden_size,
            seq_len=seq_len,
            dropout=dropout,
        )
        self.feed_forward = PositionwiseFeedForwardLight(
            hidden_size=hidden_size, seq_len=seq_len, dropout=dropout
        )
        self.input_sublayer = AuxiliarySublayerConnection(
            hidden_size=hidden_size, dropout=dropout
        )
        self.output_sublayer = SublayerConnection(hidden_size=hidden_size, dropout=dropout)
        self.dropout = nn.Dropout(p=dropout)
        self.norm_img = E2LayerNorm(hidden_size)
        self.norm_title = E2LayerNorm(hidden_size)

    def forward(self, hidden_img, hidden_title, mask):
        hidden_img_norm = self.norm_img(hidden_img)
        hidden_title_norm = self.norm_title(hidden_title)
        hidden = self.auxiliary_attention(
            hidden_img_norm,
            hidden_img_norm,
            hidden_img_norm,
            hidden_title_norm,
            mask,
        )
        hidden = self.input_sublayer(hidden_img, hidden)
        hidden = self.output_sublayer(hidden, self.feed_forward)
        return self.dropout(hidden)


class GlobalLocalFuse(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.linear_one = nn.Linear(hidden_size, hidden_size, bias=True)
        self.linear_two = nn.Linear(hidden_size, hidden_size, bias=True)
        self.linear_three = nn.Linear(hidden_size, 1, bias=False)
        self.linear_transform = nn.Linear(hidden_size * 2, hidden_size, bias=True)
        self.init_weights()

    def init_weights(self):
        nn.init.xavier_normal_(self.linear_one.weight)
        nn.init.xavier_normal_(self.linear_two.weight)
        nn.init.xavier_normal_(self.linear_three.weight)
        nn.init.xavier_normal_(self.linear_transform.weight)
        for layer in (self.linear_one, self.linear_two, self.linear_transform):
            if layer.bias is not None:
                layer.bias.data.zero_()

    def forward(self, seq_rep, mask, seq_len):
        batch_index = torch.arange(seq_rep.size(0), device=seq_rep.device)
        ht = seq_rep[batch_index, seq_len - 1, :]
        q1 = self.linear_one(ht).view(ht.shape[0], 1, ht.shape[1])
        q2 = self.linear_two(seq_rep)
        alpha = self.linear_three(torch.sigmoid(q1 + q2))
        a = torch.sum(alpha * seq_rep * mask.unsqueeze(-1), dim=1)
        return self.linear_transform(torch.cat([a, ht], dim=1))


class ImgTitleFuseRec(nn.Module):
    def __init__(self, hidden_size, attn_heads, seq_len, dropout, n_blocks, fuse_gl):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                AuxiliaryTransformerBlock(hidden_size, attn_heads, seq_len, dropout)
                for _ in range(n_blocks)
            ]
        )
        self.fuse_gl = GlobalLocalFuse(hidden_size) if fuse_gl else None

    def forward(self, img_rep, title_rep, mask, seq_len):
        for block in self.blocks:
            img_rep = block(img_rep, title_rep, mask)
        if self.fuse_gl is not None:
            return self.fuse_gl(img_rep, mask, seq_len)

        batch_index = torch.arange(img_rep.size(0), device=img_rep.device)
        return img_rep[batch_index, seq_len - 1, :]


class LinearPred(nn.Module):
    def __init__(self, hidden_size, nums_item):
        super().__init__()
        self.pred_linear = nn.Linear(hidden_size, nums_item, bias=False)
        nn.init.xavier_uniform_(self.pred_linear.weight)

    def forward(self, rep_seq):
        return self.pred_linear(rep_seq)


class E2ImgRec(SequentialRecommender):
    r"""RecBole-compatible E2ImgRec.

    E2ImgRec consumes pretrained image and title/item-text embeddings for every
    item. The original repository trains with a Lightning data pipeline over
    pickled ASIN sequences. This implementation keeps RecBole's standard
    sequential interactions and maps external feature rows to RecBole internal
    item ids at model initialization.
    """

    def __init__(self, config, dataset):
        super().__init__(config, dataset)

        self.hidden_size = int(config["hidden_size"] or 768)
        self.attn_head = int(config["attn_head"] or config["n_heads"] or 16)
        self.n_blocks = int(config["n_blocks"] or config["n_layers"] or 1)
        self.dropout_prob = float(
            config["dropout"]
            if config["dropout"] is not None
            else config["hidden_dropout_prob"]
            if config["hidden_dropout_prob"] is not None
            else 0.8
        )
        self.loss_type = config["loss_type"] or "CE"
        self.initializer_range = float(config["initializer_range"] or 0.02)

        self.emb_img_train = self._as_bool(config["emb_img_train"], True)
        self.emb_title_train = self._as_bool(config["emb_title_train"], True)
        self.use_kl_loss = self._as_bool(config["use_kl_loss"], True)
        self.use_l2_reg_loss = self._as_bool(config["use_l2_reg_loss"], True)
        self.use_alignment_loss = self._as_bool(config["use_alignment_loss"], True)
        self.kl_loss_weight = float(config["kl_loss_weight"] or 0.05)
        self.l2_loss_weight = float(config["l2_loss_weight"] or 0.001)
        self.alignment_loss_weight = float(config["alignment_loss_weight"] or 0.001)
        self.fuse_gl_flag = self._as_bool(config["fuse_gl_flag"], False)

        image_weight = self._load_modal_weight(config, dataset, "image")
        title_weight = self._load_modal_weight(config, dataset, "title")
        self.image_feature_size = image_weight.size(1)
        self.title_feature_size = title_weight.size(1)

        image_feature_size = config["image_feature_size"]
        if image_feature_size is not None and int(image_feature_size) != self.image_feature_size:
            raise ValueError(
                f"image_feature_size={image_feature_size}, but loaded image feature "
                f"dimension is {self.image_feature_size}."
            )
        title_feature_size = config["title_feature_size"]
        if title_feature_size is not None and int(title_feature_size) != self.title_feature_size:
            raise ValueError(
                f"title_feature_size={title_feature_size}, but loaded title feature "
                f"dimension is {self.title_feature_size}."
            )

        self.item_emb_img = nn.Embedding.from_pretrained(
            image_weight, freeze=not self.emb_img_train, padding_idx=0
        )
        self.item_emb_title = nn.Embedding.from_pretrained(
            title_weight, freeze=not self.emb_title_train, padding_idx=0
        )

        self.image_projection = self._build_projection(self.image_feature_size)
        self.title_projection = self._build_projection(self.title_feature_size)
        self.seq_rep_model = ImgTitleFuseRec(
            hidden_size=self.hidden_size,
            attn_heads=self.attn_head,
            seq_len=self.max_seq_length,
            dropout=self.dropout_prob,
            n_blocks=self.n_blocks,
            fuse_gl=self.fuse_gl_flag,
        )
        self.pred_layer = LinearPred(self.hidden_size, self.n_items)

        if self.loss_type == "BPR":
            self.loss_fct = BPRLoss()
        elif self.loss_type == "CE":
            self.loss_fct = nn.CrossEntropyLoss()
        else:
            raise NotImplementedError("Make sure 'loss_type' in ['BPR', 'CE']!")

        self.pos_item_for_alignment = self._load_pairs_freq(config, dataset)

    def _as_bool(self, value, default):
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.lower() in {"1", "true", "yes", "y"}
        return bool(value)

    def _build_projection(self, feature_size):
        if feature_size == self.hidden_size:
            return nn.Identity()
        projection = nn.Linear(feature_size, self.hidden_size)
        projection.weight.data.normal_(mean=0.0, std=self.initializer_range)
        if projection.bias is not None:
            projection.bias.data.zero_()
        return projection

    def _resolve_feature_path(self, config, modality):
        explicit_path = config[f"{modality}_feature_path"]
        if explicit_path:
            return explicit_path

        legacy_key = "emb_img_model" if modality == "image" else "emb_title_model"
        legacy_path = config[legacy_key]
        if legacy_path:
            return os.path.join(config["data_path"], legacy_path)

        suffix = config[f"{modality}_suffix"]
        if not suffix:
            suffix = "img_emb_clip_vit_large_patch14.pt" if modality == "image" else (
                "title_emb_clip_vit_large_patch14_len10.pt"
            )
        return os.path.join(config["data_path"], suffix)

    def _load_modal_weight(self, config, dataset, modality):
        path = self._resolve_feature_path(config, modality)
        if not os.path.isfile(path):
            raise ValueError(
                f"{modality}_feature_path [{path}] does not exist. "
                f"Set {modality}_feature_path in the config."
            )

        source = self._load_feature_source(path)
        mapped_weight = self._map_feature_source(source, config, dataset, modality, path)
        return mapped_weight.float().contiguous()

    def _load_feature_source(self, path):
        lower_path = path.lower()
        if lower_path.endswith((".pt", ".pth")):
            source = torch.load(path, map_location="cpu")
            if isinstance(source, dict):
                for key in ("feat", "features", "embedding", "embeddings", "weight"):
                    if key in source:
                        source = source[key]
                        break
            return self._as_tensor_or_mapping(source, path)

        if lower_path.endswith((".pkl", ".pickle")):
            with open(path, "rb") as file:
                source = pickle.load(file)
            return self._as_tensor_or_mapping(source, path)

        if lower_path.endswith(".json"):
            with open(path, "r", encoding="utf-8") as file:
                return json.load(file)

        source = np.load(path, allow_pickle=True)
        if isinstance(source, np.lib.npyio.NpzFile):
            keys = list(source.keys())
            if not keys:
                raise ValueError(f"NPZ feature file [{path}] is empty.")
            source = source[keys[0]]
        return self._as_tensor_or_mapping(source, path)

    def _as_tensor_or_mapping(self, source, path):
        if isinstance(source, torch.Tensor):
            return source.detach().cpu().float()
        if isinstance(source, np.ndarray):
            if source.dtype == object and source.shape == ():
                return self._as_tensor_or_mapping(source.item(), path)
            return torch.from_numpy(source).float()
        if isinstance(source, dict):
            for key in ("feat", "features", "embedding", "embeddings", "weight"):
                if key in source and not isinstance(source[key], dict):
                    return self._as_tensor_or_mapping(source[key], path)
            return source
        if isinstance(source, (list, tuple)):
            return torch.as_tensor(source, dtype=torch.float32)
        raise ValueError(f"Unsupported feature object in [{path}]: {type(source)}.")

    def _pool_feature_tensor(self, feature, config, modality, path):
        feature = torch.as_tensor(feature, dtype=torch.float32)
        if feature.dim() == 3:
            pooling = (
                config[f"{modality}_feature_pooling"]
                or config["feature_pooling"]
                or "first"
            )
            if pooling in {"first", "cls"}:
                feature = feature[:, 0, :]
            elif pooling == "mean":
                feature = feature.mean(dim=1)
            else:
                raise ValueError(
                    f"Unsupported {modality}_feature_pooling [{pooling}] for [{path}]. "
                    "Use 'first', 'cls', or 'mean'."
                )
        if feature.dim() != 2:
            raise ValueError(
                f"{modality} feature file [{path}] should be 2-D or 3-D, got {feature.shape}."
            )
        return feature

    def _map_feature_source(self, source, config, dataset, modality, path):
        if isinstance(source, dict):
            return self._map_feature_dict(source, config, dataset, modality, path)

        feature = self._pool_feature_tensor(source, config, modality, path)
        feature_id_map = self._load_feature_id_map(config, modality)
        index_to_raw = self._load_index_to_raw_id(config)

        feature_index_offset = config[f"{modality}_feature_index_offset"]
        if feature_index_offset is None:
            feature_index_offset = config["feature_index_offset"] or 0
        feature_index_offset = int(feature_index_offset)

        mapped_weight = torch.zeros(self.n_items, feature.size(1), dtype=torch.float32)
        missing = 0
        id_tokens = dataset.field2id_token[self.ITEM_ID]
        for internal_id, token in enumerate(id_tokens):
            token = self._normalize_token(token)
            if token == "[PAD]":
                continue

            source_id = self._source_index(
                token,
                internal_id,
                feature_index_offset,
                feature_id_map,
                index_to_raw,
            )
            if source_id is not None and 0 <= source_id < feature.size(0):
                mapped_weight[internal_id] = feature[source_id]
            else:
                missing += 1

        self._log_missing_features(missing, modality, path)
        return mapped_weight

    def _map_feature_dict(self, source, config, dataset, modality, path):
        first_value = next(iter(source.values()))
        first_tensor = torch.as_tensor(first_value, dtype=torch.float32)
        if first_tensor.dim() > 1:
            pooling = (
                config[f"{modality}_feature_pooling"]
                or config["feature_pooling"]
                or "mean"
            )
            if pooling in {"first", "cls"}:
                first_tensor = first_tensor[0]
            elif pooling == "mean":
                first_tensor = first_tensor.mean(dim=0)
            else:
                first_tensor = first_tensor.reshape(-1)
        feature_size = first_tensor.numel()

        index_to_raw = self._load_index_to_raw_id(config)
        mapped_weight = torch.zeros(self.n_items, feature_size, dtype=torch.float32)
        missing = 0
        id_tokens = dataset.field2id_token[self.ITEM_ID]
        for internal_id, token in enumerate(id_tokens):
            token = self._normalize_token(token)
            if token == "[PAD]":
                continue
            value = self._lookup_mapping_value(source, token, index_to_raw)
            if value is None:
                missing += 1
                continue
            value = torch.as_tensor(value, dtype=torch.float32)
            if value.dim() > 1:
                value = value.mean(dim=0)
            value = value.reshape(-1)
            if value.numel() != feature_size:
                raise ValueError(
                    f"{modality} feature dim for item token [{token}] is {value.numel()}, "
                    f"expected {feature_size} from [{path}]."
                )
            mapped_weight[internal_id] = value

        self._log_missing_features(missing, modality, path)
        return mapped_weight

    def _load_feature_id_map(self, config, modality):
        path = (
            config[f"{modality}_feature_id_mapping_path"]
            or config["item_feature_id_mapping_path"]
        )
        if not path:
            return {}
        if not os.path.isfile(path):
            raise ValueError(f"Feature id mapping file [{path}] does not exist.")

        lower_path = path.lower()
        if lower_path.endswith((".pkl", ".pickle")):
            with open(path, "rb") as file:
                mapping = pickle.load(file)
        elif lower_path.endswith(".json"):
            with open(path, "r", encoding="utf-8") as file:
                mapping = json.load(file)
        else:
            mapping = {}
            with open(path, "r", encoding="utf-8") as file:
                for line in file:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 2:
                        mapping[parts[0]] = parts[1]
        return {self._normalize_token(k): int(v) for k, v in mapping.items()}

    def _load_index_to_raw_id(self, config):
        mapping_path = config["item_id_mapping_path"]
        if not mapping_path:
            data_path = config["data_path"]
            if not data_path:
                return {}
            dataset_name = str(config["dataset"]).split("/")[-1]
            mapping_path = os.path.join(data_path, f"{dataset_name}.item2index")
        if not os.path.isfile(mapping_path):
            return {}

        index_to_raw = {}
        with open(mapping_path, "r", encoding="utf-8") as file:
            for line in file:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                raw_id, mapped_id = parts[0], parts[1]
                index_to_raw[mapped_id] = raw_id
        return index_to_raw

    def _lookup_mapping_value(self, mapping, token, index_to_raw):
        keys = [token]
        if token in index_to_raw:
            keys.append(index_to_raw[token])
        try:
            keys.append(int(token))
        except (TypeError, ValueError):
            pass
        for key in keys:
            if key in mapping:
                return mapping[key]
        return None

    def _source_index(self, token, internal_id, offset, feature_id_map, index_to_raw):
        raw_token = index_to_raw.get(token)
        for key in (token, raw_token):
            if key is not None and key in feature_id_map:
                return feature_id_map[key]

        numeric_token = token.split("-")[-1] if "-" in token else token
        try:
            return int(numeric_token) + offset
        except (TypeError, ValueError):
            return internal_id - 1 + offset

    def _normalize_token(self, token):
        if isinstance(token, bytes):
            return token.decode("utf-8")
        return str(token)

    def _log_missing_features(self, missing, modality, path):
        if missing:
            self.logger.warning(
                f"{missing} {modality} feature rows were missing when loading [{path}]. "
                "Check item_id_mapping_path, item_feature_id_mapping_path, and "
                f"{modality}_feature_index_offset."
            )

    def _load_pairs_freq(self, config, dataset):
        path = config["pairs_freq_path"]
        if not path:
            return None
        if not os.path.isfile(path):
            raise ValueError(f"pairs_freq_path [{path}] does not exist.")

        feature_id_map = self._load_feature_id_map(config, "image")
        if not feature_id_map:
            self.logger.warning(
                "pairs_freq_path is set but item_feature_id_mapping_path is empty; "
                "alignment loss is disabled."
            )
            return None

        with open(path, "rb") as file:
            pairs_freq = pickle.load(file)

        source_to_internal = {}
        index_to_raw = self._load_index_to_raw_id(config)
        id_tokens = dataset.field2id_token[self.ITEM_ID]
        for internal_id, token in enumerate(id_tokens):
            token = self._normalize_token(token)
            if token == "[PAD]":
                continue
            source_id = self._source_index(token, internal_id, 0, feature_id_map, index_to_raw)
            if source_id is not None:
                source_to_internal[int(source_id)] = internal_id

        pos_items = torch.arange(self.n_items, dtype=torch.long)
        for source_id, candidates in pairs_freq.items():
            internal_id = source_to_internal.get(int(source_id))
            if internal_id is None or not candidates:
                continue

            candidate_ids = []
            weights = []
            for candidate_id, weight in candidates:
                mapped_id = source_to_internal.get(int(candidate_id))
                if mapped_id is not None:
                    candidate_ids.append(mapped_id)
                    weights.append(float(weight))
            if not candidate_ids:
                continue
            chosen = random.choices(candidate_ids, weights=weights, k=1)[0]
            pos_items[internal_id] = chosen

        return pos_items

    def forward(self, item_seq, item_seq_len, image_noise=False):
        mask = item_seq.ne(0).float()
        img_rep = self.item_emb_img(item_seq)
        title_rep = self.item_emb_title(item_seq)
        if image_noise:
            img_rep = img_rep + torch.randn_like(img_rep)
        img_rep = self.image_projection(img_rep)
        title_rep = self.title_projection(title_rep)
        return self.seq_rep_model(img_rep, title_rep, mask, item_seq_len)

    def _logits(self, seq_output):
        return self.pred_layer(seq_output)

    def _regularization_loss(self, interaction, logits):
        loss = logits.new_tensor(0.0)

        if self.use_kl_loss and self.kl_loss_weight > 0:
            item_seq = interaction[self.ITEM_SEQ]
            item_seq_len = interaction[self.ITEM_SEQ_LEN]
            seq_output_aug = self.forward(item_seq, item_seq_len, image_noise=True)
            logits_aug = self._logits(seq_output_aug)
            log_prob = F.log_softmax(logits, dim=-1)
            log_prob_aug = F.log_softmax(logits_aug, dim=-1)
            kl_loss = F.kl_div(
                log_prob, log_prob_aug, log_target=True, reduction="batchmean"
            )
            loss = loss + self.kl_loss_weight * torch.exp(kl_loss)

        if self.use_l2_reg_loss and self.l2_loss_weight > 0:
            loss = loss + self.l2_loss_weight * torch.log(
                torch.norm(self.item_emb_img.weight, p=2).clamp_min(1e-12)
            )

        if (
            self.use_alignment_loss
            and self.alignment_loss_weight > 0
            and self.pos_item_for_alignment is not None
        ):
            pos_items = self.pos_item_for_alignment.to(self.item_emb_img.weight.device)
            items_emb = self.item_emb_img.weight[1:, :]
            pos_items_emb = self.item_emb_img(pos_items[1:])
            align_loss = torch.norm(items_emb - pos_items_emb, dim=-1).mean().pow(2)
            loss = loss + self.alignment_loss_weight * torch.log(
                align_loss.clamp_min(1e-12)
            )

        return loss

    def calculate_loss(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        logits = self._logits(seq_output)
        pos_items = interaction[self.POS_ITEM_ID]

        if self.loss_type == "BPR":
            neg_items = interaction[self.NEG_ITEM_ID]
            pos_score = logits.gather(1, pos_items.view(-1, 1)).squeeze(1)
            neg_score = logits.gather(1, neg_items.view(-1, 1)).squeeze(1)
            loss = self.loss_fct(pos_score, neg_score)
        else:
            loss = self.loss_fct(logits, pos_items)

        return loss + self._regularization_loss(interaction, logits)

    def predict(self, interaction):
        scores = self.full_sort_predict(interaction)
        test_item = interaction[self.ITEM_ID]
        return scores.gather(1, test_item.view(-1, 1)).squeeze(1)

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        return self._logits(seq_output)
