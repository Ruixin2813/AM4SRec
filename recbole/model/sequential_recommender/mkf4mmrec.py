# -*- coding: utf-8 -*-

import ast
import json
import os
import pickle

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.layers import TransformerEncoder
from recbole.model.loss import BPRLoss


class MKF4MMRec(SequentialRecommender):
    r"""RecBole-compatible MKF4MMRec.

    The upstream ``MKF4MMRec-main`` repository is an empirical multimodal
    recommendation framework built around modality knockout settings rather
    than a single RecBole sequential model class. This implementation keeps the
    framework's core input contract:

    * item ids in the interaction file are re-indexed and aligned with feature
      rows;
    * image/text embeddings are loaded from ``image_feat.npy`` and
      ``text_feat.npy`` or compatible tensor/mapping files;
    * each modality can be kept, zeroed, averaged, noised, shuffled, or disabled
      to reproduce knockout experiments.

    The recommender itself is a SASRec-style next-item encoder with a gated
    ID/text/image item representation.
    """

    def __init__(self, config, dataset):
        super().__init__(config, dataset)

        self.n_layers = int(config["n_layers"])
        self.n_heads = int(config["n_heads"])
        self.hidden_size = int(config["hidden_size"])
        self.inner_size = int(config["inner_size"])
        self.hidden_dropout_prob = float(config["hidden_dropout_prob"])
        self.attn_dropout_prob = float(config["attn_dropout_prob"])
        self.hidden_act = config["hidden_act"]
        self.layer_norm_eps = float(config["layer_norm_eps"])
        self.initializer_range = float(config["initializer_range"])
        self.loss_type = config["loss_type"]

        self.score_temperature = float(config["score_temperature"] or 1.0)
        self.use_mm = _as_bool(config["is_use_mm"], True)
        self.modal_feature_trainable = _as_bool(
            config["modal_feature_trainable"], False
        )
        self.use_id_embedding = _as_bool(config["use_id_embedding"], True)
        self.normalize_scores = _as_bool(config["normalize_scores"], False)
        self.feature_dropout_prob = float(config["feature_dropout_prob"] or 0.0)
        self.fusion_type = str(config["fusion_type"] or "gated").lower()
        self.auxiliary_loss_weight = float(config["auxiliary_loss_weight"] or 0.0)

        self.modalities = (
            self._parse_feature_cols(config["feature_cols"]) if self.use_mm else []
        )
        modal_weights = {}
        self.feature_masks = {}
        for modality in self.modalities:
            weight, mask = self._load_modal_weight(config, dataset, modality)
            self._check_feature_size(config, modality, weight.size(1))
            modal_weights[modality] = weight
            self.feature_masks[modality] = mask

        self.item_embedding = nn.Embedding(
            self.n_items, self.hidden_size, padding_idx=0
        )
        self.position_embedding = nn.Embedding(self.max_seq_length, self.hidden_size)
        self.trm_encoder = TransformerEncoder(
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            hidden_size=self.hidden_size,
            inner_size=self.inner_size,
            hidden_dropout_prob=self.hidden_dropout_prob,
            attn_dropout_prob=self.attn_dropout_prob,
            hidden_act=self.hidden_act,
            layer_norm_eps=self.layer_norm_eps,
        )

        self.modal_embeddings = nn.ModuleDict()
        self.modal_transforms = nn.ModuleDict()
        self.modal_layer_norms = nn.ModuleDict()
        for modality, weight in modal_weights.items():
            trainable = self._feature_trainable(config, modality)
            self.modal_embeddings[modality] = nn.Embedding.from_pretrained(
                weight, freeze=not trainable, padding_idx=0
            )
            self.modal_transforms[modality] = nn.Linear(weight.size(1), self.hidden_size)
            self.modal_layer_norms[modality] = nn.LayerNorm(
                self.hidden_size, eps=self.layer_norm_eps
            )

        if self.modalities:
            self.modal_gate = nn.Linear(self.hidden_size * 2, 1)
            if self.fusion_type == "concat":
                self.fusion_layer = nn.Sequential(
                    nn.Linear(self.hidden_size * 2, self.hidden_size),
                    nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps),
                    nn.GELU(),
                    nn.Dropout(self.hidden_dropout_prob),
                )
            else:
                self.fusion_gate = nn.Linear(self.hidden_size * 2, self.hidden_size)
                self.fusion_layer = nn.LayerNorm(
                    self.hidden_size, eps=self.layer_norm_eps
                )
            self.modal_output_norm = nn.LayerNorm(
                self.hidden_size, eps=self.layer_norm_eps
            )

        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.dropout = nn.Dropout(self.hidden_dropout_prob)

        if self.loss_type == "BPR":
            self.loss_fct = BPRLoss()
        elif self.loss_type == "CE":
            self.loss_fct = nn.CrossEntropyLoss()
        else:
            raise NotImplementedError("Make sure 'loss_type' in ['BPR', 'CE']!")

        self.apply(self._init_weights)
        with torch.no_grad():
            for modality, weight in modal_weights.items():
                self.modal_embeddings[modality].weight.copy_(weight)
                self.modal_embeddings[modality].weight[0].fill_(0.0)
            self.item_embedding.weight[0].fill_(0.0)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def _feature_trainable(self, config, modality):
        value = _config_alias(config, self._modality_aliases(modality, "feature_trainable"))
        return _as_bool(value, self.modal_feature_trainable)

    def _check_feature_size(self, config, modality, actual_size):
        expected_size = _config_alias(config, self._modality_aliases(modality, "feature_size"))
        if expected_size is not None and int(expected_size) != actual_size:
            raise ValueError(
                f"{modality}_feature_size={expected_size}, but loaded "
                f"{modality} feature dim is {actual_size}."
            )

    def _parse_feature_cols(self, feature_cols):
        if feature_cols is None:
            return ["image", "text"]
        if isinstance(feature_cols, str):
            try:
                parsed = ast.literal_eval(feature_cols)
                feature_cols = parsed if isinstance(parsed, (list, tuple)) else feature_cols
            except (SyntaxError, ValueError):
                pass
        if isinstance(feature_cols, str):
            feature_cols = [col.strip() for col in feature_cols.split(",")]

        modalities = []
        for col in feature_cols:
            if not col:
                continue
            col = str(col).lower()
            if col in {"img", "vision", "visual"}:
                col = "image"
            if col not in modalities:
                modalities.append(col)
        if not modalities:
            raise ValueError("feature_cols must contain at least one modality.")
        return modalities

    def _modality_aliases(self, modality, suffix):
        aliases = [f"{modality}_{suffix}"]
        if modality == "image":
            aliases.extend([f"img_{suffix}", f"vision_{suffix}", f"visual_{suffix}"])
        return aliases

    def _resolve_feature_path(self, config, modality):
        explicit_path = _config_alias(
            config, self._modality_aliases(modality, "feature_path")
        )
        if explicit_path:
            return explicit_path

        suffix = _config_alias(config, self._modality_aliases(modality, "suffix"))
        if suffix:
            return os.path.join(config["data_path"], suffix)

        dataset_name = str(config["dataset"]).split("/")[-1]
        if modality == "image":
            default_names = [
                f"image_{dataset_name}.npy",
                "image_feat.npy",
                "image.npy",
                "img_feat.pt",
                "image_emb_15.pkl",
            ]
        elif modality == "text":
            default_names = [
                f"text_{dataset_name}.npy",
                "text_feat.npy",
                "text.npy",
                "text_feat.pt",
                "desc_emb.pkl",
            ]
        else:
            default_names = [
                f"{modality}_{dataset_name}.npy",
                f"{modality}_feat.npy",
                f"{modality}.npy",
                f"{modality}_feat.pt",
            ]

        for name in default_names:
            path = os.path.join(config["data_path"], name)
            if os.path.isfile(path):
                return path
        return os.path.join(config["data_path"], default_names[0])

    def _load_modal_weight(self, config, dataset, modality):
        path = self._resolve_feature_path(config, modality)
        if not os.path.isfile(path):
            raise ValueError(
                f"{modality}_feature_path [{path}] does not exist. Set "
                f"{modality}_feature_path or {modality}_suffix in the config."
            )
        source = self._load_feature_source(path)
        weight, mask = self._map_feature_source(source, config, dataset, modality, path)
        weight = self._apply_knockout(config, weight, mask, modality)
        return weight.float().contiguous(), mask.bool().contiguous()

    def _load_feature_source(self, path):
        lower_path = path.lower()
        if lower_path.endswith((".pt", ".pth")):
            source = torch.load(path, map_location="cpu")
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

    def _map_feature_source(self, source, config, dataset, modality, path):
        if isinstance(source, dict):
            return self._map_feature_dict(source, config, dataset, modality, path)

        feature = self._pool_feature_tensor(source, config, modality, path)
        feature_id_map = self._load_feature_id_map(config, modality)
        index_to_raw = self._load_index_to_raw_id(config)
        feature_index_offset = self._feature_index_offset(config, modality)

        mapped_weight = torch.zeros(self.n_items, feature.size(1), dtype=torch.float32)
        mapped_mask = torch.zeros(self.n_items, dtype=torch.bool)
        missing = 0
        for internal_id, token in enumerate(dataset.field2id_token[self.ITEM_ID]):
            token = self._normalize_token(token)
            if token == "[PAD]":
                continue
            source_id = self._source_index(
                token, internal_id, feature_index_offset, feature_id_map, index_to_raw
            )
            if source_id is not None and 0 <= source_id < feature.size(0):
                mapped_weight[internal_id] = feature[source_id]
                mapped_mask[internal_id] = True
            else:
                missing += 1

        self._log_missing_features(missing, modality, path)
        return mapped_weight, mapped_mask

    def _map_feature_dict(self, source, config, dataset, modality, path):
        if not source:
            raise ValueError(f"{modality} feature dict [{path}] is empty.")

        sample_tensor = self._pool_dict_value(next(iter(source.values())), config, modality)
        feature_size = sample_tensor.numel()
        index_to_raw = self._load_index_to_raw_id(config)

        mapped_weight = torch.zeros(self.n_items, feature_size, dtype=torch.float32)
        mapped_mask = torch.zeros(self.n_items, dtype=torch.bool)
        missing = 0
        for internal_id, token in enumerate(dataset.field2id_token[self.ITEM_ID]):
            token = self._normalize_token(token)
            if token == "[PAD]":
                continue
            value = self._lookup_mapping_value(source, token, index_to_raw)
            if value is None:
                missing += 1
                continue
            value = self._pool_dict_value(value, config, modality)
            if value.numel() != feature_size:
                raise ValueError(
                    f"{modality} feature dim for item token [{token}] is "
                    f"{value.numel()}, expected {feature_size} from [{path}]."
                )
            mapped_weight[internal_id] = value
            mapped_mask[internal_id] = True

        self._log_missing_features(missing, modality, path)
        return mapped_weight, mapped_mask

    def _pool_feature_tensor(self, feature, config, modality, path):
        feature = torch.as_tensor(feature, dtype=torch.float32)
        if feature.dim() > 2:
            pooling = self._feature_pooling(config, modality, "mean")
            feature = feature.reshape(feature.size(0), -1, feature.size(-1))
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
                f"{modality} feature file [{path}] should be 2-D or higher, "
                f"got {feature.shape}."
            )
        return feature

    def _pool_dict_value(self, value, config, modality):
        value = torch.as_tensor(value, dtype=torch.float32)
        if value.dim() > 1:
            value = value.reshape(-1, value.size(-1))
            pooling = self._feature_pooling(config, modality, "mean")
            if pooling in {"first", "cls"}:
                value = value[0]
            elif pooling == "mean":
                value = value.mean(dim=0)
            else:
                value = value.reshape(-1)
        return value.reshape(-1)

    def _feature_pooling(self, config, modality, default):
        pooling = _config_alias(
            config, self._modality_aliases(modality, "feature_pooling")
        )
        return pooling or config["feature_pooling"] or default

    def _feature_index_offset(self, config, modality):
        offset = _config_alias(
            config, self._modality_aliases(modality, "feature_index_offset")
        )
        if offset is None:
            offset = config["feature_index_offset"] or 0
        return int(offset)

    def _load_feature_id_map(self, config, modality):
        path = _config_alias(
            config, self._modality_aliases(modality, "feature_id_mapping_path")
        )
        path = path or config["item_feature_id_mapping_path"]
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
                "Check item_id_mapping_path, item_feature_id_mapping_path, "
                f"{modality}_feature_id_mapping_path, and feature_index_offset."
            )

    def _apply_knockout(self, config, weight, mask, modality):
        mode = _config_alias(config, self._modality_aliases(modality, "knockout"))
        mode = mode or config["modality_knockout"] or "none"
        mode = str(mode).lower()
        if mode in {"none", "keep", "false", "0"}:
            return weight

        valid_mask = mask.clone()
        if valid_mask.numel() > 0:
            valid_mask[0] = False
        valid = weight[valid_mask]
        if valid.numel() == 0:
            return torch.zeros_like(weight)

        knocked = weight.clone()
        if mode in {"zero", "zeros", "disable", "drop"}:
            knocked[valid_mask] = 0.0
        elif mode in {"one", "ones", "constant"}:
            knocked[valid_mask] = 1.0
        elif mode in {"mean", "avg", "average"}:
            knocked[valid_mask] = valid.mean(dim=0, keepdim=True)
        elif mode in {"noise", "random", "rand"}:
            std = valid.std(dim=0, keepdim=True).clamp_min(1e-6)
            mean = valid.mean(dim=0, keepdim=True)
            knocked[valid_mask] = torch.randn_like(valid) * std + mean
        elif mode in {"shuffle", "permute"}:
            perm = torch.randperm(valid.size(0))
            knocked[valid_mask] = valid[perm]
        else:
            raise ValueError(
                f"Unsupported {modality}_knockout [{mode}]. Use one of "
                "none, zero, one, mean, noise, shuffle, disable."
            )
        knocked[0].fill_(0.0)
        return knocked

    def _modal_item_embedding(self, item_ids):
        modal_outputs = []
        for modality in self.modalities:
            modal_emb = self.modal_embeddings[modality](item_ids)
            modal_emb = self.modal_transforms[modality](modal_emb)
            modal_emb = self.modal_layer_norms[modality](modal_emb)
            modal_outputs.append(modal_emb)

        if not modal_outputs:
            return None

        modal_stack = torch.stack(modal_outputs, dim=-2)
        if self.training and self.feature_dropout_prob > 0 and len(modal_outputs) > 1:
            keep_prob = 1.0 - self.feature_dropout_prob
            keep = torch.rand(
                modal_stack.shape[:-1], device=modal_stack.device
            ).lt(keep_prob)
            all_dropped = ~keep.any(dim=-1, keepdim=True)
            keep = torch.where(all_dropped, torch.ones_like(keep), keep)
            modal_stack = modal_stack * keep.unsqueeze(-1)
        return modal_stack

    def _fuse_item_embedding(self, item_ids):
        id_emb = self.item_embedding(item_ids)
        if not self.modalities:
            return id_emb

        modal_stack = self._modal_item_embedding(item_ids)
        if modal_stack is None:
            return id_emb

        id_for_gate = id_emb.unsqueeze(-2).expand_as(modal_stack)
        gate_input = torch.cat([id_for_gate, modal_stack], dim=-1)
        modal_weight = F.softmax(self.modal_gate(gate_input).squeeze(-1), dim=-1)
        mm_emb = torch.sum(modal_stack * modal_weight.unsqueeze(-1), dim=-2)
        mm_emb = self.modal_output_norm(mm_emb)

        if not self.use_id_embedding:
            return mm_emb
        if self.fusion_type == "concat":
            return self.fusion_layer(torch.cat([id_emb, mm_emb], dim=-1))
        if self.fusion_type == "sum":
            return self.fusion_layer(id_emb + mm_emb)

        gate = torch.sigmoid(self.fusion_gate(torch.cat([id_emb, mm_emb], dim=-1)))
        return self.fusion_layer(id_emb + gate * mm_emb)

    def _all_item_embedding(self):
        item_ids = torch.arange(self.n_items, device=self.device)
        return self._fuse_item_embedding(item_ids)

    def _add_position_embedding(self, item_seq, item_emb):
        position_ids = torch.arange(
            item_seq.size(1), dtype=torch.long, device=item_seq.device
        )
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)
        input_emb = item_emb + self.position_embedding(position_ids)
        input_emb = self.LayerNorm(input_emb)
        return self.dropout(input_emb)

    def forward(self, item_seq, item_seq_len):
        item_emb = self._fuse_item_embedding(item_seq)
        input_emb = self._add_position_embedding(item_seq, item_emb)
        extended_attention_mask = self.get_attention_mask(item_seq)
        trm_output = self.trm_encoder(
            input_emb, extended_attention_mask, output_all_encoded_layers=True
        )
        output = trm_output[-1]
        return self.gather_indexes(output, item_seq_len - 1)

    def _score_with_items(self, seq_output, item_emb):
        if self.normalize_scores:
            seq_output = F.normalize(seq_output, p=2, dim=-1)
            item_emb = F.normalize(item_emb, p=2, dim=-1)
        scores = torch.matmul(seq_output, item_emb.transpose(0, 1))
        if self.score_temperature != 1.0:
            scores = scores / self.score_temperature
        return scores

    def calculate_loss(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        pos_items = interaction[self.POS_ITEM_ID]

        if self.loss_type == "BPR":
            neg_items = interaction[self.NEG_ITEM_ID]
            pos_items_emb = self._fuse_item_embedding(pos_items)
            neg_items_emb = self._fuse_item_embedding(neg_items)
            pos_score = torch.sum(seq_output * pos_items_emb, dim=-1)
            neg_score = torch.sum(seq_output * neg_items_emb, dim=-1)
            loss = self.loss_fct(pos_score, neg_score)
        else:
            test_item_emb = self._all_item_embedding()
            logits = self._score_with_items(seq_output, test_item_emb)
            loss = self.loss_fct(logits, pos_items)

        if self.auxiliary_loss_weight > 0 and self.modalities:
            pos_items_emb = self._fuse_item_embedding(pos_items)
            aux_logits = torch.matmul(
                F.normalize(seq_output, p=2, dim=-1),
                F.normalize(pos_items_emb, p=2, dim=-1).transpose(0, 1),
            )
            labels = torch.arange(pos_items.size(0), device=pos_items.device)
            loss = loss + self.auxiliary_loss_weight * F.cross_entropy(aux_logits, labels)
        return loss

    def predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        test_item = interaction[self.ITEM_ID]
        seq_output = self.forward(item_seq, item_seq_len)
        test_item_emb = self._fuse_item_embedding(test_item)
        if self.normalize_scores:
            seq_output = F.normalize(seq_output, p=2, dim=-1)
            test_item_emb = F.normalize(test_item_emb, p=2, dim=-1)
        scores = torch.mul(seq_output, test_item_emb).sum(dim=1)
        if self.score_temperature != 1.0:
            scores = scores / self.score_temperature
        return scores

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        test_items_emb = self._all_item_embedding()
        return self._score_with_items(seq_output, test_items_emb)


def _config_alias(config, aliases):
    for key in aliases:
        value = config[key]
        if value is not None:
            return value
    return None


def _as_bool(value, default):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "y"}
    return bool(value)
