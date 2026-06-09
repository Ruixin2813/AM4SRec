# -*- coding: utf-8 -*-

import json
import os
import pickle
from functools import partial

import numpy as np
import torch
from torch import nn

from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.loss import BPRLoss


class PreNormResidual(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x):
        return self.fn(self.norm(x)) + x


def FeedForward(dim, expansion_factor=4, dropout=0.0, dense=nn.Linear):
    inner_dim = int(dim * expansion_factor)
    return nn.Sequential(
        dense(dim, inner_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        dense(inner_dim, dim),
        nn.Dropout(dropout),
    )


class MixerBlock(nn.Module):
    def __init__(self, seq_len, hidden_size, expansion_factor, dropout):
        super().__init__()
        chan_first = partial(nn.Conv1d, kernel_size=1)
        self.token_mixer = PreNormResidual(
            hidden_size,
            FeedForward(seq_len, expansion_factor, dropout, chan_first),
        )
        self.channel_mixer = PreNormResidual(
            hidden_size,
            FeedForward(hidden_size, expansion_factor, dropout),
        )

    def forward(self, x):
        x = self.token_mixer(x)
        return self.channel_mixer(x)


class MMMLP(SequentialRecommender):
    r"""RecBole-compatible MMMLP.

    MMMLP uses one MLP-Mixer branch for item ids and one branch for each loaded
    modality. Modality features are loaded once at initialization and remapped
    to RecBole internal item ids, so training uses normal embedding lookup
    instead of per-batch token/string lookup.
    """

    def __init__(self, config, dataset):
        super().__init__(config, dataset)

        self.n_layers = int(config["n_layers"])
        self.hidden_size = int(config["hidden_size"])
        self.hidden_dropout_prob = float(config["hidden_dropout_prob"])
        self.layer_norm_eps = float(config["layer_norm_eps"])
        self.initializer_range = float(config["initializer_range"])
        self.loss_type = config["loss_type"]
        self.mixer_expansion_factor = float(config["mixer_expansion_factor"] or 4)
        self.modalities = self._parse_modalities(config["modalities"])

        self.item_embedding = nn.Embedding(
            self.n_items, self.hidden_size, padding_idx=0
        )
        self.id_norm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.id_mixer = nn.ModuleList(
            [
                MixerBlock(
                    self.max_seq_length,
                    self.hidden_size,
                    self.mixer_expansion_factor,
                    self.hidden_dropout_prob,
                )
                for _ in range(self.n_layers)
            ]
        )

        self.modal_embeddings = nn.ModuleDict()
        self.modal_projections = nn.ModuleDict()
        self.modal_norms = nn.ModuleDict()
        self.modal_mixers = nn.ModuleDict()
        modal_weights = {}
        for modality in self.modalities:
            weight = self._load_modal_weight(config, dataset, modality)
            modal_weights[modality] = weight
            self.modal_embeddings[modality] = nn.Embedding.from_pretrained(
                weight.clone(),
                freeze=not self._as_bool(
                    config[f"{modality}_feature_trainable"],
                    self._as_bool(config["modal_feature_trainable"], False),
                ),
                padding_idx=0,
            )
            self.modal_projections[modality] = self._build_projection(weight.size(1))
            self.modal_norms[modality] = nn.LayerNorm(
                self.hidden_size, eps=self.layer_norm_eps
            )
            self.modal_mixers[modality] = nn.ModuleList(
                [
                    MixerBlock(
                        self.max_seq_length,
                        self.hidden_size,
                        self.mixer_expansion_factor,
                        self.hidden_dropout_prob,
                    )
                    for _ in range(self.n_layers)
                ]
            )

        self.fusion_norm = nn.LayerNorm(
            self.hidden_size * (1 + len(self.modalities)), eps=self.layer_norm_eps
        )
        self.fusion_layer = nn.Linear(
            self.hidden_size * (1 + len(self.modalities)), self.hidden_size
        )
        self.output_norm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)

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
        self._zero_padding_rows()

    def _parse_modalities(self, modalities):
        if modalities is None:
            return ["text", "image"]
        if isinstance(modalities, str):
            modalities = [m.strip() for m in modalities.split(",") if m.strip()]
        return list(modalities)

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
        return nn.Linear(feature_size, self.hidden_size)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def _zero_padding_rows(self):
        with torch.no_grad():
            self.item_embedding.weight[0].fill_(0.0)
            for embedding in self.modal_embeddings.values():
                embedding.weight[0].fill_(0.0)

    def _resolve_feature_path(self, config, modality):
        explicit_path = config[f"{modality}_feature_path"]
        if explicit_path:
            return explicit_path

        suffix = config[f"{modality}_suffix"]
        if suffix:
            return os.path.join(config["data_path"], suffix)

        alias = "desc_emb.pkl" if modality == "text" else "image_emb_15.pkl"
        return os.path.join(config["data_path"], alias)

    def _load_modal_weight(self, config, dataset, modality):
        path = self._resolve_feature_path(config, modality)
        if not os.path.isfile(path):
            raise ValueError(
                f"{modality}_feature_path [{path}] does not exist. "
                f"Set {modality}_feature_path or {modality}_suffix in the config."
            )

        source = self._load_feature_source(path)
        weight = self._map_feature_source(source, config, dataset, modality, path)

        expected_size = config[f"{modality}_feature_size"]
        if expected_size is not None and int(expected_size) != weight.size(1):
            raise ValueError(
                f"{modality}_feature_size={expected_size}, but loaded "
                f"{modality} feature dim is {weight.size(1)} from [{path}]."
            )
        return weight.float().contiguous()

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
                f"{modality} feature file [{path}] should be 2-D or 3-D, "
                f"got {feature.shape}."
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
        if not source:
            raise ValueError(f"{modality} feature dict [{path}] is empty.")

        sample_value = next(iter(source.values()))
        sample_tensor = self._pool_dict_value(sample_value, config, modality)
        feature_size = sample_tensor.numel()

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
            value = self._pool_dict_value(value, config, modality)
            if value.numel() != feature_size:
                raise ValueError(
                    f"{modality} feature dim for item token [{token}] is "
                    f"{value.numel()}, expected {feature_size} from [{path}]."
                )
            mapped_weight[internal_id] = value

        self._log_missing_features(missing, modality, path)
        return mapped_weight

    def _pool_dict_value(self, value, config, modality):
        value = torch.as_tensor(value, dtype=torch.float32)
        if value.dim() > 1:
            pooling = (
                config[f"{modality}_feature_pooling"]
                or config["feature_pooling"]
                or "mean"
            )
            if pooling in {"first", "cls"}:
                value = value[0]
            elif pooling == "mean":
                value = value.mean(dim=0)
            else:
                value = value.reshape(-1)
        return value.reshape(-1)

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
                "Check item_id_mapping_path, item_feature_id_mapping_path, "
                f"{modality}_feature_id_mapping_path, and feature_index_offset."
            )

    def _mix_modal(self, item_seq, modality):
        output = self.modal_embeddings[modality](item_seq)
        output = self.modal_projections[modality](output)
        output = self.modal_norms[modality](output)
        for mixer in self.modal_mixers[modality]:
            output = mixer(output)
        return output

    def forward(self, item_seq, item_seq_len):
        id_output = self.id_norm(self.item_embedding(item_seq))
        for mixer in self.id_mixer:
            id_output = mixer(id_output)

        outputs = [id_output]
        for modality in self.modalities:
            outputs.append(self._mix_modal(item_seq, modality))

        fused_output = torch.cat(outputs, dim=-1)
        fused_output = self.fusion_norm(fused_output)
        fused_output = self.fusion_layer(fused_output)
        seq_output = self.gather_indexes(fused_output, item_seq_len - 1)
        return self.output_norm(seq_output)

    def calculate_loss(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        pos_items = interaction[self.POS_ITEM_ID]

        if self.loss_type == "BPR":
            neg_items = interaction[self.NEG_ITEM_ID]
            pos_items_emb = self.item_embedding(pos_items)
            neg_items_emb = self.item_embedding(neg_items)
            pos_score = torch.sum(seq_output * pos_items_emb, dim=-1)
            neg_score = torch.sum(seq_output * neg_items_emb, dim=-1)
            return self.loss_fct(pos_score, neg_score)

        test_item_emb = self.item_embedding.weight
        logits = torch.matmul(seq_output, test_item_emb.transpose(0, 1))
        return self.loss_fct(logits, pos_items)

    def predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        test_item = interaction[self.ITEM_ID]
        seq_output = self.forward(item_seq, item_seq_len)
        test_item_emb = self.item_embedding(test_item)
        return torch.mul(seq_output, test_item_emb).sum(dim=1)

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        test_items_emb = self.item_embedding.weight
        return torch.matmul(seq_output, test_items_emb.transpose(0, 1))
