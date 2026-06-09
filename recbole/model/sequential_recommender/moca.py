# -*- coding: utf-8 -*-

import json
import math
import os
import pickle

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.loss import BPRLoss


class FeatureEmbLayer(nn.Module):
    def __init__(self, input_size, hidden_size, dropout_prob):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Linear(input_size, hidden_size, bias=False),
            nn.LayerNorm(hidden_size),
        )

    def forward(self, feature):
        return self.net(feature)


class FeedForward(nn.Module):
    def __init__(self, hidden_size, dropout_prob):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.Dropout(dropout_prob),
        )

    def forward(self, hidden):
        return self.net(hidden)


class FullAttentionBlock(nn.Module):
    def __init__(self, hidden_size, n_heads, attn_dropout_prob, ff_dropout_prob):
        super().__init__()
        self.attn_norm = nn.LayerNorm(hidden_size)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=n_heads,
            dropout=attn_dropout_prob,
            batch_first=True,
        )
        self.ffn = FeedForward(hidden_size, ff_dropout_prob)

    def forward(self, hidden, mask=None):
        key_padding_mask = _key_padding_mask(mask)
        attn_input = self.attn_norm(hidden)
        attn_output = self.attn(
            attn_input,
            attn_input,
            attn_input,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )[0]
        hidden = hidden + attn_output
        hidden = hidden + self.ffn(hidden)
        return hidden


class ConditionalAttention(nn.Module):
    """Top-k routed attention used as a RecBole-friendly MOCA conditional attention.

    The original repository uses the router implementation from colt5-attention.
    This module keeps the same data flow: route a subset of query tokens and a
    subset of key/value tokens, attend only over those routed tokens, then scatter
    the attended query states back to the original sequence.
    """

    def __init__(
        self,
        hidden_size,
        n_heads,
        num_routed_queries,
        num_routed_key_values,
        attn_dropout_prob,
        null_token_to_unrouted=False,
    ):
        super().__init__()
        self.num_routed_queries = int(num_routed_queries)
        self.num_routed_key_values = int(num_routed_key_values)
        self.null_token_to_unrouted = null_token_to_unrouted

        self.query_router = nn.Linear(hidden_size, 1, bias=False)
        self.key_value_router = nn.Linear(hidden_size, 1, bias=False)
        self.attn_norm = nn.LayerNorm(hidden_size)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=n_heads,
            dropout=attn_dropout_prob,
            batch_first=True,
        )
        self.null_tokens = (
            nn.Parameter(torch.zeros(1, 1, hidden_size))
            if null_token_to_unrouted
            else None
        )

    def forward(self, hidden, mask=None):
        batch_size, seq_len, hidden_size = hidden.shape
        normed = self.attn_norm(hidden)

        query_k = max(1, min(self.num_routed_queries, seq_len))
        kv_k = max(1, min(self.num_routed_key_values, seq_len))
        query_scores = self.query_router(normed).squeeze(-1)
        key_value_scores = self.key_value_router(normed).squeeze(-1)
        if mask is not None:
            query_scores = query_scores.masked_fill(~mask, -1e4)
            key_value_scores = key_value_scores.masked_fill(~mask, -1e4)

        query_values, query_indices = torch.topk(query_scores, query_k, dim=1)
        _, key_value_indices = torch.topk(key_value_scores, kv_k, dim=1)
        queries = _batch_gather(normed, query_indices)
        key_values = _batch_gather(normed, key_value_indices)

        key_value_mask = None
        if mask is not None:
            query_mask = mask.gather(1, query_indices)
            key_value_mask = mask.gather(1, key_value_indices)
            query_values = query_values.masked_fill(~query_mask, -1e4)

        attn_output = self.attn(
            queries,
            key_values,
            key_values,
            key_padding_mask=_key_padding_mask(key_value_mask),
            need_weights=False,
        )[0]
        route_weight = torch.sigmoid(query_values).unsqueeze(-1)
        attn_output = attn_output * route_weight

        if self.null_tokens is None:
            base = torch.zeros_like(hidden)
        else:
            base = self.null_tokens.expand(batch_size, seq_len, hidden_size).clone()
        base.scatter_add_(
            1,
            query_indices.unsqueeze(-1).expand(-1, -1, hidden_size),
            attn_output,
        )
        if mask is not None:
            base = base.masked_fill(~mask.unsqueeze(-1), 0.0)
        return base


class TransformerWithSelfAttention(nn.Module):
    def __init__(
        self,
        hidden_size,
        n_layers,
        n_heads,
        attn_dropout_prob,
        ff_dropout_prob,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                FullAttentionBlock(
                    hidden_size, n_heads, attn_dropout_prob, ff_dropout_prob
                )
                for _ in range(n_layers)
            ]
        )
        self.out_ln = nn.LayerNorm(hidden_size)

    def forward(self, hidden, mask=None):
        for layer in self.layers:
            hidden = layer(hidden, mask=mask)
        return self.out_ln(hidden)


class TransformerWithConditionalAttention(nn.Module):
    def __init__(
        self,
        hidden_size,
        n_layers,
        n_heads,
        num_routed_queries,
        num_routed_key_values,
        num_experts,
        attn_dropout_prob,
        ff_dropout_prob,
        null_token_to_unrouted=False,
    ):
        super().__init__()
        num_routed_queries = _repeat_to_list(num_routed_queries, num_experts)
        num_routed_key_values = _repeat_to_list(num_routed_key_values, num_experts)

        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            experts = nn.ModuleList(
                [
                    ConditionalAttention(
                        hidden_size=hidden_size,
                        n_heads=n_heads,
                        num_routed_queries=n_query,
                        num_routed_key_values=n_key_value,
                        attn_dropout_prob=attn_dropout_prob,
                        null_token_to_unrouted=null_token_to_unrouted,
                    )
                    for n_query, n_key_value in zip(
                        num_routed_queries, num_routed_key_values
                    )
                ]
            )
            self.layers.append(nn.ModuleList([experts, FeedForward(hidden_size, ff_dropout_prob)]))
        self.out_ln = nn.LayerNorm(hidden_size)

    def forward(self, hidden, mask=None):
        for experts, ffn in self.layers:
            expert_output = torch.stack(
                [expert(hidden, mask=mask) for expert in experts], dim=0
            ).mean(dim=0)
            hidden = hidden + expert_output
            hidden = hidden + ffn(hidden)
        return self.out_ln(hidden)


class MOCA(SequentialRecommender):
    r"""RecBole-compatible MOCA.

    MOCA fuses item id, image, and text features at feature level, then models
    the fused item sequence. External feature matrices are remapped to RecBole
    internal item ids during initialization, so the normal RecBole sequential
    data pipeline can be used unchanged.
    """

    def __init__(self, config, dataset):
        super().__init__(config, dataset)

        self.hidden_size = int(_first_not_none(config, ["hidden_size", "dim"], 128))
        self.n_layers = int(_first_not_none(config, ["n_layers", "num_layers"], 2))
        self.n_heads = int(_first_not_none(config, ["n_heads", "num_heads"], 4))
        if self.hidden_size % self.n_heads != 0:
            raise ValueError(
                f"hidden_size [{self.hidden_size}] must be divisible by n_heads [{self.n_heads}]."
            )

        self.feature_transformer_type = config["feature_transformer"] or "conditional"
        self.item_transformer_type = config["item_transformer"] or "conditional"
        self.feature_num_experts = int(config["feature_num_experts"] or 4)
        self.item_num_experts = int(config["item_num_experts"] or 4)
        self.feature_num_routed_queries = _parse_int_list(
            config["feature_num_routed_queries"], [16] * self.feature_num_experts
        )
        self.feature_num_routed_key_values = _parse_int_list(
            config["feature_num_routed_key_values"], [16] * self.feature_num_experts
        )
        self.item_num_routed_queries = _parse_int_list(
            config["item_num_routed_queries"], [8] * self.item_num_experts
        )
        self.item_num_routed_key_values = _parse_int_list(
            config["item_num_routed_key_values"], [8] * self.item_num_experts
        )

        self.feature_dropout = float(config["feature_dropout"] or 0.5)
        self.attn_dropout_prob = float(
            _first_not_none(config, ["attn_dropout", "attn_dropout_prob"], 0.5)
        )
        self.ff_dropout_prob = float(config["ff_dropout"] or 0.2)
        self.hidden_dropout_prob = float(
            _first_not_none(config, ["hidden_dropout_prob", "dropout_prob"], 0.0)
        )
        self.layer_norm_eps = float(config["layer_norm_eps"] or 1e-12)
        self.initializer_range = float(config["initializer_range"] or 0.02)
        self.loss_type = config["loss_type"]
        self.score_temperature = float(
            _first_not_none(config, ["score_temperature", "temperature"], 1.0)
        )
        self.lambda_align = float(
            _first_not_none(config, ["lambda_align", "align_loss_weight"], 1.0)
        )
        self.align_temperature = float(config["align_temperature"] or 0.5)
        self.null_token_to_unrouted = _as_bool(
            config["null_token_to_unrouted"], False
        )

        self.modalities = self._parse_feature_cols(config["feature_cols"])
        feature_weights = [
            self._load_modal_weight(config, dataset, modality)
            for modality in self.modalities
        ]
        self.feature_sizes = [weight.size(1) for weight in feature_weights]
        for modality, feature_size in zip(self.modalities, self.feature_sizes):
            self._check_feature_size(config, modality, feature_size)

        self.item_embedding = nn.Embedding(
            self.n_items, self.hidden_size, padding_idx=0
        )
        self.position_embedding = nn.Embedding(self.max_seq_length, self.hidden_size)
        self.feature_embeddings = nn.ModuleList(
            [
                nn.Embedding.from_pretrained(
                    weight,
                    freeze=not self._feature_trainable(config, modality),
                    padding_idx=0,
                )
                for weight, modality in zip(feature_weights, self.modalities)
            ]
        )
        self.feature_emb_layers = nn.ModuleList(
            [
                FeatureEmbLayer(feature_size, self.hidden_size, self.feature_dropout)
                for feature_size in self.feature_sizes
            ]
        )
        self.hidden_dropout = nn.Dropout(self.hidden_dropout_prob)
        self.id_layer_norm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)

        self.num_features = len(self.modalities) + 1
        self.feature_transformer = self._build_transformer(
            self.feature_transformer_type,
            self.feature_num_routed_queries,
            self.feature_num_routed_key_values,
            self.feature_num_experts,
        )
        self.feature_concat = nn.Sequential(
            nn.Linear(self.num_features * self.hidden_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps),
        )
        self.item_transformer = self._build_transformer(
            self.item_transformer_type,
            self.item_num_routed_queries,
            self.item_num_routed_key_values,
            self.item_num_experts,
        )

        if self.loss_type == "BPR":
            self.loss_fct = BPRLoss()
        elif self.loss_type == "CE":
            self.loss_fct = nn.CrossEntropyLoss()
        else:
            raise NotImplementedError("Make sure 'loss_type' in ['BPR', 'CE']!")

        self.apply(self._init_weights)
        with torch.no_grad():
            for embedding, weight in zip(self.feature_embeddings, feature_weights):
                embedding.weight.copy_(weight)
                embedding.weight[0].fill_(0.0)
            self.item_embedding.weight[0].fill_(0.0)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def _build_transformer(
        self, transformer_type, num_routed_queries, num_routed_key_values, num_experts
    ):
        if transformer_type == "none":
            return nn.Identity()
        if transformer_type == "full":
            return TransformerWithSelfAttention(
                hidden_size=self.hidden_size,
                n_layers=self.n_layers,
                n_heads=self.n_heads,
                attn_dropout_prob=self.attn_dropout_prob,
                ff_dropout_prob=self.ff_dropout_prob,
            )
        if transformer_type == "conditional":
            return TransformerWithConditionalAttention(
                hidden_size=self.hidden_size,
                n_layers=self.n_layers,
                n_heads=self.n_heads,
                num_routed_queries=num_routed_queries,
                num_routed_key_values=num_routed_key_values,
                num_experts=num_experts,
                attn_dropout_prob=self.attn_dropout_prob,
                ff_dropout_prob=self.ff_dropout_prob,
                null_token_to_unrouted=self.null_token_to_unrouted,
            )
        raise ValueError(
            f"Unsupported transformer type [{transformer_type}]. "
            "Use 'conditional', 'full', or 'none'."
        )

    def _parse_feature_cols(self, feature_cols):
        if feature_cols is None:
            return ["image", "text"]
        if isinstance(feature_cols, str):
            feature_cols = [col.strip() for col in feature_cols.split(",")]
        modalities = []
        for col in feature_cols:
            if not col:
                continue
            col = str(col).lower()
            if col in {"img", "vision", "visual"}:
                col = "image"
            modalities.append(col)
        if not modalities:
            raise ValueError("feature_cols must contain at least one modality.")
        return modalities

    def _feature_trainable(self, config, modality):
        return _as_bool(
            _config_alias(config, self._modality_aliases(modality, "feature_trainable")),
            _as_bool(config["modal_feature_trainable"], False),
        )

    def _check_feature_size(self, config, modality, actual_size):
        expected_size = _config_alias(config, self._modality_aliases(modality, "feature_size"))
        if expected_size is not None and int(expected_size) != actual_size:
            raise ValueError(
                f"{modality}_feature_size={expected_size}, but loaded "
                f"{modality} feature dim is {actual_size}."
            )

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

        dataset_name = str(config["dataset"])
        default_names = []
        if modality == "image":
            default_names = [
                f"image_{dataset_name}.npy",
                "image.npy",
                "img_feat.pt",
                "image_emb_15.pkl",
            ]
        elif modality == "text":
            default_names = [
                f"text_{dataset_name}.npy",
                "text.npy",
                "text_feat.pt",
                "desc_emb.pkl",
            ]
        else:
            default_names = [f"{modality}_{dataset_name}.npy", f"{modality}.npy"]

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
        weight = self._map_feature_source(source, config, dataset, modality, path)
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

    def _map_feature_source(self, source, config, dataset, modality, path):
        if isinstance(source, dict):
            return self._map_feature_dict(source, config, dataset, modality, path)

        feature = self._pool_feature_tensor(source, config, modality, path)
        feature_id_map = self._load_feature_id_map(config, modality)
        index_to_raw = self._load_index_to_raw_id(config)
        feature_index_offset = self._feature_index_offset(config, modality)

        mapped_weight = torch.zeros(self.n_items, feature.size(1), dtype=torch.float32)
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
            else:
                missing += 1

        self._log_missing_features(missing, modality, path)
        return mapped_weight

    def _map_feature_dict(self, source, config, dataset, modality, path):
        if not source:
            raise ValueError(f"{modality} feature dict [{path}] is empty.")

        sample_tensor = self._pool_dict_value(next(iter(source.values())), config, modality)
        feature_size = sample_tensor.numel()
        index_to_raw = self._load_index_to_raw_id(config)

        mapped_weight = torch.zeros(self.n_items, feature_size, dtype=torch.float32)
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

        self._log_missing_features(missing, modality, path)
        return mapped_weight

    def _pool_feature_tensor(self, feature, config, modality, path):
        feature = torch.as_tensor(feature, dtype=torch.float32)
        if feature.dim() > 2:
            pooling = self._feature_pooling(config, modality, "first")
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
            pooling = self._feature_pooling(config, modality, "first")
            if pooling in {"first", "cls"}:
                value = value[0]
            elif pooling == "mean":
                value = value.mean(dim=0)
            else:
                value = value.reshape(-1)
        return value.reshape(-1)

    def _feature_pooling(self, config, modality, default):
        pooling = _config_alias(config, self._modality_aliases(modality, "feature_pooling"))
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

    def _feature_sequence_embeddings(self, item_seq, position_embedding):
        feature_embs = []
        for embedding, projection in zip(self.feature_embeddings, self.feature_emb_layers):
            feature_emb = projection(embedding(item_seq))
            feature_embs.append(feature_emb + position_embedding)
        return feature_embs

    def _encode_sequence(self, item_seq, item_seq_len):
        mask = item_seq > 0
        seq_len = item_seq.size(1)
        position_ids = torch.arange(seq_len, dtype=torch.long, device=item_seq.device)
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)
        position_embedding = self.position_embedding(position_ids)

        id_emb = self.item_embedding(item_seq)
        id_emb = self.id_layer_norm(self.hidden_dropout(id_emb + position_embedding))
        feature_embs = self._feature_sequence_embeddings(item_seq, position_embedding)
        feature_embs.append(id_emb)

        feature_hidden = torch.cat(feature_embs, dim=1)
        feature_mask = mask.repeat(1, self.num_features)
        if self.feature_transformer_type == "none":
            feature_hidden = self.feature_transformer(feature_hidden)
        else:
            feature_hidden = self.feature_transformer(feature_hidden, mask=feature_mask)

        feature_hidden = torch.cat(feature_hidden.chunk(self.num_features, dim=1), dim=-1)
        item_hidden = self.feature_concat(feature_hidden)

        if self.item_transformer_type == "none":
            item_hidden = self.item_transformer(item_hidden)
        else:
            item_hidden = self.item_transformer(item_hidden, mask=mask)
        return self.gather_indexes(item_hidden, item_seq_len - 1)

    def _logits(self, seq_output):
        logits = torch.matmul(seq_output, self.item_embedding.weight.transpose(0, 1))
        return logits / self.score_temperature

    def _align_loss(self, pos_items):
        id_emb = self.item_embedding(pos_items)
        align_loss = id_emb.new_tensor(0.0)
        for embedding, projection in zip(self.feature_embeddings, self.feature_emb_layers):
            feature_emb = projection(embedding(pos_items))
            sim_matrix = F.cosine_similarity(
                id_emb.unsqueeze(1), feature_emb.unsqueeze(0), dim=-1
            )
            sim_matrix = sim_matrix / self.align_temperature
            labels = torch.arange(pos_items.size(0), dtype=torch.long, device=pos_items.device)
            align_loss = align_loss + F.cross_entropy(sim_matrix, labels)
        return align_loss

    def forward(self, item_seq, item_seq_len):
        return self._encode_sequence(item_seq, item_seq_len)

    def calculate_loss(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        pos_items = interaction[self.POS_ITEM_ID]
        seq_output = self.forward(item_seq, item_seq_len)

        if self.loss_type == "BPR":
            neg_items = interaction[self.NEG_ITEM_ID]
            pos_items_emb = self.item_embedding(pos_items)
            neg_items_emb = self.item_embedding(neg_items)
            pos_score = torch.sum(seq_output * pos_items_emb, dim=-1)
            neg_score = torch.sum(seq_output * neg_items_emb, dim=-1)
            loss = self.loss_fct(pos_score, neg_score)
        else:
            loss = self.loss_fct(self._logits(seq_output), pos_items)

        if self.lambda_align > 0 and len(self.feature_embeddings) > 0:
            loss = loss + self.lambda_align * self._align_loss(pos_items)
        return loss

    def predict(self, interaction):
        scores = self.full_sort_predict(interaction)
        test_item = interaction[self.ITEM_ID]
        return scores.gather(1, test_item.view(-1, 1)).squeeze(1)

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        return self._logits(seq_output)


def _first_not_none(config, keys, default):
    for key in keys:
        value = config[key]
        if value is not None:
            return value
    return default


def _config_alias(config, keys):
    for key in keys:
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


def _parse_int_list(value, default):
    if value is None:
        value = default
    if isinstance(value, str):
        value = [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    return [int(value)]


def _repeat_to_list(value, length):
    value = _parse_int_list(value, [value])
    if len(value) == length:
        return value
    if len(value) == 1:
        return value * length
    raise ValueError(f"Expected 1 or {length} routed-token values, got {value}.")


def _batch_gather(hidden, indices):
    gather_index = indices.unsqueeze(-1).expand(-1, -1, hidden.size(-1))
    return hidden.gather(dim=1, index=gather_index)


def _key_padding_mask(mask):
    if mask is None:
        return None
    key_padding_mask = ~mask.bool()
    all_masked = key_padding_mask.all(dim=1)
    if all_masked.any():
        key_padding_mask = key_padding_mask.clone()
        key_padding_mask[all_masked, 0] = False
    return key_padding_mask
