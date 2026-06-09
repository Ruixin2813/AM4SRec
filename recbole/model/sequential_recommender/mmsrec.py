# -*- coding: utf-8 -*-

import json
import os
import pickle

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.loss import BPRLoss


class MMSRecTransformer(nn.Module):
    def __init__(
        self,
        hidden_size,
        n_layers,
        n_heads,
        inner_size,
        hidden_dropout_prob,
        layer_norm_eps,
    ):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=n_heads,
            dim_feedforward=inner_size,
            dropout=hidden_dropout_prob,
            activation="gelu",
            layer_norm_eps=layer_norm_eps,
            batch_first=True,
        )
        layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.transform = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=n_layers,
            norm=layer_norm,
            enable_nested_tensor=False,
        )

    def forward(self, hidden, padding_mask):
        return self.transform(hidden, src_key_padding_mask=padding_mask)


class FusionInputTransform(nn.Module):
    def __init__(self, vision_size, text_size, hidden_size, layer_norm_eps):
        super().__init__()
        self.vision_transform = nn.Linear(vision_size, hidden_size)
        self.text_transform = nn.Linear(text_size, hidden_size)
        self.vision_layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.text_layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def forward(self, vision, vision_mask, text, text_mask):
        vision_hidden = self.vision_layer_norm(self.vision_transform(vision))
        text_hidden = self.text_layer_norm(self.text_transform(text))
        hidden = torch.stack([vision_hidden, text_hidden], dim=2)
        mask = torch.stack([vision_mask, text_mask], dim=2)
        return hidden, mask


class FusionEmbedding(nn.Module):
    def __init__(
        self,
        max_seq_length,
        hidden_size,
        hidden_dropout_prob,
        layer_norm_eps,
        use_special_tokens=False,
    ):
        super().__init__()
        self.use_special_tokens = use_special_tokens
        self.position_embeddings = nn.Embedding(max_seq_length, hidden_size)
        self.modal_type_embeddings = nn.Embedding(2, hidden_size)
        self.mask_embeddings = nn.Embedding(1, hidden_size)
        self.prompt_embeddings = nn.Embedding(1, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout = nn.Dropout(hidden_dropout_prob)

    def forward(self, item_seq, hidden):
        batch_size, seq_len, modality_num, _ = hidden.shape

        if self.use_special_tokens:
            mask_token = self.mask_embeddings.weight[0]
            prompt_token = self.prompt_embeddings.weight[0]
            item_seq_view = item_seq.reshape(batch_size, seq_len, 1, 1)
            hidden = torch.where(item_seq_view.expand_as(hidden) == 1, mask_token, hidden)
            hidden = torch.where(
                item_seq_view.expand_as(hidden) == 2, prompt_token, hidden
            )

        position_ids = torch.arange(seq_len, dtype=torch.long, device=hidden.device)
        position_ids = position_ids.view(1, seq_len, 1).expand(
            batch_size, seq_len, modality_num
        )
        type_ids = torch.arange(modality_num, dtype=torch.long, device=hidden.device)
        hidden = (
            hidden
            + self.position_embeddings(position_ids)
            + self.modal_type_embeddings(type_ids)
        )
        hidden = self.layer_norm(hidden)
        return self.dropout(hidden)


class FusionOutputTransform(nn.Module):
    def __init__(self, hidden_size, layer_norm_eps):
        super().__init__()
        self.vision_transform = nn.Linear(hidden_size, hidden_size)
        self.text_transform = nn.Linear(hidden_size, hidden_size)
        self.vision_layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.text_layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def forward(self, hidden_states, mask):
        vision_hidden = self.vision_layer_norm(
            self.vision_transform(hidden_states[:, :, 0, :])
        )
        text_hidden = self.text_layer_norm(
            self.text_transform(hidden_states[:, :, 1, :])
        )
        fusion_hidden = torch.stack([vision_hidden, text_hidden], dim=-2)
        fusion_hidden = torch.where(
            mask.unsqueeze(-1).expand_as(fusion_hidden),
            fusion_hidden,
            fusion_hidden.new_full((), -1e4),
        )
        hidden = torch.max(fusion_hidden, dim=-2).values
        valid_item_mask = mask.any(dim=-1, keepdim=True)
        return torch.where(valid_item_mask, hidden, torch.zeros_like(hidden))


class MMSRecFusionEncoder(nn.Module):
    def __init__(self, config, vision_size, text_size):
        super().__init__()
        hidden_size = int(config["hidden_size"])
        layer_norm_eps = float(config["layer_norm_eps"])
        self.input_transform = FusionInputTransform(
            vision_size, text_size, hidden_size, layer_norm_eps
        )
        self.embedding = FusionEmbedding(
            int(config["MAX_ITEM_LIST_LENGTH"]),
            hidden_size,
            float(config["fusion_embed_dropout"] or config["hidden_dropout_prob"]),
            layer_norm_eps,
            MMSRec._as_bool_static(config["use_mmsrec_special_tokens"], False),
        )
        self.encoder_blocks = MMSRecTransformer(
            hidden_size,
            int(config["n_layers"]),
            int(config["n_heads"]),
            int(config["inner_size"]),
            float(config["hidden_dropout_prob"]),
            layer_norm_eps,
        )
        self.output_transform = FusionOutputTransform(hidden_size, layer_norm_eps)

    def forward(self, item_seq, vision, vision_mask, text, text_mask):
        hidden, mask = self.input_transform(vision, vision_mask, text, text_mask)
        hidden = self.embedding(item_seq, hidden)
        inputs = torch.flatten(hidden, 1, 2)
        padding_mask = ~mask.reshape(inputs.shape[0], -1)
        all_masked = padding_mask.all(dim=1)
        if all_masked.any():
            padding_mask = padding_mask.clone()
            padding_mask[all_masked, 0] = False
        hidden = self.encoder_blocks(inputs, padding_mask)
        hidden = hidden.reshape(item_seq.size(0), item_seq.size(1), 2, -1)
        return self.output_transform(hidden, mask)


class MMSRec(SequentialRecommender):
    r"""RecBole-compatible MMSRec.

    MMSRec fuses one visual feature vector and one text feature vector for each
    item. The original repository builds those vectors from CLIP outputs and
    stores paths in ``item_feature.jsonl``. This implementation keeps RecBole's
    normal sequential data pipeline and maps external item features to RecBole
    internal item ids during model initialization.
    """

    def __init__(self, config, dataset):
        super().__init__(config, dataset)

        self.n_layers = int(config["n_layers"])
        self.n_heads = int(config["n_heads"])
        self.hidden_size = int(config["hidden_size"])
        self.inner_size = int(config["inner_size"])
        self.hidden_dropout_prob = float(config["hidden_dropout_prob"])
        self.layer_norm_eps = float(config["layer_norm_eps"])
        self.initializer_range = float(config["initializer_range"])
        self.loss_type = config["loss_type"]
        self.temperature = float(
            config["score_temperature"]
            or config["temperature"]
            or config["contrastive_temperature"]
            or 0.05
        )
        self.all_item_chunk_size = int(config["all_item_chunk_size"] or 0)
        self.use_prediction_query = self._as_bool(config["use_prediction_query"], True)
        self.vision_feature_trainable = self._as_bool(
            config["vision_feature_trainable"],
            self._as_bool(config["modal_feature_trainable"], False),
        )
        self.text_feature_trainable = self._as_bool(
            config["text_feature_trainable"],
            self._as_bool(config["modal_feature_trainable"], False),
        )

        vision_weight, vision_mask = self._load_modal_weight(config, dataset, "vision")
        text_weight, text_mask = self._load_modal_weight(config, dataset, "text")
        self.vision_feature_size = vision_weight.size(1)
        self.text_feature_size = text_weight.size(1)
        self._check_feature_size(config, "vision", self.vision_feature_size)
        self._check_feature_size(config, "text", self.text_feature_size)

        self.vision_embedding = nn.Embedding.from_pretrained(
            vision_weight, freeze=not self.vision_feature_trainable, padding_idx=0
        )
        self.text_embedding = nn.Embedding.from_pretrained(
            text_weight, freeze=not self.text_feature_trainable, padding_idx=0
        )
        self.vision_mask_embedding = self._mask_to_embedding(vision_mask)
        self.text_mask_embedding = self._mask_to_embedding(text_mask)
        self.prediction_query_vision = nn.Parameter(
            torch.empty(self.vision_feature_size)
        )
        self.prediction_query_text = nn.Parameter(torch.empty(self.text_feature_size))

        self.fusion_encoder = MMSRecFusionEncoder(
            config, self.vision_feature_size, self.text_feature_size
        )

        if self.loss_type == "BPR":
            self.loss_fct = BPRLoss()
        elif self.loss_type == "CE":
            self.loss_fct = nn.CrossEntropyLoss()
        else:
            raise NotImplementedError("Make sure 'loss_type' in ['BPR', 'CE']!")

        self.apply(self._init_weights)
        with torch.no_grad():
            self.prediction_query_vision.data.normal_(
                mean=0.0, std=self.initializer_range
            )
            self.prediction_query_text.data.normal_(
                mean=0.0, std=self.initializer_range
            )
            self.vision_embedding.weight.copy_(vision_weight)
            self.text_embedding.weight.copy_(text_weight)
            self.vision_mask_embedding.weight.copy_(vision_mask.float().view(-1, 1))
            self.text_mask_embedding.weight.copy_(text_mask.float().view(-1, 1))
            self.vision_embedding.weight[0].fill_(0.0)
            self.text_embedding.weight[0].fill_(0.0)

        self._load_pretrained_parameters(config)

    @staticmethod
    def _as_bool_static(value, default):
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.lower() in {"1", "true", "yes", "y"}
        return bool(value)

    def _as_bool(self, value, default):
        return self._as_bool_static(value, default)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def _mask_to_embedding(self, mask):
        embedding = nn.Embedding(mask.size(0), 1, padding_idx=0)
        embedding.weight.requires_grad = False
        embedding.weight.data.copy_(mask.float().view(-1, 1))
        return embedding

    def _check_feature_size(self, config, modality, actual_size):
        expected_size = config[f"{modality}_feature_size"]
        if expected_size is not None and int(expected_size) != actual_size:
            raise ValueError(
                f"{modality}_feature_size={expected_size}, but loaded "
                f"{modality} feature dim is {actual_size}."
            )

    def _resolve_feature_path(self, config, modality):
        explicit_path = config[f"{modality}_feature_path"]
        if explicit_path:
            return explicit_path

        legacy_alias = "image_feature_path" if modality == "vision" else None
        if legacy_alias and config[legacy_alias]:
            return config[legacy_alias]

        suffix = config[f"{modality}_suffix"]
        if suffix:
            return os.path.join(config["data_path"], suffix)

        if modality == "vision" and config["image_suffix"]:
            return os.path.join(config["data_path"], config["image_suffix"])

        default_suffix = "image_emb_15.pkl" if modality == "vision" else "desc_emb.pkl"
        return os.path.join(config["data_path"], default_suffix)

    def _load_modal_weight(self, config, dataset, modality):
        item_feature_path = config["item_feature_path"]
        explicit_path = config[f"{modality}_feature_path"]
        legacy_image_path = modality == "vision" and config["image_feature_path"]
        if item_feature_path and not explicit_path and not legacy_image_path:
            return self._load_item_feature_manifest(config, dataset, modality, item_feature_path)

        path = self._resolve_feature_path(config, modality)
        if not os.path.isfile(path):
            raise ValueError(
                f"{modality}_feature_path [{path}] does not exist. Set "
                f"{modality}_feature_path, {modality}_suffix, or item_feature_path."
            )

        if path.lower().endswith(".jsonl"):
            return self._load_item_feature_manifest(config, dataset, modality, path)

        source = self._load_feature_source(path)
        weight, mask = self._map_feature_source(source, config, dataset, modality, path)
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

        feature_index_offset = config[f"{modality}_feature_index_offset"]
        if feature_index_offset is None:
            if modality == "vision" and config["image_feature_index_offset"] is not None:
                feature_index_offset = config["image_feature_index_offset"]
            else:
                feature_index_offset = config["feature_index_offset"] or 0
        feature_index_offset = int(feature_index_offset)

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

    def _load_item_feature_manifest(self, config, dataset, modality, path):
        if not os.path.isfile(path):
            raise ValueError(f"item_feature_path [{path}] does not exist.")

        entries = {}
        with open(path, "r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                item_id = self._normalize_token(data["id"])
                feature_path = data.get(modality)
                if feature_path is None and modality == "vision":
                    feature_path = data.get("image")
                entries[item_id] = feature_path

        index_to_raw = self._load_index_to_raw_id(config)
        sample = None
        for feature_path in entries.values():
            resolved_path = self._resolve_manifest_feature_path(config, path, feature_path)
            if resolved_path and os.path.isfile(resolved_path):
                sample = self._pool_dict_value(torch.load(resolved_path, map_location="cpu"), config, modality)
                break
        if sample is None:
            raise ValueError(
                f"No readable {modality} feature tensors were found in item_feature_path [{path}]."
            )

        feature_size = sample.numel()
        mapped_weight = torch.zeros(self.n_items, feature_size, dtype=torch.float32)
        mapped_mask = torch.zeros(self.n_items, dtype=torch.bool)
        missing = 0
        for internal_id, token in enumerate(dataset.field2id_token[self.ITEM_ID]):
            token = self._normalize_token(token)
            if token == "[PAD]":
                continue
            feature_path = self._lookup_mapping_value(entries, token, index_to_raw)
            resolved_path = self._resolve_manifest_feature_path(config, path, feature_path)
            if not resolved_path or not os.path.isfile(resolved_path):
                missing += 1
                continue
            value = self._pool_dict_value(
                torch.load(resolved_path, map_location="cpu"), config, modality
            )
            if value.numel() != feature_size:
                raise ValueError(
                    f"{modality} feature dim for item token [{token}] is "
                    f"{value.numel()}, expected {feature_size} from [{resolved_path}]."
                )
            mapped_weight[internal_id] = value
            mapped_mask[internal_id] = True

        self._log_missing_features(missing, modality, path)
        return mapped_weight, mapped_mask

    def _resolve_manifest_feature_path(self, config, manifest_path, feature_path):
        if not feature_path:
            return None
        if os.path.isabs(feature_path):
            return feature_path

        candidates = [feature_path]
        candidates.append(os.path.join(os.path.dirname(manifest_path), feature_path))
        source_root = config["mmsrec_source_root"]
        if source_root:
            candidates.append(os.path.join(source_root, feature_path))
        for candidate in candidates:
            candidate = os.path.normpath(candidate)
            if os.path.isfile(candidate):
                return candidate
        return os.path.normpath(candidates[0])

    def _feature_pooling(self, config, modality, default):
        pooling = config[f"{modality}_feature_pooling"]
        if pooling is None and modality == "vision":
            pooling = config["image_feature_pooling"]
        return pooling or config["feature_pooling"] or default

    def _load_feature_id_map(self, config, modality):
        path = config[f"{modality}_feature_id_mapping_path"]
        if not path and modality == "vision":
            path = config["image_feature_id_mapping_path"]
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

    def _load_pretrained_parameters(self, config):
        pretrained_path = config["pre_model_path"] or config["model_resume_path"]
        if not pretrained_path:
            return
        state_file = pretrained_path
        if os.path.isdir(pretrained_path):
            state_file = os.path.join(pretrained_path, "fusion_model.pth")
        if not os.path.isfile(state_file):
            raise ValueError(f"MMSRec pretrained state [{state_file}] does not exist.")

        state = torch.load(state_file, map_location="cpu")
        if "input" in state:
            loaded_parts = {
                "fusion_encoder.input_transform": state.get("input", {}),
                "fusion_encoder.embedding": state.get("embedding", {}),
                "fusion_encoder.encoder_blocks": state.get("blocks", {}),
                "fusion_encoder.output_transform": state.get("output", {}),
            }
            current_state = self.state_dict()
            filtered_state = {}
            skipped = []
            for prefix, part_state in loaded_parts.items():
                for key, value in part_state.items():
                    full_key = f"{prefix}.{key}"
                    if full_key in current_state and current_state[full_key].shape == value.shape:
                        filtered_state[full_key] = value
                    else:
                        skipped.append(full_key)
            self.load_state_dict(filtered_state, strict=False)
        else:
            checkpoint_state = state.get("state_dict", state)
            current_state = self.state_dict()
            filtered_state = {}
            skipped = []
            for key, value in checkpoint_state.items():
                key = key[7:] if key.startswith("module.") else key
                if key in current_state and current_state[key].shape == value.shape:
                    filtered_state[key] = value
                else:
                    skipped.append(key)
            self.load_state_dict(filtered_state, strict=False)

        self.logger.info(f"Load pretrained MMSRec parameters from {state_file}.")
        if skipped:
            self.logger.info(f"Skipped {len(skipped)} incompatible pretrained parameters.")

    def _lookup_modal_features(self, item_seq):
        vision = self.vision_embedding(item_seq)
        text = self.text_embedding(item_seq)
        vision_mask = self.vision_mask_embedding(item_seq).squeeze(-1).bool()
        text_mask = self.text_mask_embedding(item_seq).squeeze(-1).bool()
        return vision, vision_mask, text, text_mask

    def _encode_item_seq(self, item_seq):
        vision, vision_mask, text, text_mask = self._lookup_modal_features(item_seq)
        return self.fusion_encoder(item_seq, vision, vision_mask, text, text_mask)

    def _encode_with_prediction_query(self, item_seq, item_seq_len):
        batch_size, max_seq_length = item_seq.shape
        query_item_seq = torch.zeros_like(item_seq)
        query_index = torch.clamp(item_seq_len, max=max_seq_length - 1)

        for row in range(batch_size):
            valid_len = int(item_seq_len[row].item())
            keep_len = min(valid_len, max_seq_length - 1)
            if keep_len <= 0:
                continue
            start = valid_len - keep_len
            query_item_seq[row, :keep_len] = item_seq[row, start:valid_len]

        vision, vision_mask, text, text_mask = self._lookup_modal_features(query_item_seq)
        row_index = torch.arange(batch_size, device=item_seq.device)
        vision[row_index, query_index] = self.prediction_query_vision
        text[row_index, query_index] = self.prediction_query_text
        vision_mask[row_index, query_index] = True
        text_mask[row_index, query_index] = True

        hidden = self.fusion_encoder(
            query_item_seq, vision, vision_mask, text, text_mask
        )
        return self.gather_indexes(hidden, query_index)

    def forward(self, item_seq, item_seq_len):
        if self.use_prediction_query:
            return self._encode_with_prediction_query(item_seq, item_seq_len)
        hidden = self._encode_item_seq(item_seq)
        return self.gather_indexes(hidden, item_seq_len - 1)

    def _all_item_embedding(self):
        item_ids = torch.arange(self.n_items, dtype=torch.long, device=self.device)
        if self.all_item_chunk_size <= 0:
            hidden = self._encode_item_seq(item_ids.view(-1, 1)).squeeze(1)
        else:
            hidden_chunks = []
            for start in range(0, self.n_items, self.all_item_chunk_size):
                chunk_ids = item_ids[start : start + self.all_item_chunk_size]
                hidden_chunks.append(self._encode_item_seq(chunk_ids.view(-1, 1)).squeeze(1))
            hidden = torch.cat(hidden_chunks, dim=0)
        hidden = hidden.clone()
        hidden[0].fill_(0.0)
        return hidden

    def _logits(self, seq_output):
        seq_output = F.normalize(seq_output, dim=-1)
        all_item_emb = F.normalize(self._all_item_embedding(), dim=-1)
        logits = torch.matmul(seq_output, all_item_emb.transpose(0, 1))
        return logits / self.temperature

    def calculate_loss(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        pos_items = interaction[self.POS_ITEM_ID]
        seq_output = self.forward(item_seq, item_seq_len)
        logits = self._logits(seq_output)

        if self.loss_type == "BPR":
            neg_items = interaction[self.NEG_ITEM_ID]
            pos_score = logits.gather(1, pos_items.view(-1, 1)).squeeze(1)
            neg_score = logits.gather(1, neg_items.view(-1, 1)).squeeze(1)
            return self.loss_fct(pos_score, neg_score)

        return self.loss_fct(logits, pos_items)

    def predict(self, interaction):
        scores = self.full_sort_predict(interaction)
        test_item = interaction[self.ITEM_ID]
        return scores.gather(1, test_item.view(-1, 1)).squeeze(1)

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        return self._logits(seq_output)
