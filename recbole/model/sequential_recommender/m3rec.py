# -*- coding: utf-8 -*-

import functools
import importlib.util
import json
import os
import pickle
import sys
import types

import numpy as np
import torch
from torch import nn

from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.loss import BPRLoss


def _ensure_cached_property():
    if hasattr(functools, "cached_property"):
        return

    class cached_property:
        def __init__(self, func):
            self.func = func
            self.attrname = func.__name__
            self.__doc__ = getattr(func, "__doc__")

        def __get__(self, instance, owner=None):
            if instance is None:
                return self
            value = self.func(instance)
            instance.__dict__[self.attrname] = value
            return value

    functools.cached_property = cached_property


def _load_mamba_class():
    _ensure_cached_property()
    try:
        from mamba_ssm.modules.mamba_simple import Mamba as MambaClass

        return MambaClass
    except Exception:
        pass

    spec = importlib.util.find_spec("mamba_ssm")
    if spec is None or not spec.submodule_search_locations:
        return None

    package_path = next(iter(spec.submodule_search_locations))
    for name, path in {
        "mamba_ssm": package_path,
        "mamba_ssm.modules": os.path.join(package_path, "modules"),
        "mamba_ssm.ops": os.path.join(package_path, "ops"),
        "mamba_ssm.ops.triton": os.path.join(package_path, "ops", "triton"),
    }.items():
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [path]
            sys.modules[name] = module

    module_name = "mamba_ssm.modules.mamba_simple"
    file_path = os.path.join(package_path, "modules", "mamba_simple.py")
    module_spec = importlib.util.spec_from_file_location(module_name, file_path)
    if module_spec is None or module_spec.loader is None:
        return None
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_name] = module
    try:
        module_spec.loader.exec_module(module)
    except Exception:
        return None
    return module.Mamba


Mamba = None
_MAMBA_LOADED = False


def _get_mamba_class():
    global Mamba, _MAMBA_LOADED
    if not _MAMBA_LOADED:
        Mamba = _load_mamba_class()
        _MAMBA_LOADED = True
    return Mamba


class M3Rec(SequentialRecommender):
    r"""RecBole-compatible M3Rec.

    M3Rec encodes item-id, image, and text sequences with Mamba-style blocks and
    scores candidates with the concatenation of the three item representations.
    Image/text features are loaded once and remapped to RecBole internal item ids.
    """

    def __init__(self, config, dataset):
        super().__init__(config, dataset)

        self.hidden_size = int(config["hidden_size"])
        self.num_layers = int(config["num_layers"] or config["n_layers"])
        self.dropout_prob = float(config["dropout_prob"] or config["hidden_dropout_prob"])
        self.initializer_range = float(config["initializer_range"] or 0.02)
        self.loss_type = config["loss_type"]
        self.d_state = int(config["d_state"])
        self.d_conv = int(config["d_conv"])
        self.expand = int(config["expand"])
        self.detach_modal_mamba = self._as_bool(config["detach_modal_mamba"], True)

        image_weight = self._load_modal_weight(config, dataset, "image")
        text_weight = self._load_modal_weight(config, dataset, "text")
        self.image_feature_size = image_weight.size(1)
        self.text_feature_size = text_weight.size(1)
        self._check_feature_size(config, "image", self.image_feature_size)
        self._check_feature_size(config, "text", self.text_feature_size)

        self.item_embedding = nn.Embedding(
            self.n_items, self.hidden_size, padding_idx=0
        )
        self.img_feat = nn.Embedding.from_pretrained(
            image_weight,
            freeze=not self._feature_trainable(config, "image"),
            padding_idx=0,
        )
        self.text_feat = nn.Embedding.from_pretrained(
            text_weight,
            freeze=not self._feature_trainable(config, "text"),
            padding_idx=0,
        )
        self.img_alpha = nn.Parameter(torch.tensor([1.0]))
        self.text_beta = nn.Parameter(torch.tensor([1.0]))

        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(self.dropout_prob)

        self.img_trans = nn.Sequential(
            nn.Linear(self.image_feature_size, self.hidden_size),
            nn.LeakyReLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.text_trans = nn.Sequential(
            nn.Linear(self.text_feature_size, self.hidden_size),
            nn.LeakyReLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.img_LayerNorm = nn.LayerNorm(self.hidden_size, eps=1e-12)
        self.text_LayerNorm = nn.LayerNorm(self.hidden_size, eps=1e-12)

        mamba_class = _get_mamba_class()

        self.mamba_block = nn.ModuleList(
            [
                MambaBlock(
                    d_model=self.hidden_size,
                    d_state=self.d_state,
                    d_conv=self.d_conv,
                    expand=self.expand,
                    dropout=self.dropout_prob,
                    num_layers=self.num_layers,
                    mamba_class=mamba_class,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.id_mamba_ffn = nn.ModuleList(
            [
                FeedForward(
                    d_model=self.hidden_size,
                    inner_size=self.hidden_size * 4,
                    dropout=self.dropout_prob,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.img_mamba_ffn = nn.ModuleList(
            [
                FeedForward(
                    d_model=self.hidden_size,
                    inner_size=self.hidden_size * 4,
                    dropout=self.dropout_prob,
                )
                for _ in range(self.num_layers)
            ]
        )
        self.text_mamba_ffn = nn.ModuleList(
            [
                FeedForward(
                    d_model=self.hidden_size,
                    inner_size=self.hidden_size * 4,
                    dropout=self.dropout_prob,
                )
                for _ in range(self.num_layers)
            ]
        )

        if self.loss_type == "BPR":
            self.loss_fct = BPRLoss()
        elif self.loss_type == "CE":
            self.loss_fct = nn.CrossEntropyLoss()
        else:
            raise NotImplementedError("Make sure 'loss_type' in ['BPR', 'CE']!")

        if mamba_class is None:
            self.logger.warning(
                "mamba_ssm is not installed; M3Rec is using a pure PyTorch "
                "fallback block. Install mamba-ssm to run the original Mamba block."
            )

        self.apply(self._init_weights)
        with torch.no_grad():
            self.img_feat.weight.copy_(image_weight)
            self.text_feat.weight.copy_(text_weight)
            self.item_embedding.weight[0].fill_(0.0)
            self.img_feat.weight[0].fill_(0.0)
            self.text_feat.weight[0].fill_(0.0)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def _as_bool(self, value, default):
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.lower() in {"1", "true", "yes", "y"}
        return bool(value)

    def _feature_trainable(self, config, modality):
        return self._as_bool(
            config[f"{modality}_feature_trainable"],
            self._as_bool(config["modal_feature_trainable"], False),
        )

    def _check_feature_size(self, config, modality, actual_size):
        expected_size = config[f"{modality}_feature_size"]
        if expected_size is not None and int(expected_size) != actual_size:
            raise ValueError(
                f"{modality}_feature_size={expected_size}, but loaded "
                f"{modality} feature dim is {actual_size}."
            )

    def _resolve_feature_path(self, config, modality):
        aliases = [f"{modality}_feature_path"]
        if modality == "image":
            aliases = ["image_feature_path", "img_feature_path", "vision_feature_path"]
        for alias in aliases:
            if config[alias]:
                return config[alias]

        suffix_aliases = [f"{modality}_suffix"]
        if modality == "image":
            suffix_aliases = ["image_suffix", "img_suffix", "vision_suffix"]
        for alias in suffix_aliases:
            if config[alias]:
                return os.path.join(config["data_path"], config[alias])

        default_names = (
            ["img_feat.pt", "image_emb_15.pkl"]
            if modality == "image"
            else ["text_feat.pt", "desc_emb.pkl"]
        )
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
                f"{modality}_feature_path or a compatible alias in the config."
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

        feature_index_offset = config[f"{modality}_feature_index_offset"]
        if feature_index_offset is None and modality == "image":
            feature_index_offset = config["img_feature_index_offset"]
            if feature_index_offset is None:
                feature_index_offset = config["vision_feature_index_offset"]
        if feature_index_offset is None:
            feature_index_offset = config["feature_index_offset"] or 0
        feature_index_offset = int(feature_index_offset)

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
        pooling = config[f"{modality}_feature_pooling"]
        if pooling is None and modality == "image":
            pooling = config["img_feature_pooling"] or config["vision_feature_pooling"]
        return pooling or config["feature_pooling"] or default

    def _load_feature_id_map(self, config, modality):
        path = config[f"{modality}_feature_id_mapping_path"]
        if not path and modality == "image":
            path = (
                config["img_feature_id_mapping_path"]
                or config["vision_feature_id_mapping_path"]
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

    def _item_representation(self, item_ids=None):
        if item_ids is None:
            image_emb = self.img_feat.weight
            text_emb = self.text_feat.weight
            item_emb = self.item_embedding.weight
        else:
            image_emb = self.img_feat(item_ids)
            text_emb = self.text_feat(item_ids)
            item_emb = self.item_embedding(item_ids)

        image_emb = self.img_alpha * self.img_trans(image_emb)
        text_emb = self.text_beta * self.text_trans(text_emb)
        return torch.cat((image_emb, text_emb, item_emb), dim=-1)

    def _run_mamba_branch(self, hidden, ffn_layers, detach_mamba=False):
        for i in range(self.num_layers):
            if detach_mamba:
                with torch.no_grad():
                    hidden = self.mamba_block[i](hidden)
            else:
                hidden = self.mamba_block[i](hidden)
            hidden = ffn_layers[i](hidden)
        return hidden

    def forward(self, item_seq, item_seq_len):
        item_emb = self.item_embedding(item_seq)
        img_emb = self.img_trans(self.img_feat(item_seq))
        text_emb = self.text_trans(self.text_feat(item_seq))

        item_emb = self.LayerNorm(self.dropout(item_emb))
        img_emb = self.img_LayerNorm(self.dropout(img_emb))
        text_emb = self.text_LayerNorm(self.dropout(text_emb))

        item_emb = self._run_mamba_branch(item_emb, self.id_mamba_ffn)
        img_emb = self._run_mamba_branch(
            img_emb, self.img_mamba_ffn, self.detach_modal_mamba
        )
        text_emb = self._run_mamba_branch(
            text_emb, self.text_mamba_ffn, self.detach_modal_mamba
        )

        mm_emb = torch.cat(
            (self.img_alpha * img_emb, self.text_beta * text_emb, item_emb), dim=-1
        )
        return self.gather_indexes(mm_emb, item_seq_len - 1)

    def calculate_loss(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        pos_items = interaction[self.POS_ITEM_ID]
        seq_output = self.forward(item_seq, item_seq_len)

        if self.loss_type == "BPR":
            neg_items = interaction[self.NEG_ITEM_ID]
            pos_items_emb = self._item_representation(pos_items)
            neg_items_emb = self._item_representation(neg_items)
            pos_score = torch.sum(seq_output * pos_items_emb, dim=-1)
            neg_score = torch.sum(seq_output * neg_items_emb, dim=-1)
            return self.loss_fct(pos_score, neg_score)

        test_item_emb = self._item_representation()
        logits = torch.matmul(seq_output, test_item_emb.transpose(0, 1))
        return self.loss_fct(logits, pos_items)

    def predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        test_item = interaction[self.ITEM_ID]
        seq_output = self.forward(item_seq, item_seq_len)
        test_item_emb = self._item_representation(test_item)
        return torch.mul(seq_output, test_item_emb).sum(dim=1)

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        test_items_emb = self._item_representation()
        return torch.matmul(seq_output, test_items_emb.transpose(0, 1))


class MambaBlock(nn.Module):
    def __init__(
        self, d_model, d_state, d_conv, expand, dropout, num_layers, mamba_class=None
    ):
        super().__init__()
        self.num_layers = num_layers
        self.mamba_class = mamba_class
        self.fallback_mamba = TorchMambaFallback(d_model, d_conv, expand)
        if self.mamba_class is None:
            self.mamba = self.fallback_mamba
        else:
            self.mamba = self.mamba_class(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
        self.dropout = nn.Dropout(dropout)
        self.LayerNorm = nn.LayerNorm(d_model, eps=1e-12)

    def forward(self, input_tensor):
        mamba_layer = (
            self.fallback_mamba
            if self.mamba_class is not None and not input_tensor.is_cuda
            else self.mamba
        )
        hidden_states = mamba_layer(input_tensor)
        if self.num_layers == 1:
            hidden_states = self.LayerNorm(self.dropout(hidden_states))
        else:
            hidden_states = self.LayerNorm(self.dropout(hidden_states) + input_tensor)
        return hidden_states


class TorchMambaFallback(nn.Module):
    """Small sequence mixer used only when mamba_ssm is unavailable."""

    def __init__(self, d_model, d_conv, expand):
        super().__init__()
        inner_size = int(d_model * expand)
        self.in_proj = nn.Linear(d_model, inner_size * 2)
        self.conv = nn.Conv1d(
            inner_size,
            inner_size,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=inner_size,
        )
        self.activation = nn.SiLU()
        self.out_proj = nn.Linear(inner_size, d_model)

    def forward(self, input_tensor):
        seq_len = input_tensor.size(1)
        hidden, gate = self.in_proj(input_tensor).chunk(2, dim=-1)
        hidden = self.conv(hidden.transpose(1, 2))[:, :, :seq_len].transpose(1, 2)
        hidden = self.activation(hidden) * torch.sigmoid(gate)
        return self.out_proj(hidden)


class FeedForward(nn.Module):
    def __init__(self, d_model, inner_size, dropout=0.2):
        super().__init__()
        self.w_1 = nn.Linear(d_model, inner_size)
        self.w_2 = nn.Linear(inner_size, d_model)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.LayerNorm = nn.LayerNorm(d_model, eps=1e-12)

    def forward(self, input_tensor):
        hidden_states = self.w_1(input_tensor)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.dropout(hidden_states)

        hidden_states = self.w_2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states
