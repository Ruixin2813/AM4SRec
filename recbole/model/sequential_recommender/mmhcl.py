# -*- coding: utf-8 -*-

import ast
import json
import os
import pickle

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import nn

from recbole.model.abstract_recommender import GeneralRecommender
from recbole.model.loss import BPRLoss
from recbole.utils import InputType


class MMHCL(GeneralRecommender):
    r"""RecBole-compatible MMHCL.

    The original MMHCL implementation is a graph collaborative-filtering model,
    not a next-item sequence encoder. The file lives under
    ``sequential_recommender`` because that is where this project requested it,
    but the model type is deliberately general recommendation so RecBole uses
    raw user-item interactions instead of sequential prefix augmentation:

    * the training interactions are converted to a user-item graph;
    * a user-user graph is built from shared training items;
    * an item-item hypergraph is built from KNN graphs over item modal features;
    * optimization follows the original BPR + user/item contrastive losses.
    """

    input_type = InputType.PAIRWISE

    def __init__(self, config, dataset):
        super().__init__(config, dataset)

        self.POS_ITEM_ID = self.ITEM_ID
        self.embedding_size = int(
            _first_not_none(config, ["embedding_size", "embed_size", "hidden_size"], 64)
        )
        self.ui_layers = int(_first_not_none(config, ["UI_layers", "ui_layers", "n_layers"], 2))
        self.user_layers = int(
            _first_not_none(config, ["User_layers", "user_layers"], 3)
        )
        self.item_layers = int(
            _first_not_none(config, ["Item_layers", "item_layers"], 2)
        )
        self.user_loss_ratio = float(
            _first_not_none(config, ["user_loss_ratio", "lambda_user"], 0.03)
        )
        self.item_loss_ratio = float(
            _first_not_none(config, ["item_loss_ratio", "lambda_item"], 0.07)
        )
        self.temperature = float(config["temperature"] or 0.6)
        self.reg_weight = float(_first_not_none(config, ["reg_weight", "regs"], 1e-3))
        self.cf_model = str(config["cf_model"] or "LightGCN")
        self.cf_model = self.cf_model.upper()
        self.contrastive_batch_size = int(config["contrastive_batch_size"] or 512)
        self.contrastive_node_sample_size = int(
            _first_not_none(
                config, ["contrastive_node_sample_size", "cl_node_sample_size"], 2048
            )
        )
        self.initializer_range = float(config["initializer_range"] or 0.02)

        self.modalities = self._parse_feature_cols(config["feature_cols"])
        feature_weights = [
            self._load_modal_weight(config, dataset, modality)
            for modality in self.modalities
        ]
        self.feature_sizes = [weight.size(1) for weight in feature_weights]
        for modality, feature_size in zip(self.modalities, self.feature_sizes):
            self._check_feature_size(config, modality, feature_size)

        self.user_ui_embedding = nn.Embedding(self.n_users, self.embedding_size)
        self.item_ui_embedding = nn.Embedding(self.n_items, self.embedding_size)
        self.uu_embedding = nn.Embedding(self.n_users, self.embedding_size)
        self.ii_embedding = nn.Embedding(self.n_items, self.embedding_size)

        self.layer_dims = self._resolve_ngcf_layer_dims(config)
        self.graph_output_size = (
            self.layer_dims[-1] if self.cf_model == "NGCF" else self.embedding_size
        )
        self.uu_projection = self._build_projection(self.embedding_size, self.graph_output_size)
        self.ii_projection = self._build_projection(self.embedding_size, self.graph_output_size)

        if self.cf_model == "NGCF":
            self.gc_linear_list = nn.ModuleList()
            self.bi_linear_list = nn.ModuleList()
            self.dropout_list = nn.ModuleList()
            message_dropout = float(config["message_dropout"] or 0.1)
            for in_size, out_size in zip(self.layer_dims[:-1], self.layer_dims[1:]):
                self.gc_linear_list.append(nn.Linear(in_size, out_size))
                self.bi_linear_list.append(nn.Linear(in_size, out_size))
                self.dropout_list.append(nn.Dropout(message_dropout))
        elif self.cf_model not in {"LIGHTGCN", "MF"}:
            raise ValueError("cf_model must be one of ['LightGCN', 'NGCF', 'MF'].")

        inter_matrix = dataset.inter_matrix(form="coo").astype(np.float32)
        ui_graph = self._build_ui_graph(config, inter_matrix)
        user_graph = self._build_user_graph(config, inter_matrix)
        item_graph = self._build_item_graph(config, feature_weights)

        self.register_buffer("ui_graph", ui_graph.coalesce())
        self.register_buffer("user_graph", user_graph.coalesce())
        self.register_buffer("item_graph", item_graph.coalesce())

        self.loss_fct = BPRLoss()
        self.restore_user_e = None
        self.restore_item_e = None
        self.other_parameter_name = ["restore_user_e", "restore_item_e"]

        self.apply(self._init_weights)
        with torch.no_grad():
            for embedding in (
                self.user_ui_embedding,
                self.item_ui_embedding,
                self.uu_embedding,
                self.ii_embedding,
            ):
                if embedding.weight.size(0) > 0:
                    embedding.weight[0].fill_(0.0)

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            nn.init.xavier_uniform_(module.weight)
        elif isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()

    def _build_projection(self, input_size, output_size):
        if input_size == output_size:
            return nn.Identity()
        return nn.Linear(input_size, output_size, bias=False)

    def _resolve_ngcf_layer_dims(self, config):
        raw_dims = _parse_int_list(
            _first_not_none(config, ["weight_size", "hidden_size_list"], None),
            default=[],
        )
        if not raw_dims:
            return [self.embedding_size] * (self.ui_layers + 1)
        if len(raw_dims) == 1:
            return [self.embedding_size] + raw_dims * self.ui_layers
        if len(raw_dims) == self.ui_layers:
            return [self.embedding_size] + raw_dims
        if len(raw_dims) >= self.ui_layers + 1:
            dims = raw_dims[: self.ui_layers + 1]
            if dims[0] != self.embedding_size:
                dims = [self.embedding_size] + dims[: self.ui_layers]
            return dims
        raise ValueError(
            f"weight_size/hidden_size_list must provide 1, {self.ui_layers}, "
            f"or {self.ui_layers + 1} dimensions, got {raw_dims}."
        )

    def _build_ui_graph(self, config, inter_matrix):
        norm_type = config["ui_graph_norm"] or config["norm_type"] or "sym"
        rows = np.concatenate([inter_matrix.row, inter_matrix.col + self.n_users])
        cols = np.concatenate([inter_matrix.col + self.n_users, inter_matrix.row])
        data = np.ones(rows.shape[0], dtype=np.float32)
        graph = sp.coo_matrix(
            (data, (rows, cols)),
            shape=(self.n_users + self.n_items, self.n_users + self.n_items),
            dtype=np.float32,
        )
        graph = _normalize_sparse_matrix(graph, norm_type)
        return _sp_matrix_to_torch_sparse(graph)

    def _build_user_graph(self, config, inter_matrix):
        norm_type = config["user_graph_norm"] or "rw"
        graph = (inter_matrix @ inter_matrix.T).astype(np.float32).tocoo()
        graph.setdiag(0)
        graph.eliminate_zeros()
        graph = _normalize_sparse_matrix(graph, norm_type)
        return _sp_matrix_to_torch_sparse(graph)

    def _build_item_graph(self, config, feature_weights):
        graph_path = config["item_graph_path"] or config["i2i_graph_path"]
        if graph_path:
            graph = self._load_graph_source(graph_path)
            return graph

        norm_type = config["item_graph_norm"] or config["norm_type"] or "sym"
        item_graph = None
        for modality, weight in zip(self.modalities, feature_weights):
            knn_graph = self._build_feature_knn_graph(config, weight, modality)
            modal_graph = (knn_graph @ knn_graph.T).astype(np.float32).tocoo()
            item_graph = modal_graph if item_graph is None else item_graph + modal_graph

        if item_graph is None:
            item_graph = sp.eye(self.n_items, dtype=np.float32, format="coo")
        item_graph = _normalize_sparse_matrix(item_graph, norm_type)
        return _sp_matrix_to_torch_sparse(item_graph)

    def _load_graph_source(self, path):
        if not os.path.isfile(path):
            raise ValueError(f"item_graph_path [{path}] does not exist.")
        lower_path = path.lower()
        if lower_path.endswith((".pt", ".pth")):
            graph = torch.load(path, map_location="cpu")
            if graph.is_sparse:
                return graph.float()
            graph = graph.float().to_sparse()
            return graph
        if lower_path.endswith(".npz"):
            graph = sp.load_npz(path)
            return _sp_matrix_to_torch_sparse(graph)
        array = np.load(path)
        graph = sp.coo_matrix(array.astype(np.float32))
        return _sp_matrix_to_torch_sparse(graph)

    def _build_feature_knn_graph(self, config, feature_weight, modality):
        topk = _resolve_knn_topk(config)
        if topk <= 0:
            raise ValueError("knn_topk must be a positive integer.")

        batch_size = int(config["knn_batch_size"] or config["knn_feature_batch_size"] or 256)
        binary_edges = _as_bool(config["binary_i2i_edges"], True)
        min_sim = float(config["knn_min_sim"] if config["knn_min_sim"] is not None else 0.0)

        feature = feature_weight.detach().cpu().float()
        feature = F.normalize(feature, p=2, dim=1, eps=1e-12)
        feature[~torch.isfinite(feature)] = 0.0

        num_items = feature.size(0)
        k = min(topk, num_items)
        rows, cols, values = [], [], []
        for start in range(0, num_items, batch_size):
            end = min(start + batch_size, num_items)
            sim = torch.matmul(feature[start:end], feature.t())
            knn_val, knn_ind = torch.topk(sim, k=k, dim=1)
            mask = knn_val > min_sim
            if not mask.any():
                continue
            row_index = torch.arange(start, end).view(-1, 1).expand_as(knn_ind)
            rows.append(row_index[mask].numpy())
            cols.append(knn_ind[mask].numpy())
            if binary_edges:
                values.append(np.ones(int(mask.sum()), dtype=np.float32))
            else:
                values.append(knn_val[mask].numpy().astype(np.float32))

        if not rows:
            self.logger.warning(
                f"No positive KNN edges were built for modality [{modality}]; "
                "falling back to an identity item graph for this modality."
            )
            return sp.eye(num_items, dtype=np.float32, format="coo")

        graph = sp.coo_matrix(
            (
                np.concatenate(values),
                (np.concatenate(rows), np.concatenate(cols)),
            ),
            shape=(num_items, num_items),
            dtype=np.float32,
        )
        graph.sum_duplicates()
        return graph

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
            modalities.append(col)
        if not modalities:
            raise ValueError("feature_cols must contain at least one modality.")
        return modalities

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

    def _propagate_hyper_graphs(self):
        ii_emb = self.ii_embedding.weight
        uu_emb = self.uu_embedding.weight

        if self.item_loss_ratio != 0:
            for _ in range(self.item_layers):
                ii_emb = torch.sparse.mm(self.item_graph, ii_emb)

        if self.user_loss_ratio != 0:
            for _ in range(self.user_layers):
                uu_emb = torch.sparse.mm(self.user_graph, uu_emb)

        ii_view = self.ii_projection(ii_emb)
        uu_view = self.uu_projection(uu_emb)
        return ii_view, uu_view

    def _propagate_ui_graph(self):
        if self.cf_model == "MF":
            return self.user_ui_embedding.weight, self.item_ui_embedding.weight

        ego_embeddings = torch.cat(
            (self.user_ui_embedding.weight, self.item_ui_embedding.weight), dim=0
        )
        all_embeddings = [ego_embeddings]

        if self.cf_model == "LIGHTGCN":
            for _ in range(self.ui_layers):
                ego_embeddings = torch.sparse.mm(self.ui_graph, ego_embeddings)
                all_embeddings.append(ego_embeddings)
        else:
            for layer_idx in range(self.ui_layers):
                side_embeddings = torch.sparse.mm(self.ui_graph, ego_embeddings)
                sum_embeddings = F.leaky_relu(
                    self.gc_linear_list[layer_idx](side_embeddings)
                )
                bi_embeddings = torch.mul(ego_embeddings, side_embeddings)
                bi_embeddings = F.leaky_relu(
                    self.bi_linear_list[layer_idx](bi_embeddings)
                )
                ego_embeddings = sum_embeddings + bi_embeddings
                ego_embeddings = self.dropout_list[layer_idx](ego_embeddings)
                all_embeddings.append(F.normalize(ego_embeddings, p=2, dim=1))

        all_embeddings = torch.stack(all_embeddings, dim=1).mean(dim=1)
        return torch.split(all_embeddings, [self.n_users, self.n_items], dim=0)

    def forward(self):
        ii_view, uu_view = self._propagate_hyper_graphs()
        u_ui_emb, i_ui_emb = self._propagate_ui_graph()

        if self.item_loss_ratio != 0:
            i_ui_emb = i_ui_emb + F.normalize(ii_view, p=2, dim=1)
        if self.user_loss_ratio != 0:
            u_ui_emb = u_ui_emb + F.normalize(uu_view, p=2, dim=1)

        return u_ui_emb, i_ui_emb, ii_view, uu_view

    def _get_all_embeddings(self):
        if not self.training and self.restore_user_e is not None:
            return self.restore_user_e, self.restore_item_e

        user_embeddings, item_embeddings, _, _ = self.forward()
        if not self.training:
            self.restore_user_e = user_embeddings
            self.restore_item_e = item_embeddings
        return user_embeddings, item_embeddings

    def calculate_loss(self, interaction):
        if self.restore_user_e is not None or self.restore_item_e is not None:
            self.restore_user_e, self.restore_item_e = None, None

        users = interaction[self.USER_ID]
        pos_items = interaction[self.POS_ITEM_ID]
        if self.NEG_ITEM_ID not in interaction:
            raise ValueError(
                "MMHCL uses BPR pairwise training and requires negative items. "
                "Set train_neg_sample_args to a uniform/popularity sampler, e.g. "
                "{distribution: uniform, sample_num: 1}."
            )
        neg_items = interaction[self.NEG_ITEM_ID]

        user_embeddings, item_embeddings, ii_view, uu_view = self.forward()
        user_batch = user_embeddings[users]
        pos_batch = item_embeddings[pos_items]
        neg_batch = item_embeddings[neg_items]

        pos_scores = torch.mul(user_batch, pos_batch).sum(dim=1)
        neg_scores = torch.mul(user_batch, neg_batch).sum(dim=1)
        mf_loss = self.loss_fct(pos_scores, neg_scores)

        regularizer = (
            0.5 * user_batch.pow(2).sum()
            + 0.5 * pos_batch.pow(2).sum()
            + 0.5 * neg_batch.pow(2).sum()
        ) / max(users.size(0), 1)
        loss = mf_loss + self.reg_weight * regularizer

        if self.item_loss_ratio != 0:
            item_cl_ids = self._contrastive_indices(
                torch.cat((pos_items, neg_items)), self.n_items
            )
            loss = loss + self.item_loss_ratio * self.batched_contrastive_loss(
                item_embeddings[item_cl_ids],
                ii_view[item_cl_ids],
                self.contrastive_batch_size,
            )
        if self.user_loss_ratio != 0:
            user_cl_ids = self._contrastive_indices(users, self.n_users)
            loss = loss + self.user_loss_ratio * self.batched_contrastive_loss(
                user_embeddings[user_cl_ids],
                uu_view[user_cl_ids],
                self.contrastive_batch_size,
            )
        return loss

    def _contrastive_indices(self, required_indices, num_nodes):
        device = required_indices.device
        sample_size = self.contrastive_node_sample_size
        if sample_size <= 0 or sample_size >= num_nodes - 1:
            return torch.arange(1, num_nodes, dtype=torch.long, device=device)

        required_indices = required_indices.long()
        required_indices = required_indices[
            (required_indices > 0) & (required_indices < num_nodes)
        ].unique()
        if required_indices.numel() >= sample_size:
            perm = torch.randperm(required_indices.numel(), device=device)
            return required_indices[perm[:sample_size]]

        random_indices = torch.randperm(num_nodes - 1, device=device) + 1
        if required_indices.numel() == 0:
            return random_indices[:sample_size]
        indices = torch.cat((required_indices, random_indices)).unique()
        return indices[:sample_size]

    def predict(self, interaction):
        users = interaction[self.USER_ID]
        items = interaction[self.ITEM_ID]
        user_embeddings, item_embeddings = self._get_all_embeddings()
        return torch.mul(user_embeddings[users], item_embeddings[items]).sum(dim=1)

    def full_sort_predict(self, interaction):
        users = interaction[self.USER_ID]
        user_embeddings, item_embeddings = self._get_all_embeddings()
        scores = torch.matmul(user_embeddings[users], item_embeddings.transpose(0, 1))
        return scores

    def batched_contrastive_loss(self, z1, z2, batch_size=4096):
        if z1.numel() == 0 or z2.numel() == 0:
            return z1.new_tensor(0.0)
        device = z1.device
        num_nodes = z1.size(0)
        num_batches = (num_nodes - 1) // batch_size + 1
        indices = torch.arange(0, num_nodes, device=device)
        losses = []

        for batch_idx in range(num_batches):
            mask = indices[batch_idx * batch_size : (batch_idx + 1) * batch_size]
            refl_sim = torch.exp(self.sim(z1[mask], z1) / self.temperature)
            between_sim = torch.exp(self.sim(z1[mask], z2) / self.temperature)
            diag = between_sim[:, batch_idx * batch_size : (batch_idx + 1) * batch_size].diag()
            denom = (
                refl_sim.sum(1)
                + between_sim.sum(1)
                - refl_sim[:, batch_idx * batch_size : (batch_idx + 1) * batch_size].diag()
            )
            losses.append(-torch.log((diag + 1e-12) / (denom + 1e-12)))
        return torch.cat(losses).mean()

    def sim(self, z1, z2):
        z1 = F.normalize(z1, p=2, dim=1)
        z2 = F.normalize(z2, p=2, dim=1)
        return torch.mm(z1, z2.t())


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


def _parse_int_list(value, default):
    if value is None:
        return list(default)
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, (list, tuple)):
                value = parsed
            else:
                value = [parsed]
        except (SyntaxError, ValueError):
            value = [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    return [int(value)]


def _as_bool(value, default):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _resolve_knn_topk(config):
    value = config["knn_topk"]
    if value is None:
        value = config["mmhcl_topk"]
    if value is None:
        value = config["i2i_topk"]
    if value is None:
        metric_topk = config["topk"]
        value = metric_topk if isinstance(metric_topk, int) else 5
    return int(value)


def _normalize_sparse_matrix(matrix, norm_type):
    norm_type = str(norm_type or "origin").lower()
    matrix = matrix.astype(np.float32).tocoo()
    if norm_type == "origin":
        return matrix
    if norm_type in {"sym", "2sym"}:
        rowsum = np.asarray(matrix.sum(axis=1)).flatten()
        d_inv = np.power(rowsum, -0.5, where=rowsum != 0)
        d_inv[rowsum == 0] = 0.0
        d_mat = sp.diags(d_inv)
        return (d_mat @ matrix @ d_mat).tocoo()
    if norm_type in {"rw", "row"}:
        rowsum = np.asarray(matrix.sum(axis=1)).flatten()
        d_inv = np.power(rowsum, -1.0, where=rowsum != 0)
        d_inv[rowsum == 0] = 0.0
        d_mat = sp.diags(d_inv)
        return (d_mat @ matrix).tocoo()
    raise ValueError(f"Unsupported graph normalization [{norm_type}].")


def _sp_matrix_to_torch_sparse(matrix):
    matrix = matrix.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((matrix.row, matrix.col)).astype(np.int64))
    values = torch.from_numpy(matrix.data)
    shape = torch.Size(matrix.shape)
    return torch.sparse_coo_tensor(indices, values, shape).coalesce()
