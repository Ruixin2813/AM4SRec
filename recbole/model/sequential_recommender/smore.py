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


class SMORE(GeneralRecommender):
    r"""RecBole-compatible SMORE.

    SMORE is a graph collaborative-filtering model for multimodal
    recommendation, not a next-item sequential encoder. The implementation is
    kept under ``sequential_recommender`` only to match this project's layout
    request; the model type remains ``GENERAL`` so RecBole trains it on raw
    user-item interactions with pairwise BPR negatives.
    """

    input_type = InputType.PAIRWISE

    def __init__(self, config, dataset):
        super().__init__(config, dataset)

        self.POS_ITEM_ID = self.ITEM_ID
        self.embedding_dim = int(
            _first_not_none(config, ["embedding_size", "embed_size", "hidden_size"], 64)
        )
        self.n_ui_layers = int(config["n_ui_layers"] or config["UI_layers"] or 3)
        self.n_layers = int(config["n_layers"] or 1)
        self.reg_weight = float(_first_not_none(config, ["reg_weight", "regs"], 1e-4))
        self.cl_loss = float(config["cl_loss"] or 0.01)
        self.temperature = float(config["temperature"] or 0.2)
        self.dropout_rate = float(config["dropout_rate"] or 0.0)
        self.initializer_range = float(config["initializer_range"] or 0.02)

        self.image_knn_k = int(config["image_knn_k"] or config["knn_topk"] or 40)
        self.text_knn_k = int(config["text_knn_k"] or config["knn_topk"] or 10)
        self.knn_batch_size = int(config["knn_batch_size"] or 256)
        self.knn_device = str(config["knn_device"] or "auto").lower()
        self.knn_min_sim = float(config["knn_min_sim"])
        self.item_graph_norm = config["item_graph_norm"] or "sym"
        self.ui_graph_norm = config["ui_graph_norm"] or "sym"
        self.binary_i2i_edges = _as_bool(config["binary_i2i_edges"], False)
        self.cache_modal_graph = _as_bool(config["cache_modal_graph"], True)

        self.modalities = self._parse_feature_cols(config["feature_cols"])
        if "image" not in self.modalities or "text" not in self.modalities:
            raise ValueError(
                "SMORE requires both image and text features because the "
                "spectrum fusion module convolves the two modalities together."
            )

        image_weight = self._load_modal_weight(config, dataset, "image")
        text_weight = self._load_modal_weight(config, dataset, "text")

        self.user_embedding = nn.Embedding(self.n_users, self.embedding_dim)
        self.item_id_embedding = nn.Embedding(self.n_items, self.embedding_dim)
        self.image_embedding = nn.Embedding.from_pretrained(image_weight, freeze=False)
        self.text_embedding = nn.Embedding.from_pretrained(text_weight, freeze=False)

        self.image_trs = nn.Linear(image_weight.size(1), self.embedding_dim)
        self.text_trs = nn.Linear(text_weight.size(1), self.embedding_dim)
        self.dropout = nn.Dropout(p=self.dropout_rate)
        self.softmax = nn.Softmax(dim=-1)

        self.query_v = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Tanh(),
            nn.Linear(self.embedding_dim, self.embedding_dim, bias=False),
        )
        self.query_t = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Tanh(),
            nn.Linear(self.embedding_dim, self.embedding_dim, bias=False),
        )
        self.gate_v = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid()
        )
        self.gate_t = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid()
        )
        self.gate_f = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid()
        )
        self.gate_image_prefer = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid()
        )
        self.gate_text_prefer = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid()
        )
        self.gate_fusion_prefer = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid()
        )

        fft_size = self.embedding_dim // 2 + 1
        self.image_complex_weight = nn.Parameter(torch.randn(1, fft_size, 2))
        self.text_complex_weight = nn.Parameter(torch.randn(1, fft_size, 2))
        self.fusion_complex_weight = nn.Parameter(torch.randn(1, fft_size, 2))

        inter_matrix = dataset.inter_matrix(form="coo").astype(np.float32)
        norm_adj, user_item_graph = self._build_ui_graphs(inter_matrix)
        image_adj = self._load_or_build_modal_graph(config, image_weight, "image")
        text_adj = self._load_or_build_modal_graph(config, text_weight, "text")
        fusion_adj = self._max_pool_fusion(image_adj, text_adj)

        self.register_buffer("norm_adj", norm_adj.coalesce())
        self.register_buffer("user_item_graph", user_item_graph.coalesce())
        self.register_buffer("image_adj", image_adj.coalesce())
        self.register_buffer("text_adj", text_adj.coalesce())
        self.register_buffer("fusion_adj", fusion_adj.coalesce())

        self.loss_fct = BPRLoss()
        self.restore_user_e = None
        self.restore_item_e = None
        self.other_parameter_name = ["restore_user_e", "restore_item_e"]

        self.apply(self._init_weights)
        with torch.no_grad():
            self.image_embedding.weight.copy_(image_weight)
            self.text_embedding.weight.copy_(text_weight)
            for embedding in (
                self.user_embedding,
                self.item_id_embedding,
                self.image_embedding,
                self.text_embedding,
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

    def pre_epoch_processing(self):
        pass

    def _build_ui_graphs(self, inter_matrix):
        rows = np.concatenate([inter_matrix.row, inter_matrix.col + self.n_users])
        cols = np.concatenate([inter_matrix.col + self.n_users, inter_matrix.row])
        data = np.ones(rows.shape[0], dtype=np.float32)
        graph = sp.coo_matrix(
            (data, (rows, cols)),
            shape=(self.n_users + self.n_items, self.n_users + self.n_items),
            dtype=np.float32,
        )
        norm_adj = _normalize_sparse_matrix(graph, self.ui_graph_norm)
        user_item_graph = norm_adj.tocsr()[: self.n_users, self.n_users :].tocoo()
        return _sp_matrix_to_torch_sparse(norm_adj), _sp_matrix_to_torch_sparse(
            user_item_graph
        )

    def _load_or_build_modal_graph(self, config, feature_weight, modality):
        explicit_path = config[f"{modality}_adj_path"]
        if explicit_path:
            return self._load_sparse_graph(explicit_path)

        cache_path = self._modal_graph_cache_path(config, modality)
        if self.cache_modal_graph and cache_path and os.path.isfile(cache_path):
            graph = torch.load(cache_path, map_location="cpu")
            if graph.is_sparse:
                return graph.float().coalesce()
            return graph.float().to_sparse().coalesce()

        topk = self.image_knn_k if modality == "image" else self.text_knn_k
        graph = self._build_feature_knn_graph(feature_weight, topk)
        if self.cache_modal_graph and cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            torch.save(graph.cpu().coalesce(), cache_path)
        return graph

    def _modal_graph_cache_path(self, config, modality):
        cache_dir = config["smore_cache_dir"]
        if not cache_dir:
            cache_dir = config["data_path"]
        if not cache_dir:
            return None
        dataset_name = str(config["dataset"]).split("/")[-1]
        topk = self.image_knn_k if modality == "image" else self.text_knn_k
        filename = (
            f"{dataset_name}_smore_{modality}_adj_k{topk}_"
            f"{self.item_graph_norm}_bin{int(self.binary_i2i_edges)}.pt"
        )
        return os.path.join(cache_dir, filename)

    def _load_sparse_graph(self, path):
        if not os.path.isfile(path):
            raise ValueError(f"Graph path [{path}] does not exist.")
        lower_path = path.lower()
        if lower_path.endswith((".pt", ".pth")):
            graph = torch.load(path, map_location="cpu")
            if graph.is_sparse:
                return graph.float().coalesce()
            return graph.float().to_sparse().coalesce()
        if lower_path.endswith(".npz"):
            return _sp_matrix_to_torch_sparse(sp.load_npz(path))
        array = np.load(path)
        return _sp_matrix_to_torch_sparse(sp.coo_matrix(array.astype(np.float32)))

    def _build_feature_knn_graph(self, feature_weight, topk):
        if self.knn_device == "auto":
            knn_device = self.device if str(self.device).startswith("cuda") else "cpu"
        else:
            knn_device = self.knn_device
        feature = feature_weight.detach().float().to(knn_device)
        feature = F.normalize(feature, p=2, dim=1, eps=1e-12)
        feature[~torch.isfinite(feature)] = 0.0

        num_items = feature.size(0)
        k = min(max(int(topk), 1), num_items)
        rows, cols, values = [], [], []
        for start in range(0, num_items, self.knn_batch_size):
            end = min(start + self.knn_batch_size, num_items)
            sim = torch.matmul(feature[start:end], feature.t())
            knn_val, knn_ind = torch.topk(sim, k=k, dim=1)
            mask = knn_val > self.knn_min_sim
            if not mask.any():
                continue
            row_index = torch.arange(start, end, device=knn_ind.device).view(
                -1, 1
            ).expand_as(knn_ind)
            rows.append(row_index[mask].cpu().numpy())
            cols.append(knn_ind[mask].cpu().numpy())
            if self.binary_i2i_edges:
                values.append(np.ones(int(mask.sum()), dtype=np.float32))
            else:
                values.append(knn_val[mask].detach().cpu().numpy().astype(np.float32))

        if not rows:
            self.logger.warning(
                "No positive KNN edges were built for SMORE; falling back to "
                "an identity item graph."
            )
            graph = sp.eye(num_items, dtype=np.float32, format="coo")
        else:
            graph = sp.coo_matrix(
                (
                    np.concatenate(values),
                    (np.concatenate(rows), np.concatenate(cols)),
                ),
                shape=(num_items, num_items),
                dtype=np.float32,
            )
            graph.sum_duplicates()
        graph = _normalize_sparse_matrix(graph, self.item_graph_norm)
        return _sp_matrix_to_torch_sparse(graph)

    def _max_pool_fusion(self, image_adj, text_adj):
        image_adj = image_adj.coalesce()
        text_adj = text_adj.coalesce()
        image_indices = image_adj.indices()
        text_indices = text_adj.indices()
        combined_indices = torch.cat((image_indices, text_indices), dim=1)
        combined_indices, unique_idx = torch.unique(
            combined_indices, dim=1, return_inverse=True
        )

        combined_values_image = torch.full(
            (combined_indices.size(1),), float("-inf"), dtype=torch.float32
        )
        combined_values_text = torch.full(
            (combined_indices.size(1),), float("-inf"), dtype=torch.float32
        )
        combined_values_image[unique_idx[: image_indices.size(1)]] = image_adj.values()
        combined_values_text[unique_idx[image_indices.size(1) :]] = text_adj.values()
        combined_values = torch.max(
            torch.stack((combined_values_image, combined_values_text)), dim=0
        ).values
        return torch.sparse_coo_tensor(
            combined_indices, combined_values, image_adj.size()
        ).coalesce()

    def spectrum_convolution(self, image_embeds, text_embeds):
        image_fft = torch.fft.rfft(image_embeds, dim=1, norm="ortho")
        text_fft = torch.fft.rfft(text_embeds, dim=1, norm="ortho")

        image_complex_weight = torch.view_as_complex(self.image_complex_weight)
        text_complex_weight = torch.view_as_complex(self.text_complex_weight)
        fusion_complex_weight = torch.view_as_complex(self.fusion_complex_weight)

        image_conv = torch.fft.irfft(
            image_fft * image_complex_weight,
            n=image_embeds.shape[1],
            dim=1,
            norm="ortho",
        )
        text_conv = torch.fft.irfft(
            text_fft * text_complex_weight,
            n=text_embeds.shape[1],
            dim=1,
            norm="ortho",
        )
        fusion_conv = torch.fft.irfft(
            text_fft * image_fft * fusion_complex_weight,
            n=text_embeds.shape[1],
            dim=1,
            norm="ortho",
        )
        return image_conv, text_conv, fusion_conv

    def forward(self, train=False):
        image_feats = self.image_trs(self.image_embedding.weight)
        text_feats = self.text_trs(self.text_embedding.weight)
        image_conv, text_conv, fusion_conv = self.spectrum_convolution(
            image_feats, text_feats
        )

        image_item_embeds = self.item_id_embedding.weight * self.gate_v(image_conv)
        text_item_embeds = self.item_id_embedding.weight * self.gate_t(text_conv)
        fusion_item_embeds = self.item_id_embedding.weight * self.gate_f(fusion_conv)

        ego_embeddings = torch.cat(
            [self.user_embedding.weight, self.item_id_embedding.weight], dim=0
        )
        all_embeddings = [ego_embeddings]
        for _ in range(self.n_ui_layers):
            ego_embeddings = torch.sparse.mm(self.norm_adj, ego_embeddings)
            all_embeddings.append(ego_embeddings)
        content_embeds = torch.stack(all_embeddings, dim=1).mean(dim=1)

        for _ in range(self.n_layers):
            image_item_embeds = torch.sparse.mm(self.image_adj, image_item_embeds)
            text_item_embeds = torch.sparse.mm(self.text_adj, text_item_embeds)
            fusion_item_embeds = torch.sparse.mm(self.fusion_adj, fusion_item_embeds)

        image_user_embeds = torch.sparse.mm(self.user_item_graph, image_item_embeds)
        text_user_embeds = torch.sparse.mm(self.user_item_graph, text_item_embeds)
        fusion_user_embeds = torch.sparse.mm(self.user_item_graph, fusion_item_embeds)

        image_embeds = torch.cat([image_user_embeds, image_item_embeds], dim=0)
        text_embeds = torch.cat([text_user_embeds, text_item_embeds], dim=0)
        fusion_embeds = torch.cat([fusion_user_embeds, fusion_item_embeds], dim=0)

        agg_image_embeds = self.softmax(self.query_v(fusion_embeds)) * image_embeds
        agg_text_embeds = self.softmax(self.query_t(fusion_embeds)) * text_embeds

        image_prefer = self.dropout(self.gate_image_prefer(content_embeds))
        text_prefer = self.dropout(self.gate_text_prefer(content_embeds))
        fusion_prefer = self.dropout(self.gate_fusion_prefer(content_embeds))

        agg_image_embeds = image_prefer * agg_image_embeds
        agg_text_embeds = text_prefer * agg_text_embeds
        fusion_embeds = fusion_prefer * fusion_embeds
        side_embeds = torch.mean(
            torch.stack([agg_image_embeds, agg_text_embeds, fusion_embeds]), dim=0
        )
        all_embeds = content_embeds + side_embeds
        user_embeds, item_embeds = torch.split(
            all_embeds, [self.n_users, self.n_items], dim=0
        )
        if train:
            return user_embeds, item_embeds, side_embeds, content_embeds
        return user_embeds, item_embeds

    def _get_all_embeddings(self):
        if not self.training and self.restore_user_e is not None:
            return self.restore_user_e, self.restore_item_e
        user_embeddings, item_embeddings = self.forward(train=False)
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
                "SMORE uses BPR pairwise training and requires negative items. "
                "Set train_neg_sample_args to {distribution: uniform, sample_num: 1}."
            )
        neg_items = interaction[self.NEG_ITEM_ID]

        user_embeddings, item_embeddings, side_embeds, content_embeds = self.forward(
            train=True
        )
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

        side_users, side_items = torch.split(
            side_embeds, [self.n_users, self.n_items], dim=0
        )
        content_users, content_items = torch.split(
            content_embeds, [self.n_users, self.n_items], dim=0
        )
        cl_loss = self.info_nce(
            side_items[pos_items], content_items[pos_items], self.temperature
        ) + self.info_nce(side_users[users], content_users[users], self.temperature)
        return mf_loss + self.reg_weight * regularizer + self.cl_loss * cl_loss

    def predict(self, interaction):
        users = interaction[self.USER_ID]
        items = interaction[self.ITEM_ID]
        user_embeddings, item_embeddings = self._get_all_embeddings()
        return torch.mul(user_embeddings[users], item_embeddings[items]).sum(dim=1)

    def full_sort_predict(self, interaction):
        users = interaction[self.USER_ID]
        user_embeddings, item_embeddings = self._get_all_embeddings()
        return torch.matmul(user_embeddings[users], item_embeddings.transpose(0, 1))

    def info_nce(self, view1, view2, temperature):
        if view1.numel() == 0 or view2.numel() == 0:
            return view1.new_tensor(0.0)
        view1 = F.normalize(view1, p=2, dim=1)
        view2 = F.normalize(view2, p=2, dim=1)
        pos_score = torch.exp(torch.mul(view1, view2).sum(dim=1) / temperature)
        ttl_score = torch.exp(torch.matmul(view1, view2.t()) / temperature).sum(dim=1)
        return -torch.log((pos_score + 1e-12) / (ttl_score + 1e-12)).mean()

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
            raise ValueError("feature_cols must contain image and text.")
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
        weight = self._map_feature_source(source, config, dataset, modality, path)
        self._check_feature_size(config, modality, weight.size(1))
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
