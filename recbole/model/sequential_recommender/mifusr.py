# -*- coding: utf-8 -*-

import json
import os
import pickle
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import nn

from recbole.model.abstract_recommender import SequentialRecommender


class Trans(nn.Module):
    def forward(self, user_embeds, head_embeds, tail_embeds):
        relation_embeds = (user_embeds + head_embeds).unsqueeze(-2)
        return -torch.norm(relation_embeds - tail_embeds, p=2, dim=-1)


class SparseGNNLayer(nn.Module):
    def __init__(self, n_layers, adj_mat, use_residual=True, mean_features=False):
        super().__init__()
        self.n_layers = n_layers
        self.use_residual = use_residual
        self.mean_features = mean_features

        adj_mat = adj_mat.coalesce()
        indices = adj_mat.indices()
        self.register_buffer("_rows", indices[0])
        self.register_buffer("_cols", indices[1])
        self.register_buffer("_data", adj_mat.values().view(-1, 1))

    def forward(self, x):
        ego_embeds = x
        all_embeddings = [ego_embeds]
        for _ in range(self.n_layers):
            side_embeds = torch.zeros_like(ego_embeds)
            side_embeds.index_add_(0, self._rows, ego_embeds[self._cols] * self._data)
            if self.use_residual:
                ego_embeds = ego_embeds + side_embeds
            else:
                ego_embeds = side_embeds
            all_embeddings.append(ego_embeds)

        if self.mean_features:
            out_embeds = torch.stack(all_embeddings, dim=1).mean(dim=1)
        else:
            out_embeds = ego_embeds
        return out_embeds, all_embeddings


class MINE(nn.Module):
    def __init__(self, input_dim, hidden_size):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
            nn.BatchNorm1d(1),
        )

    def forward(self, x, y):
        batch_size = x.size(0)
        if batch_size <= 1:
            return x.new_zeros(())

        tiled_x = torch.cat([x, x], dim=0)
        shuffled_y = y[torch.randperm(batch_size, device=y.device)]
        concat_y = torch.cat([y, shuffled_y], dim=0)
        logits = self.layers(torch.cat([tiled_x, concat_y], dim=1))

        pred_xy = logits[:batch_size]
        pred_x_y = logits[batch_size:]
        marginal_log_mean = torch.logsumexp(pred_x_y.squeeze(-1), dim=0)
        marginal_log_mean = marginal_log_mean - pred_x_y.new_tensor(batch_size).log()
        return torch.mean(pred_xy) - marginal_log_mean


class MiFuSR(SequentialRecommender):
    r"""RecBole implementation of MiFuSR.

    MiFuSR builds visual and textual item representations with an item transition
    graph, then scores next-item candidates with a TransE-style user-specific
    translation. This port keeps RecBole's sequential data pipeline and supports
    either item-side feature fields or external multimodal feature matrices.
    """

    def __init__(self, config, dataset):
        super().__init__(config, dataset)

        self.n_users = dataset.num(self.USER_ID)
        self.hidden_size = int(config["hidden_size"] or config["n_dim"] or 64)
        self.n_layers = int(config["n_layers"] or 3)
        self.norm_type = config["norm_type"] or "rw"
        self.long_term = self._as_bool(config["long_term"], False)
        self.mi_max = float(config["mi_max"] or 0.8)
        self.mi_min = float(config["mi_min"] or 0.2)
        self.reg_weight = float(config["reg_weight"] or config["reg"] or 1e-3)
        self.initializer_range = float(config["initializer_range"] or 0.01)
        self.loss_type = config["loss_type"] or "BPR"
        self.bpr_loss_reduction = config["bpr_loss_reduction"] or "sum"
        self.mine_learning_rate = float(
            config["mine_learning_rate"] or config["learning_rate"] or 1e-3
        )
        self.update_mine = self._as_bool(config["update_mine"], True)
        self.graph_source = config["graph_source"] or "train"
        self.mean_gnn_features = self._as_bool(config["mean_gnn_features"], False)
        self.all_item_chunk_size = int(config["all_item_chunk_size"] or 0)
        self.modal_feature_trainable = self._as_bool(
            config["modal_feature_trainable"], False
        )

        image_weight = self._load_modal_weight(config, dataset, "image")
        text_weight = self._load_modal_weight(config, dataset, "text")
        self.image_feature_size = image_weight.size(1)
        self.text_feature_size = text_weight.size(1)
        self._check_feature_size(config, "image", self.image_feature_size)
        self._check_feature_size(config, "text", self.text_feature_size)

        self.image_embedding = nn.Embedding.from_pretrained(
            image_weight,
            freeze=not self._as_bool(
                config["image_feature_trainable"], self.modal_feature_trainable
            ),
            padding_idx=0,
        )
        self.text_embedding = nn.Embedding.from_pretrained(
            text_weight,
            freeze=not self._as_bool(
                config["text_feature_trainable"], self.modal_feature_trainable
            ),
            padding_idx=0,
        )
        self.image_linear = nn.Linear(self.image_feature_size, self.hidden_size)
        self.text_linear = nn.Linear(self.text_feature_size, self.hidden_size)

        seq_graph = self._build_item_transition_graph(dataset).to(self.device)
        self.image_gnn = SparseGNNLayer(
            self.n_layers,
            seq_graph,
            use_residual=True,
            mean_features=self.mean_gnn_features,
        )
        self.text_gnn = SparseGNNLayer(
            self.n_layers,
            seq_graph,
            use_residual=True,
            mean_features=self.mean_gnn_features,
        )

        self.user_embedding = nn.Embedding(self.n_users, self.hidden_size)
        self.item_bias = nn.Embedding(self.n_items, 1, padding_idx=0)
        self.trans = Trans()

        self.mine_max = MINE(self.hidden_size * 2, self.hidden_size)
        self.mine_image_min = MINE(self.hidden_size * 2, self.hidden_size)
        self.mine_text_min = MINE(self.hidden_size * 2, self.hidden_size)
        self.mine_optimizer = torch.optim.Adam(
            self._mine_parameters(), lr=self.mine_learning_rate
        )

        if self.loss_type == "CE":
            self.loss_fct = nn.CrossEntropyLoss()
        elif self.loss_type != "BPR":
            raise NotImplementedError("Make sure 'loss_type' in ['BPR', 'CE']!")

        if self.bpr_loss_reduction not in {"sum", "mean"}:
            raise ValueError("bpr_loss_reduction should be 'sum' or 'mean'.")

        self.reset_parameters()
        with torch.no_grad():
            self.image_embedding.weight.copy_(image_weight)
            self.text_embedding.weight.copy_(text_weight)
            self.image_embedding.weight[0].fill_(0.0)
            self.text_embedding.weight[0].fill_(0.0)
            self.item_bias.weight.fill_(0.0)
        self._set_mine_requires_grad(False)

    def _as_bool(self, value, default):
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.lower() in {"1", "true", "yes", "y"}
        return bool(value)

    def reset_parameters(self):
        nn.init.normal_(self.user_embedding.weight, mean=0.0, std=self.initializer_range)
        self.image_linear.reset_parameters()
        self.text_linear.reset_parameters()
        nn.init.zeros_(self.item_bias.weight)

    def _mine_modules(self):
        return [self.mine_max, self.mine_image_min, self.mine_text_min]

    def _mine_parameters(self):
        params = []
        for module in self._mine_modules():
            params.extend(list(module.parameters()))
        return params

    def _set_mine_requires_grad(self, requires_grad):
        for parameter in self._mine_parameters():
            parameter.requires_grad_(requires_grad)

    def _clear_mine_grad(self):
        for parameter in self._mine_parameters():
            parameter.grad = None

    def _check_feature_size(self, config, modality, actual_size):
        expected_size = config[f"{modality}_feature_size"]
        if expected_size is not None and int(expected_size) != actual_size:
            raise ValueError(
                f"{modality}_feature_size={expected_size}, but loaded "
                f"{modality} feature dim is {actual_size}."
            )

    def _load_modal_weight(self, config, dataset, modality):
        field_name = config[f"{modality}_field"]
        if field_name and getattr(dataset, "item_feat", None) is not None:
            weight = self._load_item_side_field(dataset, field_name, modality)
        else:
            path = self._resolve_feature_path(config, modality)
            if not os.path.isfile(path):
                raise ValueError(
                    f"{modality}_feature_path [{path}] does not exist. Set "
                    f"{modality}_field, {modality}_feature_path, or {modality}_suffix."
                )
            source = self._load_feature_source(path)
            weight = self._map_feature_source(source, config, dataset, modality, path)

        weight = weight.float().contiguous()
        if weight.size(0) != self.n_items:
            raise ValueError(
                f"{modality} feature rows should equal n_items={self.n_items}, "
                f"got {weight.size(0)}."
            )
        weight[0].fill_(0.0)
        return weight

    def _load_item_side_field(self, dataset, field_name, modality):
        if field_name not in dataset.item_feat:
            raise ValueError(f"{modality}_field [{field_name}] is not in item_feat.")
        values = dataset.item_feat[field_name]
        if isinstance(values, torch.Tensor):
            weight = values.detach().cpu().float()
        else:
            weight = torch.as_tensor(values, dtype=torch.float32)
        if weight.dim() > 2:
            weight = weight.reshape(weight.size(0), -1, weight.size(-1)).mean(dim=1)
        if weight.dim() != 2:
            raise ValueError(
                f"{modality}_field [{field_name}] should be a 2-D float feature."
            )
        return weight

    def _resolve_feature_path(self, config, modality):
        path = config[f"{modality}_feature_path"]
        if path:
            return path

        suffix = config[f"{modality}_suffix"]
        if suffix:
            return os.path.join(config["data_path"], suffix)

        dataset_name = str(config["dataset"]).split("/")[-1]
        aliases = (
            [f"{dataset_name}.img.npz", "image.npy", "image.npz", "image.pt"]
            if modality == "image"
            else [f"{dataset_name}.txt.npz", "text.npy", "text.npz", "text.pt"]
        )
        for alias in aliases:
            candidate = os.path.join(config["data_path"], alias)
            if os.path.isfile(candidate):
                return candidate
        return os.path.join(config["data_path"], aliases[0])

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
        if feature.size(0) == self.n_items:
            return feature

        feature_id_map = self._load_feature_id_map(config, modality)
        index_to_raw = self._load_index_to_raw_id(config)
        offset = config[f"{modality}_feature_index_offset"]
        if offset is None:
            offset = config["feature_index_offset"] or 0
        offset = int(offset)

        mapped_weight = torch.zeros(self.n_items, feature.size(1), dtype=torch.float32)
        missing = 0
        for internal_id, token in enumerate(dataset.field2id_token[self.ITEM_ID]):
            token = self._normalize_token(token)
            if token == "[PAD]":
                continue
            source_id = self._source_index(
                token, internal_id, offset, feature_id_map, index_to_raw
            )
            if source_id is not None and 0 <= source_id < feature.size(0):
                mapped_weight[internal_id] = feature[source_id]
            else:
                missing += 1

        self._log_missing_features(missing, modality, path)
        return mapped_weight

    def _pool_feature_tensor(self, feature, config, modality, path):
        feature = torch.as_tensor(feature, dtype=torch.float32)
        if feature.dim() > 2:
            pooling = config[f"{modality}_feature_pooling"] or config["feature_pooling"]
            pooling = pooling or "mean"
            feature = feature.reshape(feature.size(0), -1, feature.size(-1))
            if pooling in {"first", "cls"}:
                feature = feature[:, 0, :]
            elif pooling == "mean":
                feature = feature.mean(dim=1)
            else:
                raise ValueError(
                    f"Unsupported {modality}_feature_pooling [{pooling}] for [{path}]."
                )
        if feature.dim() != 2:
            raise ValueError(
                f"{modality} feature file [{path}] should be 2-D or higher, "
                f"got {feature.shape}."
            )
        return feature

    def _map_feature_dict(self, source, config, dataset, modality, path):
        if not source:
            raise ValueError(f"{modality} feature dict [{path}] is empty.")
        sample = self._pool_dict_value(next(iter(source.values())), config, modality)
        feature_size = sample.numel()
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

    def _pool_dict_value(self, value, config, modality):
        value = torch.as_tensor(value, dtype=torch.float32)
        if value.dim() > 1:
            pooling = config[f"{modality}_feature_pooling"] or config["feature_pooling"]
            pooling = pooling or "mean"
            value = value.reshape(-1, value.size(-1))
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
                if len(parts) >= 2:
                    index_to_raw[parts[1]] = parts[0]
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
                "Check feature id mapping paths and feature_index_offset."
            )

    def _build_item_transition_graph(self, dataset):
        rows, cols, values = [], [], []
        edge_counter = defaultdict(int)
        inter_feat = dataset.inter_feat
        users = inter_feat[self.USER_ID].cpu().numpy()
        item_seq = inter_feat[self.ITEM_SEQ].cpu().numpy()
        item_seq_len = inter_feat[self.ITEM_SEQ_LEN].cpu().numpy()
        target_items = inter_feat[self.ITEM_ID].cpu().numpy()

        user_histories = {}
        for user, seq, seq_len, target in zip(
            users, item_seq, item_seq_len, target_items
        ):
            seq_len = int(seq_len)
            if user not in user_histories or seq_len >= user_histories[user][1]:
                user_histories[user] = (seq, seq_len, target)

        for seq, seq_len, target in user_histories.values():
            history = [int(item) for item in seq[:seq_len] if int(item) > 0]
            if self.graph_source in {"train", "train_with_target"} and int(target) > 0:
                history.append(int(target))
            for head_item, tail_item in zip(history[:-1], history[1:]):
                edge_counter[(tail_item, head_item)] += 1

        for (tail_item, head_item), weight in edge_counter.items():
            rows.append(tail_item)
            cols.append(head_item)
            values.append(weight)

        if not values:
            rows = cols = list(range(self.n_items))
            values = [1.0] * self.n_items

        adj = sp.csr_matrix(
            (np.asarray(values, dtype=np.float32), (rows, cols)),
            shape=(self.n_items, self.n_items),
            dtype=np.float32,
        )
        adj = self._normalize_adj(adj, self.norm_type)
        coo = adj.tocoo()
        indices = torch.LongTensor(np.vstack([coo.row, coo.col]))
        data = torch.FloatTensor(coo.data)
        return torch.sparse_coo_tensor(indices, data, coo.shape).coalesce()

    def _normalize_adj(self, adj, norm_type):
        adj = adj.tocsr()
        if norm_type in {"sym", "symmetric"}:
            rowsum = np.asarray(adj.sum(axis=1)).flatten()
            d_inv_sqrt = np.power(rowsum, -0.5, where=rowsum > 0)
            d_inv_sqrt[rowsum == 0] = 0.0
            d_mat = sp.diags(d_inv_sqrt)
            return d_mat.dot(adj).dot(d_mat).tocsr()

        rowsum = np.asarray(adj.sum(axis=1)).flatten()
        d_inv = np.power(rowsum, -1.0, where=rowsum > 0)
        d_inv[rowsum == 0] = 0.0
        return sp.diags(d_inv).dot(adj).tocsr()

    def item_gcn_forward(self):
        image_embeds = self.image_linear(self.image_embedding.weight)
        text_embeds = self.text_linear(self.text_embedding.weight)
        image_embeds, all_image_embeds = self.image_gnn(image_embeds)
        text_embeds, all_text_embeds = self.text_gnn(text_embeds)
        image_embeds = image_embeds.clone()
        text_embeds = text_embeds.clone()
        image_embeds[0].fill_(0.0)
        text_embeds[0].fill_(0.0)
        return image_embeds, text_embeds, all_image_embeds, all_text_embeds

    def _head_embedding(self, item_embeddings, item_seq, item_seq_len):
        safe_len = torch.clamp(item_seq_len, min=1)
        last_index = (safe_len - 1).view(-1, 1)
        last_items = item_seq.gather(1, last_index).squeeze(1)
        last_embeds = F.embedding(last_items, item_embeddings)

        if not self.long_term:
            return last_embeds

        seq_embeds = F.embedding(item_seq, item_embeddings)
        mask = item_seq.ne(0).float().unsqueeze(-1)
        history_embeds = (seq_embeds * mask).sum(dim=1)
        history_embeds = history_embeds / mask.sum(dim=1).clamp_min(1.0)
        return last_embeds + history_embeds

    def _score_items(
        self,
        users,
        item_seq,
        item_seq_len,
        tail_items,
        image_embeds,
        text_embeds,
        return_reg_params=False,
    ):
        user_embeds = self.user_embedding(users)
        image_head_embeds = self._head_embedding(image_embeds, item_seq, item_seq_len)
        text_head_embeds = self._head_embedding(text_embeds, item_seq, item_seq_len)
        image_tail_embeds = F.embedding(tail_items, image_embeds)
        text_tail_embeds = F.embedding(tail_items, text_embeds)
        image_scores = self.trans(user_embeds, image_head_embeds, image_tail_embeds)
        text_scores = self.trans(user_embeds, text_head_embeds, text_tail_embeds)
        item_bias = self.item_bias(tail_items).squeeze(-1)
        scores = image_scores + text_scores + item_bias
        if return_reg_params:
            return scores, [
                user_embeds,
                image_head_embeds,
                image_tail_embeds,
                text_head_embeds,
                text_tail_embeds,
                item_bias,
            ]
        return scores

    def _negative_l2_scores(self, query_embeds, item_embeds):
        query_norm = query_embeds.pow(2).sum(dim=-1, keepdim=True)
        item_norm = item_embeds.pow(2).sum(dim=-1).unsqueeze(0)
        distance = query_norm + item_norm - 2.0 * torch.matmul(
            query_embeds, item_embeds.transpose(0, 1)
        )
        return -torch.sqrt(distance.clamp_min(1e-12))

    def _full_sort_scores(self, users, item_seq, item_seq_len, image_embeds, text_embeds):
        user_embeds = self.user_embedding(users)
        image_query = user_embeds + self._head_embedding(
            image_embeds, item_seq, item_seq_len
        )
        text_query = user_embeds + self._head_embedding(
            text_embeds, item_seq, item_seq_len
        )

        chunk_size = self.all_item_chunk_size
        if chunk_size <= 0:
            scores = self._negative_l2_scores(image_query, image_embeds)
            scores = scores + self._negative_l2_scores(text_query, text_embeds)
            return scores + self.item_bias.weight.squeeze(-1).unsqueeze(0)

        score_chunks = []
        item_bias = self.item_bias.weight.squeeze(-1)
        for start in range(0, self.n_items, chunk_size):
            end = min(start + chunk_size, self.n_items)
            score = self._negative_l2_scores(image_query, image_embeds[start:end])
            score = score + self._negative_l2_scores(text_query, text_embeds[start:end])
            score = score + item_bias[start:end].unsqueeze(0)
            score_chunks.append(score)
        return torch.cat(score_chunks, dim=1)

    def forward(self, users, item_seq, item_seq_len, tail_items):
        image_embeds, text_embeds, all_image_embeds, all_text_embeds = (
            self.item_gcn_forward()
        )
        scores = self._score_items(
            users, item_seq, item_seq_len, tail_items, image_embeds, text_embeds
        )
        return scores, all_image_embeds, all_text_embeds

    def calculate_mi(self, image_embeds, text_embeds):
        max_loss = image_embeds[0].new_zeros(())
        if self.mi_max > 0:
            for image_embed, text_embed in zip(image_embeds, text_embeds):
                max_loss = max_loss + self.mine_max(image_embed, text_embed)

        min_loss = image_embeds[0].new_zeros(())
        if self.mi_min > 0:
            min_loss = min_loss + self.mine_image_min(image_embeds[0], image_embeds[-1])
            min_loss = min_loss + self.mine_text_min(text_embeds[0], text_embeds[-1])
        return max_loss, min_loss

    def _update_mine_estimators(self, image_embeds, text_embeds):
        if not self.training or not self.update_mine:
            return
        if self.mi_max <= 0 and self.mi_min <= 0:
            return

        detached_image_embeds = [embed.detach() for embed in image_embeds]
        detached_text_embeds = [embed.detach() for embed in text_embeds]
        self._set_mine_requires_grad(True)
        max_loss, min_loss = self.calculate_mi(
            detached_image_embeds, detached_text_embeds
        )
        mine_loss = -(max_loss + min_loss)
        self.mine_optimizer.zero_grad()
        mine_loss.backward()
        self.mine_optimizer.step()
        self._clear_mine_grad()
        self._set_mine_requires_grad(False)

    def _bpr_loss(self, pos_score, neg_score):
        loss = -F.logsigmoid(pos_score - neg_score)
        if self.bpr_loss_reduction == "mean":
            return loss.mean()
        return loss.sum()

    def _regularization_loss(self, tensors):
        return 0.5 * sum(torch.sum(tensor.pow(2)) for tensor in tensors)

    def calculate_loss(self, interaction):
        users = interaction[self.USER_ID]
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        pos_items = interaction[self.POS_ITEM_ID]

        if self.loss_type == "BPR":
            neg_items = interaction[self.NEG_ITEM_ID]
            tail_items = torch.stack([pos_items, neg_items], dim=1)
            image_embeds, text_embeds, all_image_embeds, all_text_embeds = (
                self.item_gcn_forward()
            )
            scores, reg_params = self._score_items(
                users,
                item_seq,
                item_seq_len,
                tail_items,
                image_embeds,
                text_embeds,
                return_reg_params=True,
            )
            pos_score, neg_score = scores[:, 0], scores[:, 1]
            rec_loss = self._bpr_loss(pos_score, neg_score)
            reg_loss = self._regularization_loss(reg_params)
        else:
            image_embeds, text_embeds, all_image_embeds, all_text_embeds = (
                self.item_gcn_forward()
            )
            scores = self._full_sort_scores(
                users, item_seq, item_seq_len, image_embeds, text_embeds
            )
            rec_loss = self.loss_fct(scores, pos_items)
            _, reg_params = self._score_items(
                users,
                item_seq,
                item_seq_len,
                pos_items.view(-1, 1),
                image_embeds,
                text_embeds,
                return_reg_params=True,
            )
            reg_loss = self._regularization_loss(reg_params)

        self._update_mine_estimators(all_image_embeds, all_text_embeds)
        max_loss, min_loss = self.calculate_mi(all_image_embeds, all_text_embeds)
        mi_loss = -self.mi_max * max_loss + self.mi_min * min_loss
        return rec_loss + self.reg_weight * reg_loss + mi_loss

    def predict(self, interaction):
        users = interaction[self.USER_ID]
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        test_item = interaction[self.ITEM_ID]
        image_embeds, text_embeds, _, _ = self.item_gcn_forward()
        if test_item.dim() == 1:
            test_item = test_item.view(-1, 1)
            return self._score_items(
                users, item_seq, item_seq_len, test_item, image_embeds, text_embeds
            ).squeeze(1)
        return self._score_items(
            users, item_seq, item_seq_len, test_item, image_embeds, text_embeds
        )

    def full_sort_predict(self, interaction):
        users = interaction[self.USER_ID]
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        image_embeds, text_embeds, _, _ = self.item_gcn_forward()
        return self._full_sort_scores(
            users, item_seq, item_seq_len, image_embeds, text_embeds
        )
