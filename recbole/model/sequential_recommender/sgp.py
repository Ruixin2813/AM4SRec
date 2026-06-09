# -*- coding: utf-8 -*-

import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import MiniBatchKMeans
from torch import nn

from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.loss import BPRLoss


class PointWiseFeedForward(nn.Module):
    def __init__(self, hidden_units, dropout_rate, hidden_act="relu"):
        super().__init__()
        self.conv1 = nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = nn.Dropout(p=dropout_rate)
        self.act = self._get_activation(hidden_act)
        self.conv2 = nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = nn.Dropout(p=dropout_rate)

    def _get_activation(self, hidden_act):
        hidden_act = str(hidden_act).lower()
        if hidden_act == "gelu":
            return nn.GELU()
        if hidden_act == "sigmoid":
            return nn.Sigmoid()
        if hidden_act == "tanh":
            return nn.Tanh()
        if hidden_act == "swish":
            return nn.SiLU()
        if hidden_act == "relu":
            return nn.ReLU()
        raise ValueError(
            f"Unsupported hidden_act [{hidden_act}], "
            "use one of ['gelu', 'sigmoid', 'tanh', 'swish', 'relu']."
        )

    def forward(self, inputs):
        outputs = self.conv1(inputs.transpose(-1, -2))
        outputs = self.dropout1(outputs)
        outputs = self.act(outputs)
        outputs = self.conv2(outputs)
        outputs = self.dropout2(outputs)
        outputs = outputs.transpose(-1, -2)
        return outputs + inputs


class SGP(SequentialRecommender):
    r"""RecBole-compatible SGP4SR.

    Expected modal feature files:
        - ``text_feature_path`` or ``{data_path}/{dataset}.text``
        - ``image_feature_path`` or ``{data_path}/{dataset}.image``

    Feature files may be ``.pt`` files saved by ``torch.save`` or NumPy files
    written by ``np.save``. A 3-D feature tensor is pooled to 2-D with
    ``feature_pooling`` / ``text_feature_pooling`` / ``image_feature_pooling``.
    """

    def __init__(self, config, dataset):
        super().__init__(config, dataset)

        self.hidden_size = config["hidden_size"]
        self.means_k = min(int(config["means_k"]), self.n_items)
        self.knn_k = min(int(config["knn_k"]), self.n_items)
        self.bal = int(config["bal"])
        self.miu_c = float(config["miu_c"])
        self.miu_m = float(config["miu_m"])
        self.mb = float(config["mb"])
        self.initializer_range = float(config["initializer_range"])
        self.loss_type = config["loss_type"]
        self.co_seq_offload = self._co_seq_offload_requested(config["sgp_co_seq_devices"])
        self.co_seq_chunk_size = int(config["sgp_co_seq_chunk_size"] or 4096)
        self.knn_chunk_size = int(config["sgp_knn_chunk_size"] or 1024)
        self.co_seq_devices = (
            self._parse_co_seq_devices(config["sgp_co_seq_devices"])
            if self.co_seq_offload
            else [self._canonical_device(self.device)]
        )
        self.co_seq = None
        self.co_seq_shards = None

        self.item_embedding = nn.Embedding(self.n_items, self.hidden_size, padding_idx=0)
        self.pos_emb = nn.Embedding(self.max_seq_length, self.hidden_size)
        self.emb_dropout = nn.Dropout(p=config["hidden_dropout_prob"])
        self.last_layernorm = nn.LayerNorm(self.hidden_size, eps=1e-8)

        self.attention_layernorms = nn.ModuleList()
        self.attention_layers = nn.ModuleList()
        self.forward_layernorms = nn.ModuleList()
        self.forward_layers = nn.ModuleList()
        for _ in range(config["n_layers"]):
            self.attention_layernorms.append(nn.LayerNorm(self.hidden_size, eps=1e-8))
            self.attention_layers.append(
                nn.MultiheadAttention(
                    self.hidden_size,
                    config["n_heads"],
                    config["hidden_dropout_prob"],
                )
            )
            self.forward_layernorms.append(nn.LayerNorm(self.hidden_size, eps=1e-8))
            self.forward_layers.append(
                PointWiseFeedForward(
                    self.hidden_size,
                    config["hidden_dropout_prob"],
                    config["hidden_act"],
                )
            )

        if self.loss_type == "BPR":
            self.loss_fct = BPRLoss()
        elif self.loss_type == "CE":
            self.loss_fct = nn.CrossEntropyLoss()
        else:
            raise NotImplementedError("Make sure 'loss_type' in ['BPR', 'CE']!")

        self.apply(self._init_weights)

        self.text_embedding = self._load_modal_embedding(config, dataset, "text")
        self.image_embedding = self._load_modal_embedding(config, dataset, "image")
        self.text_embs = self.text_embedding.weight.to(self.device)
        self.img_embs = self.image_embedding.weight.to(self.device)

        if self.co_seq_offload:
            co_seq = self._build_co_sequence(dataset)
            self._normalize_rows_inplace(co_seq, self.co_seq_chunk_size)
            self._init_co_seq_storage(co_seq)
            del co_seq
        else:
            self.co_seq = self._build_co_sequence(dataset).to(self.device)
            self.co_seq = F.normalize(self.co_seq, dim=1)

        _, self.co_vm_adj = self.get_knn_adj_mat(self.img_embs)
        _, self.co_tm_adj = self.get_knn_adj_mat(self.text_embs)
        self.sensev, self.vsample = self.get_center(self.img_embs)
        self.senset, self.tsample = self.get_center(self.text_embs)

    def _canonical_device(self, device):
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            return torch.device("cuda", torch.cuda.current_device())
        return device

    def _co_seq_offload_requested(self, value):
        if value is None:
            return False
        if isinstance(value, str):
            return value.strip().lower() not in {"", "none", "null", "~"}
        if isinstance(value, (list, tuple)):
            return len(value) > 0
        return True

    def _parse_co_seq_devices(self, value):
        main_device = self._canonical_device(self.device)
        if value is None:
            return [main_device]
        if isinstance(value, str):
            value = value.strip()
            if not value or value.lower() in {"none", "null", "~"}:
                return [main_device]
            raw_devices = [part.strip() for part in value.split(",") if part.strip()]
        elif isinstance(value, (list, tuple)):
            raw_devices = value
        else:
            raw_devices = [value]

        devices = []
        for raw_device in raw_devices:
            if isinstance(raw_device, torch.device):
                device = raw_device
            elif isinstance(raw_device, int):
                device = torch.device("cuda", raw_device)
            else:
                raw_device = str(raw_device).strip()
                if raw_device.lower() == "cpu":
                    device = torch.device("cpu")
                elif raw_device.startswith("cuda"):
                    device = torch.device(raw_device)
                else:
                    device = torch.device("cuda", int(raw_device))
            devices.append(self._canonical_device(device))
        return devices or [main_device]

    def _init_co_seq_storage(self, co_seq):
        if len(self.co_seq_devices) == 1 and self.co_seq_devices[0] == self._canonical_device(self.device):
            self.co_seq = co_seq.to(self.device)
            self.co_seq_shards = None
            return

        self.co_seq = None
        self.co_seq_shards = []
        shard_count = len(self.co_seq_devices)
        boundaries = [
            round(co_seq.size(0) * index / shard_count)
            for index in range(shard_count + 1)
        ]
        for index, device in enumerate(self.co_seq_devices):
            start = int(boundaries[index])
            end = int(boundaries[index + 1])
            if start == end:
                continue
            shard = co_seq[start:end].contiguous().to(device)
            self.co_seq_shards.append((start, end, shard))
            self.logger.info(
                f"SGP co_seq rows [{start}, {end}) are stored on {device}."
            )

        if not self.co_seq_shards:
            raise ValueError("sgp_co_seq_devices produced no co_seq shards.")

    def _resolve_feature_path(self, config, modality):
        explicit_path = config[f"{modality}_feature_path"]
        if explicit_path:
            return explicit_path

        suffix = config[f"{modality}_suffix"] or modality
        dataset_name = config["dataset"].split("/")[-1]
        return os.path.join(config["data_path"], f"{dataset_name}.{suffix}")

    def _load_feature_array(self, path, pooling):
        if not os.path.isfile(path):
            raise ValueError(f"Feature file [{path}] does not exist.")

        if path.endswith((".pt", ".pth")):
            feat = torch.load(path, map_location="cpu")
            if isinstance(feat, dict):
                for key in ("feat", "features", "embedding", "embeddings", "weight"):
                    if key in feat:
                        feat = feat[key]
                        break
            feat = torch.as_tensor(feat, dtype=torch.float32)
        else:
            feat = torch.from_numpy(np.load(path, allow_pickle=True)).float()

        if feat.dim() == 3:
            if pooling == "mean":
                feat = feat.mean(dim=1)
            elif pooling in {"first", "cls"}:
                feat = feat[:, 0, :]
            else:
                raise ValueError(
                    f"Unsupported feature pooling [{pooling}], use 'first' or 'mean'."
                )
        if feat.dim() != 2:
            raise ValueError(f"Feature file [{path}] should be 2-D or 3-D, got {feat.shape}.")
        return feat

    def _feature_source_index(self, token, internal_id, offset):
        try:
            return int(token) + offset
        except (TypeError, ValueError):
            # Fallback for non-numeric item tokens when the feature matrix follows
            # RecBole's non-padding item order.
            return internal_id - 1 + offset

    def _load_modal_embedding(self, config, dataset, modality):
        path = self._resolve_feature_path(config, modality)
        pooling = (
            config[f"{modality}_feature_pooling"]
            or config["feature_pooling"]
            or "first"
        )
        feature_index_offset = config[f"{modality}_feature_index_offset"]
        if feature_index_offset is None:
            feature_index_offset = config["feature_index_offset"] or 0
        feature_index_offset = int(feature_index_offset)

        feat = self._load_feature_array(path, pooling)
        expected_size = config[f"{modality}_size"]
        if expected_size is not None and int(expected_size) != feat.size(1):
            raise ValueError(
                f"{modality}_size={expected_size}, but [{path}] has dim {feat.size(1)}."
            )

        mapped_feat = torch.zeros(self.n_items, feat.size(1), dtype=torch.float32)
        missing = 0
        id_tokens = dataset.field2id_token[self.ITEM_ID]
        for internal_id, token in enumerate(id_tokens):
            if token == "[PAD]":
                continue
            source_id = self._feature_source_index(token, internal_id, feature_index_offset)
            if 0 <= source_id < feat.size(0):
                mapped_feat[internal_id] = feat[source_id]
            else:
                missing += 1

        if missing:
            self.logger.warning(
                f"{missing} {modality} feature rows were missing for dataset items. "
                f"Check {modality}_feature_index_offset and item id mapping."
            )

        embedding = nn.Embedding(self.n_items, feat.size(1), padding_idx=0)
        embedding.weight.requires_grad = False
        embedding.weight.data.copy_(mapped_feat)
        return embedding.to(self.device)

    def _build_co_sequence(self, dataset):
        if self.ITEM_SEQ not in dataset.inter_feat or self.ITEM_SEQ_LEN not in dataset.inter_feat:
            raise ValueError(
                f"SGP needs fields [{self.ITEM_SEQ}] and [{self.ITEM_SEQ_LEN}]. "
                "Use a sequential dataset with timestamp-based augmentation or "
                "benchmark files containing item_id_list."
            )

        item_seq = dataset.inter_feat[self.ITEM_SEQ].cpu().long()
        item_seq_len = dataset.inter_feat[self.ITEM_SEQ_LEN].cpu().long()
        co_mat = torch.zeros(self.n_items, self.n_items, dtype=torch.float32)

        for seq, seq_len in zip(item_seq, item_seq_len):
            valid_seq = seq[: int(seq_len)]
            valid_seq = valid_seq[valid_seq > 0]
            seq_len = valid_seq.size(0)
            for i in range(seq_len):
                item_i = valid_seq[i].item()
                for j in range(i + 1, seq_len):
                    item_j = valid_seq[j].item()
                    weight = 1.0 / float(j - i)
                    co_mat[item_i, item_j] += weight
                    co_mat[item_j, item_i] += weight
        return co_mat

    def _normalize_rows_inplace(self, matrix, chunk_size):
        chunk_size = max(1, int(chunk_size))
        with torch.no_grad():
            for start in range(0, matrix.size(0), chunk_size):
                end = min(start + chunk_size, matrix.size(0))
                matrix_chunk = matrix[start:end]
                denom = matrix_chunk.norm(p=2, dim=1, keepdim=True).clamp_min_(1e-12)
                matrix_chunk.div_(denom)
        return matrix

    def _co_seq_rows(self, start, end, device=None):
        target_device = self.device if device is None else device
        if self.co_seq is not None:
            return self.co_seq[start:end].to(target_device)

        chunks = []
        for shard_start, shard_end, shard in self.co_seq_shards:
            overlap_start = max(start, shard_start)
            overlap_end = min(end, shard_end)
            if overlap_start >= overlap_end:
                continue
            local_start = overlap_start - shard_start
            local_end = overlap_end - shard_start
            chunks.append(shard[local_start:local_end].to(target_device))
        if not chunks:
            raise ValueError(f"No co_seq rows found for range [{start}, {end}).")
        if len(chunks) == 1:
            return chunks[0]
        return torch.cat(chunks, dim=0)

    def _co_seq_matmul(self, item_embeddings):
        if self.co_seq is not None:
            return torch.matmul(self.co_seq, item_embeddings)

        outputs = []
        for _, _, shard in self.co_seq_shards:
            shard_item_embeddings = item_embeddings.to(shard.device)
            shard_output = torch.matmul(shard, shard_item_embeddings)
            outputs.append(shard_output.to(self.device))
        return torch.cat(outputs, dim=0)

    def mod(self):
        h = self.item_embedding.weight.to(self.device)
        vcoh = torch.sparse.mm(self.co_vm_adj, h)
        tcoh = torch.sparse.mm(self.co_tm_adj, h)
        return h, vcoh, tcoh

    def forward(self, item_seq, item_seq_len):
        item_seq = item_seq.to(self.device)
        item_seq_len = item_seq_len.to(self.device)
        item_id_emb, hmv_emb, hmt_emb = self.mod()

        hv_after = torch.sparse.mm(self.co_vm_adj.transpose(0, 1), self.sensev.transpose(0, 1))
        ht_after = torch.sparse.mm(self.co_tm_adj.transpose(0, 1), self.senset.transpose(0, 1))
        hv_after = hv_after.transpose(0, 1).matmul(item_id_emb)
        ht_after = ht_after.transpose(0, 1).matmul(item_id_emb)

        seqsv = hmv_emb[item_seq]
        seqst = hmt_emb[item_seq]

        star_index = torch.arange(self.means_k, device=self.device)
        star_index = star_index.unsqueeze(0).expand(item_seq.size(0), -1)
        vsg = hv_after[star_index]
        tsg = ht_after[star_index]

        positions = torch.arange(item_seq.size(1), device=self.device)
        positions = positions.unsqueeze(0).expand_as(item_seq)
        timeline_mask = item_seq.eq(0)

        co_sensei = self._co_seq_matmul(item_id_emb)
        seqsi = co_sensei[item_seq]
        seqsi = seqsi * (self.item_embedding.embedding_dim ** 0.9)
        seqsi = seqsi + self.pos_emb(positions)
        seqsi = self.emb_dropout(seqsi)
        attention_maski = ~torch.tril(
            torch.ones((item_seq.size(1), item_seq.size(1)), dtype=torch.bool, device=self.device)
        )
        seqsi = seqsi * (~timeline_mask).unsqueeze(-1)

        seqsv = seqsv * (self.item_embedding.embedding_dim ** 0.5)
        seqsv = seqsv + self.pos_emb(positions)
        seqsv = self.emb_dropout(seqsv)
        attention_maskv = ~torch.tril(
            torch.ones((item_seq.size(1), item_seq.size(1)), dtype=torch.bool, device=self.device)
        )
        seqsv = seqsv * (~timeline_mask).unsqueeze(-1)

        seqst = seqst * (self.item_embedding.embedding_dim ** 0.5)
        seqst = seqst + self.pos_emb(positions)
        seqst = self.emb_dropout(seqst)
        attention_maskt = ~torch.tril(
            torch.ones((item_seq.size(1), item_seq.size(1)), dtype=torch.bool, device=self.device)
        )
        seqst = seqst * (~timeline_mask).unsqueeze(-1)

        vsg = self.emb_dropout(vsg * (self.item_embedding.embedding_dim ** 0.5))
        tsg = self.emb_dropout(tsg * (self.item_embedding.embedding_dim ** 0.5))
        suov = self.compute_max_similarity_index(seqsv, vsg)
        suot = self.compute_max_similarity_index(seqst, tsg)
        attsg = ~torch.tril(
            torch.ones((vsg.size(1), item_seq.size(1)), dtype=torch.bool, device=self.device)
        )

        for i in range(len(self.attention_layers)):
            vsg = vsg.transpose(0, 1)
            qvsg = self.attention_layernorms[i](vsg)
            seqsv = seqsv.transpose(0, 1)
            qv = self.attention_layernorms[i](seqsv)
            vvv, _ = self.attention_layers[i](qvsg, seqsv, seqsv, attn_mask=attsg)
            mha_outputsv, _ = self.attention_layers[i](
                qv, seqsv, seqsv, attn_mask=attention_maskv
            )
            seqsv = (qv + mha_outputsv).transpose(0, 1)
            seqsv = self.forward_layernorms[i](seqsv)
            seqsv = self.forward_layers[i](seqsv)
            seqsv = seqsv * (~timeline_mask).unsqueeze(-1)
            vsg = (qvsg + vvv).transpose(0, 1)
            vsg = self.forward_layers[i](vsg)

            tsg = tsg.transpose(0, 1)
            qtsg = self.attention_layernorms[i](tsg)
            seqst = seqst.transpose(0, 1)
            qt = self.attention_layernorms[i](seqst)
            ttt, _ = self.attention_layers[i](qtsg, seqst, seqst, attn_mask=attsg)
            mha_outputst, _ = self.attention_layers[i](
                qt, seqst, seqst, attn_mask=attention_maskt
            )
            seqst = (qt + mha_outputst).transpose(0, 1)
            seqst = self.forward_layernorms[i](seqst)
            seqst = self.forward_layers[i](seqst)
            seqst = seqst * (~timeline_mask).unsqueeze(-1)
            tsg = (qtsg + ttt).transpose(0, 1)
            tsg = self.forward_layers[i](tsg)

            seqsi = seqsi.transpose(0, 1)
            qi = self.attention_layernorms[i](seqsi)
            mha_outputsi, _ = self.attention_layers[i](
                qi, seqsi, seqsi, attn_mask=attention_maski
            )
            seqsi = (qi + mha_outputsi).transpose(0, 1)
            seqsi = self.forward_layernorms[i](seqsi)
            seqsi = self.forward_layers[i](seqsi)
            seqsi = seqsi * (~timeline_mask).unsqueeze(-1)

        cenv = torch.matmul(suov, vsg)
        cent = torch.matmul(suot, tsg)
        log_featsv = self.last_layernorm(seqsv + cenv)
        log_featst = self.last_layernorm(seqst + cent)
        outputv = self.gather_indexes(log_featsv, item_seq_len - 1)
        outputt = self.gather_indexes(log_featst, item_seq_len - 1)

        # 0.6
        seqs = (1 - self.mb) * seqst + self.mb * seqsv + 0.6 * seqsi
        log_feats = self.last_layernorm(seqs)
        output = self.gather_indexes(log_feats, item_seq_len - 1)
        return output, outputv, outputt

    def compute_max_similarity_index(self, item_repr, centers):
        similarity = torch.matmul(item_repr, centers.transpose(1, 2))
        result = F.gumbel_softmax(
            similarity.reshape(-1, self.means_k),
            tau=1,
            hard=False,
        )
        return result.view(item_repr.size(0), item_repr.size(1), self.means_k)

    def calculate_loss(self, interaction):
        _, hmv_emb, hmt_emb = self.mod()
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output, outputv, outputt = self.forward(item_seq, item_seq_len)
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
        loss = self.loss_fct(logits, pos_items)
        logits = torch.matmul(outputv, hmv_emb.transpose(0, 1))
        loss = loss + self.mb * self.loss_fct(logits, pos_items)
        logits = torch.matmul(outputt, hmt_emb.transpose(0, 1))
        loss = loss + (1 - self.mb) * self.loss_fct(logits, pos_items)
        return loss

    def predict(self, interaction):
        scores = self.full_sort_predict(interaction)
        test_item = interaction[self.ITEM_ID].to(self.device)
        return scores.gather(1, test_item.view(-1, 1)).squeeze(1)

    def full_sort_predict(self, interaction):
        h, vcoh, tcoh = self.mod()
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output, outputv, outputt = self.forward(item_seq, item_seq_len)
        scores = torch.matmul(seq_output, h.transpose(0, 1))
        scores = scores + self.mb * torch.matmul(outputv, vcoh.transpose(0, 1))
        scores = scores + (1 - self.mb) * torch.matmul(outputt, tcoh.transpose(0, 1))
        return scores

    def extract_common_and_complement(self, row_a, row_b, n):
        result = torch.empty((row_a.size(0), n), dtype=torch.long, device=self.device)
        for i in range(row_a.size(0)):
            a = row_a[i].tolist()
            b = set(row_b[i].tolist())
            common = [x for x in a if x in b]
            remaining = [x for x in a if x not in b]
            merged = (common + remaining)[:n]
            if len(merged) < n:
                merged += a[: n - len(merged)]
            result[i] = torch.tensor(merged[:n], dtype=torch.long, device=self.device)
        return result

    def get_knn_adj_mat(self, mm_embeddings):
        if not self.co_seq_offload:
            context_norm = F.normalize(mm_embeddings, dim=-1)
            sim = torch.matmul(context_norm, context_norm.transpose(1, 0))
            ma_k = min(max(1, int(self.knn_k * self.miu_m)), self.n_items)
            co_k = min(max(1, int(self.knn_k * self.miu_c)), self.n_items)
            _, knn_ind_ma = torch.topk(sim, ma_k, dim=-1)
            _, knn_ind_co = torch.topk(self.co_seq, co_k, dim=-1)
            knn_ind = self.extract_common_and_complement(knn_ind_ma, knn_ind_co, self.knn_k)
            adj_size = sim.size()
            del sim

            row_indices = torch.arange(knn_ind.size(0), device=self.device).unsqueeze(1)
            row_indices = row_indices.expand(-1, self.knn_k)
            indices = torch.stack((row_indices.reshape(-1), knn_ind.reshape(-1)), dim=0)
            return indices, self.compute_normalized_laplacian(indices, adj_size)

        ma_k = min(max(1, int(self.knn_k * self.miu_m)), self.n_items)
        co_k = min(max(1, int(self.knn_k * self.miu_c)), self.n_items)
        adj_size = torch.Size((self.n_items, self.n_items))

        knn_chunks = []
        with torch.no_grad():
            context_norm = F.normalize(mm_embeddings, dim=-1)
            context_norm_t = context_norm.transpose(1, 0)
            chunk_size = max(1, int(self.knn_chunk_size))
            for start in range(0, self.n_items, chunk_size):
                end = min(start + chunk_size, self.n_items)
                sim_chunk = torch.matmul(context_norm[start:end], context_norm_t)
                _, knn_ind_ma = torch.topk(sim_chunk, ma_k, dim=-1)
                co_seq_chunk = self._co_seq_rows(start, end)
                _, knn_ind_co = torch.topk(co_seq_chunk, co_k, dim=-1)
                knn_ind = self.extract_common_and_complement(
                    knn_ind_ma, knn_ind_co, self.knn_k
                )
                knn_chunks.append(knn_ind.cpu())
                del sim_chunk, co_seq_chunk, knn_ind_ma, knn_ind_co, knn_ind
            del context_norm, context_norm_t

        knn_ind = torch.cat(knn_chunks, dim=0).to(self.device)

        row_indices = torch.arange(knn_ind.size(0), device=self.device).unsqueeze(1)
        row_indices = row_indices.expand(-1, self.knn_k)
        indices = torch.stack((row_indices.reshape(-1), knn_ind.reshape(-1)), dim=0)
        return indices, self.compute_normalized_laplacian(indices, adj_size)

    def compute_normalized_laplacian(self, indices, adj_size):
        values = torch.ones(indices.size(1), dtype=torch.float32, device=self.device)
        adj = torch.sparse_coo_tensor(indices, values, adj_size, device=self.device).coalesce()
        row_sum = 1e-7 + torch.sparse.sum(adj, dim=-1).to_dense()
        r_inv_sqrt = torch.pow(row_sum, -0.5)
        values = r_inv_sqrt[indices[0]] * r_inv_sqrt[indices[1]]
        return torch.sparse_coo_tensor(indices, values, adj_size, device=self.device).coalesce()

    def get_center(self, embs):
        means = embs.detach().cpu().numpy()
        kmeans = MiniBatchKMeans(
            n_clusters=self.means_k,
            init_size=max(1024, self.means_k * 3),
            batch_size=1024,
            random_state=100,
        )
        labels = kmeans.fit_predict(means)
        labels = torch.as_tensor(labels, dtype=torch.long, device=self.device)
        sense = F.one_hot(labels, num_classes=self.means_k).float().transpose(0, 1)
        sense = sense / (1e-7 + sense.sum(dim=-1, keepdim=True))
        return sense, labels

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
            if isinstance(module, nn.Embedding) and module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()
