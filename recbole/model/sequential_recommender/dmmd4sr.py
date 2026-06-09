# -*- coding: utf-8 -*-

import json
import math
import os
import pickle

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.layers import TransformerEncoder
from recbole.model.loss import BPRLoss


class DMMD4SR(SequentialRecommender):
    r"""RecBole-compatible DMMD4SR.

    This adapter keeps RecBole's standard sequential data pipeline and ports the
    original DMMD4SR denoising blocks:

    * domain-shift diffusion for text/image features;
    * ID-conditioned diffusion guided by clustered history intent;
    * uncertainty-aware modality fusion and final sequence denoising.

    Item text/image features are loaded once at initialization and remapped to
    RecBole internal item ids.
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

        self.use_mm = _as_bool(config["is_use_mm"], True)
        self.n_clusters = int(config["n_clusters"] or 32)
        self.lambda_history = float(config["lambda_history"] or 0.6)
        self.lambda_intent = float(config["lambda_intent"] or 0.4)
        self.intent_temperature = float(config["intent_temperature"] or 0.1)

        self.num_experts = int(config["num_experts"] or 4)
        self.expert_topk = int(config["expert_topk"] or 2)
        self.time_emb_dim = int(config["time_emb_dim"] or 16)
        self.diffusion_steps = int(config["diffusion_steps"] or 32)
        self.diffusion_sample_steps = int(config["diffusion_sample_steps"] or 5)
        self.denoise_weight = float(config["denoise_weight"] or 0.08)
        self.use_denoised_train_sequence = _as_bool(
            config["use_denoised_train_sequence"], False
        )

        self.rec_loss_weight = float(config["rec_loss_weight"] or 1.0)
        self.domain_loss_weight = float(config["domain_loss_weight"] or 0.001)
        self.diff_loss_weight = float(config["diff_loss_weight"] or 0.01)
        self.condition_loss_weight = float(config["condition_loss_weight"] or 0.5)
        self.final_loss_weight = float(config["final_loss_weight"] or 0.5)
        self.kl_loss_weight = float(config["kl_loss_weight"] or 2.0)
        self.score_temperature = float(config["score_temperature"] or 1.0)

        image_weight = None
        text_weight = None
        if self.use_mm:
            image_weight = self._load_modal_weight(config, dataset, "image")
            text_weight = self._load_modal_weight(config, dataset, "text")
            self.image_feature_size = image_weight.size(1)
            self.text_feature_size = text_weight.size(1)
            self._check_feature_size(config, "image", self.image_feature_size)
            self._check_feature_size(config, "text", self.text_feature_size)
        else:
            self.image_feature_size = self.hidden_size
            self.text_feature_size = self.hidden_size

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
        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.dropout = nn.Dropout(self.hidden_dropout_prob)

        if self.use_mm:
            self.image_embedding = nn.Embedding.from_pretrained(
                image_weight,
                freeze=not self._feature_trainable(config, "image"),
                padding_idx=0,
            )
            self.text_embedding = nn.Embedding.from_pretrained(
                text_weight,
                freeze=not self._feature_trainable(config, "text"),
                padding_idx=0,
            )
            self.fc_img = nn.Linear(self.image_feature_size, self.hidden_size)
            self.fc_text = nn.Linear(self.text_feature_size, self.hidden_size)

            in_dims = [self.hidden_size, self.hidden_size]
            out_dims = [self.hidden_size, self.hidden_size]
            self.sdnet_td = SDNet(in_dims, out_dims, self.time_emb_dim)
            self.sdnet_vd = SDNet(in_dims, out_dims, self.time_emb_dim)
            self.sdnet_tc = SDNet(in_dims, out_dims, self.time_emb_dim)
            self.sdnet_vc = SDNet(in_dims, out_dims, self.time_emb_dim)
            self.sdnet_f = SDNet(in_dims, out_dims, self.time_emb_dim)

            self.mu_text = nn.Linear(self.hidden_size, self.hidden_size)
            self.sigma_text = nn.Linear(self.hidden_size, self.hidden_size)
            self.mu_img = nn.Linear(self.hidden_size, self.hidden_size)
            self.sigma_img = nn.Linear(self.hidden_size, self.hidden_size)
            self.text_experts = nn.ModuleList(
                [
                    nn.Linear(self.hidden_size, self.hidden_size)
                    for _ in range(self.num_experts)
                ]
            )
            self.img_experts = nn.ModuleList(
                [
                    nn.Linear(self.hidden_size, self.hidden_size)
                    for _ in range(self.num_experts)
                ]
            )
            self.fusion_layer = nn.Sequential(
                nn.Linear(self.hidden_size * 2, self.hidden_size),
                nn.LayerNorm(self.hidden_size),
                nn.ReLU(),
            )
            self.gate = nn.Linear(self.hidden_size, self.num_experts)
            self.intent_mlp = nn.Linear(
                self.hidden_size * self.max_seq_length, self.n_clusters
            )
            self.condition_fusion = nn.Sequential(
                nn.Linear(self.hidden_size * 2, self.hidden_size),
                nn.LayerNorm(self.hidden_size),
                nn.ReLU(),
                nn.Linear(self.hidden_size, self.hidden_size),
            )
            self.condition_gate = nn.Sequential(
                nn.Linear(self.hidden_size * 2, self.hidden_size),
                nn.Sigmoid(),
            )
            self.diffusion_process = DiffusionProcess(
                noise_schedule=config["diffusion_noise_schedule"] or "linear",
                noise_scale=_parse_float_list(config["diffusion_noise_scale"], [1, 0.1]),
                noise_min=float(config["diffusion_noise_min"] or 0.0001),
                noise_max=float(config["diffusion_noise_max"] or 0.02),
                steps=self.diffusion_steps,
            )

        if self.loss_type == "BPR":
            self.loss_fct = BPRLoss()
        elif self.loss_type == "CE":
            self.loss_fct = nn.CrossEntropyLoss()
        else:
            raise NotImplementedError("Make sure 'loss_type' in ['BPR', 'CE']!")

        self.apply(self._init_weights)
        if self.use_mm:
            with torch.no_grad():
                self.image_embedding.weight.copy_(image_weight)
                self.text_embedding.weight.copy_(text_weight)
                self.image_embedding.weight[0].fill_(0.0)
                self.text_embedding.weight[0].fill_(0.0)
        with torch.no_grad():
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
        return _as_bool(
            _config_alias(config, self._modality_aliases(modality, "feature_trainable")),
            _as_bool(config["modal_feature_trainable"], False),
        )

    def _check_feature_size(self, config, modality, actual_size):
        expected_size = _config_alias(
            config, self._modality_aliases(modality, "feature_size")
        )
        if expected_size is not None and int(expected_size) != actual_size:
            raise ValueError(
                f"{modality}_feature_size={expected_size}, but loaded "
                f"{modality} feature dim is {actual_size}."
            )

    def _modality_aliases(self, modality, suffix):
        if modality == "image":
            return [
                f"image_{suffix}",
                f"img_{suffix}",
                f"vision_{suffix}",
            ]
        return [f"{modality}_{suffix}"]

    def _resolve_feature_path(self, config, modality):
        path = _config_alias(config, self._modality_aliases(modality, "feature_path"))
        if path:
            return path

        suffix = _config_alias(config, self._modality_aliases(modality, "suffix"))
        if suffix:
            return os.path.join(config["data_path"], suffix)

        default_names = (
            ["img_feat.pt", "image_emb_15.pkl"]
            if modality == "image"
            else ["text_feat.pt", "desc_emb.pkl"]
        )
        for name in default_names:
            candidate = os.path.join(config["data_path"], name)
            if os.path.isfile(candidate):
                return candidate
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

    def _sequence_embedding(self, item_seq):
        position_ids = torch.arange(
            item_seq.size(1), dtype=torch.long, device=item_seq.device
        )
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)
        item_emb = self.item_embedding(item_seq)
        position_emb = self.position_embedding(position_ids)
        sequence_emb = self.LayerNorm(item_emb + position_emb)
        sequence_emb = self.dropout(sequence_emb)
        return sequence_emb, item_emb

    def _modal_embeddings(self, item_seq):
        text_emb = self.text_embedding(item_seq)
        text_emb = F.normalize(self.fc_text(text_emb), p=2, dim=-1)
        image_emb = self.image_embedding(item_seq)
        image_emb = F.normalize(self.fc_img(image_emb), p=2, dim=-1)
        return text_emb, image_emb

    def _topk_routing(self, gate_input):
        gate_logits = self.gate(gate_input)
        routing_weights = F.softmax(gate_logits, dim=-1)
        k = max(1, min(self.expert_topk, self.num_experts))
        top_k_weights, indices = torch.topk(routing_weights, k=k, dim=-1)
        routed = torch.zeros_like(routing_weights)
        routed.scatter_(-1, indices, top_k_weights)
        return routed / routed.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    def _expert_mix(self, hidden, experts):
        gate = self._topk_routing(hidden).unsqueeze(-1)
        expert_outputs = torch.stack([expert(hidden) for expert in experts], dim=-2)
        return torch.sum(expert_outputs * gate, dim=-2)

    def multimodal_fusion(self, text_emb, image_emb, sequence_emb):
        t_mu = self.mu_text(text_emb)
        t_sigma = torch.exp(torch.clamp(self.sigma_text(text_emb), -10.0, 10.0))
        i_mu = self.mu_img(image_emb)
        i_sigma = torch.exp(torch.clamp(self.sigma_img(image_emb), -10.0, 10.0))

        t_z = t_mu + t_sigma * torch.randn_like(t_mu)
        i_z = i_mu + i_sigma * torch.randn_like(i_mu)
        t_out = self._expert_mix(t_z, self.text_experts)
        i_out = self._expert_mix(i_z, self.img_experts)
        fusion = sequence_emb + self.fusion_layer(torch.cat([t_out, i_out], dim=-1))
        return fusion, t_mu, t_sigma, i_mu, i_sigma

    def compute_kl_loss(self, mu, sigma):
        epsilon = 1e-8
        loss = -0.5 * torch.sum(
            1 + torch.log(sigma.pow(2) + epsilon) - mu.pow(2) - sigma.pow(2),
            dim=-1,
        )
        return loss.mean()

    def intent_cluster(self, item_id_emb):
        batch_size, seq_len, hidden_size = item_id_emb.shape
        flat = item_id_emb.reshape(batch_size, -1)
        logits = self.intent_mlp(flat)
        if self.training:
            assignments = F.gumbel_softmax(
                logits, tau=self.intent_temperature, hard=True, dim=-1
            )
            labels = assignments.argmax(dim=-1)
        else:
            labels = logits.argmax(dim=-1)
            assignments = F.one_hot(labels, num_classes=self.n_clusters).float()

        centers = flat.new_zeros(self.n_clusters, flat.size(1))
        for cluster_id in range(self.n_clusters):
            mask = assignments[:, cluster_id].bool()
            if mask.any():
                centers[cluster_id] = flat[mask].mean(dim=0)
            else:
                random_index = torch.randint(batch_size, (1,), device=flat.device)
                centers[cluster_id] = flat[random_index].squeeze(0)
        centers = centers.view(self.n_clusters, seq_len, hidden_size)
        return centers, labels

    def _id_condition(self, item_id_emb):
        centroids, labels = self.intent_cluster(item_id_emb)
        return item_id_emb * self.lambda_history + centroids[labels] * self.lambda_intent

    def _condition_denoise(self, modal_emb, id_condition, model):
        concat_features = torch.cat([modal_emb, id_condition], dim=-1)
        gate = self.condition_gate(concat_features)
        fusion_features = self.condition_fusion(concat_features)
        conditioned = modal_emb * (1.0 - gate) + fusion_features * gate
        denoised = self.diffusion_process.p_sample(
            model, conditioned, steps=self.diffusion_sample_steps, sampling_noise=False
        )
        return conditioned, denoised

    def _denoise_sequence(self, sequence_emb, text_emb, image_emb, item_id_emb):
        zero = sequence_emb.new_tensor(0.0)
        domain_loss = zero
        diff_loss = zero

        if self.training:
            text_terms = self.diffusion_process.calculate_losses(self.sdnet_td, text_emb)
            image_terms = self.diffusion_process.calculate_losses(self.sdnet_vd, image_emb)
            domain_loss = text_terms["loss"].mean() + image_terms["loss"].mean()

        text_domain = self.diffusion_process.p_sample(
            self.sdnet_td, text_emb, steps=self.diffusion_sample_steps, sampling_noise=False
        )
        image_domain = self.diffusion_process.p_sample(
            self.sdnet_vd, image_emb, steps=self.diffusion_sample_steps, sampling_noise=False
        )

        id_condition = self._id_condition(item_id_emb)
        text_conditioned, text_denoised = self._condition_denoise(
            text_domain, id_condition, self.sdnet_tc
        )
        image_conditioned, image_denoised = self._condition_denoise(
            image_domain, id_condition, self.sdnet_vc
        )

        enhanced_seq, t_mu, t_sigma, i_mu, i_sigma = self.multimodal_fusion(
            text_denoised, image_denoised, sequence_emb
        )
        final_seq = None
        if (not self.training) or self.use_denoised_train_sequence:
            final_seq = self.diffusion_process.p_sample(
                self.sdnet_f,
                enhanced_seq,
                steps=self.diffusion_sample_steps,
                sampling_noise=False,
            )

        if self.training:
            text_condition_loss = self.diffusion_process.calculate_losses(
                self.sdnet_tc, text_conditioned
            )["loss"].mean()
            image_condition_loss = self.diffusion_process.calculate_losses(
                self.sdnet_vc, image_conditioned
            )["loss"].mean()
            final_diff_loss = self.diffusion_process.calculate_losses(
                self.sdnet_f, enhanced_seq
            )["loss"].mean()
            kl_loss = self.compute_kl_loss(t_mu, t_sigma) + self.compute_kl_loss(
                i_mu, i_sigma
            )
            diff_loss = (
                self.condition_loss_weight
                * (text_condition_loss + image_condition_loss)
                + self.final_loss_weight * final_diff_loss
                + self.kl_loss_weight * kl_loss
            )

        if final_seq is None:
            sequence_denoised = sequence_emb
        else:
            sequence_denoised = (1.0 - self.denoise_weight) * sequence_emb
            sequence_denoised = sequence_denoised + self.denoise_weight * final_seq
        aux_loss = self.domain_loss_weight * domain_loss + self.diff_loss_weight * diff_loss
        return sequence_denoised, aux_loss

    def forward(self, item_seq, item_seq_len, return_aux_loss=False):
        sequence_emb, item_id_emb = self._sequence_embedding(item_seq)
        aux_loss = sequence_emb.new_tensor(0.0)

        if self.use_mm:
            text_emb, image_emb = self._modal_embeddings(item_seq)
            sequence_denoised, aux_loss = self._denoise_sequence(
                sequence_emb, text_emb, image_emb, item_id_emb
            )
            if (not self.training) or self.use_denoised_train_sequence:
                sequence_emb = sequence_denoised

        extended_attention_mask = self.get_attention_mask(item_seq)
        trm_output = self.trm_encoder(
            sequence_emb, extended_attention_mask, output_all_encoded_layers=True
        )
        output = trm_output[-1]
        seq_output = self.gather_indexes(output, item_seq_len - 1)
        if return_aux_loss:
            return seq_output, aux_loss
        return seq_output

    def _logits(self, seq_output):
        logits = torch.matmul(seq_output, self.item_embedding.weight.transpose(0, 1))
        return logits / self.score_temperature

    def calculate_loss(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        pos_items = interaction[self.POS_ITEM_ID]
        seq_output, aux_loss = self.forward(
            item_seq, item_seq_len, return_aux_loss=True
        )

        if self.loss_type == "BPR":
            neg_items = interaction[self.NEG_ITEM_ID]
            pos_items_emb = self.item_embedding(pos_items)
            neg_items_emb = self.item_embedding(neg_items)
            pos_score = torch.sum(seq_output * pos_items_emb, dim=-1)
            neg_score = torch.sum(seq_output * neg_items_emb, dim=-1)
            rec_loss = self.loss_fct(pos_score, neg_score)
        else:
            rec_loss = self.loss_fct(self._logits(seq_output), pos_items)
        return self.rec_loss_weight * rec_loss + aux_loss

    def predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        test_item = interaction[self.ITEM_ID]
        seq_output = self.forward(item_seq, item_seq_len)
        test_item_emb = self.item_embedding(test_item)
        return torch.mul(seq_output, test_item_emb).sum(dim=1) / self.score_temperature

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        return self._logits(seq_output)


class SDNet(nn.Module):
    """Reverse diffusion network used by DMMD4SR."""

    def __init__(self, in_dims, out_dims, emb_size, time_type="cat", norm=False, dropout=0.5):
        super().__init__()
        if out_dims[0] != in_dims[0]:
            raise ValueError("First in_dim must equal first out_dim.")
        if time_type != "cat":
            raise ValueError(f"Unimplemented timestep embedding type {time_type}.")
        self.in_dims = in_dims
        self.out_dims = out_dims
        self.time_emb_dim = emb_size
        self.norm = norm

        in_dims_temp = [self.in_dims[0] + self.time_emb_dim] + self.in_dims[1:]
        self.in_layers = nn.ModuleList(
            [nn.Linear(d_in, d_out) for d_in, d_out in zip(in_dims_temp[:-1], in_dims_temp[1:])]
        )
        self.out_layers = nn.ModuleList(
            [nn.Linear(d_in, d_out) for d_in, d_out in zip(out_dims[:-1], out_dims[1:])]
        )
        self.drop = nn.Dropout(dropout)
        self.init_weights()

    def init_weights(self):
        for layer in list(self.in_layers) + list(self.out_layers):
            fan_out, fan_in = layer.weight.size()
            std = np.sqrt(2.0 / (fan_in + fan_out))
            layer.weight.data.normal_(0.0, std)
            layer.bias.data.normal_(0.0, 0.001)

    def forward(self, x, timesteps):
        time_emb = timestep_embedding(timesteps, self.time_emb_dim).to(x.device)
        time_emb = time_emb.unsqueeze(1).expand(-1, x.shape[1], -1)
        if self.norm:
            x = F.normalize(x, dim=-1)
        hidden = torch.cat([self.drop(x), time_emb], dim=-1)
        for layer in self.in_layers:
            hidden = torch.tanh(layer(hidden))
        for i, layer in enumerate(self.out_layers):
            hidden = layer(hidden)
            if i != len(self.out_layers) - 1:
                hidden = torch.tanh(hidden)
        return hidden


class DiffusionProcess(nn.Module):
    def __init__(self, noise_schedule, noise_scale, noise_min, noise_max, steps):
        super().__init__()
        self.noise_schedule = noise_schedule
        self.noise_scale = noise_scale
        self.noise_min = noise_min
        self.noise_max = noise_max
        self.steps = steps

        beta_nums = torch.tensor(self.betas_num(), dtype=torch.float64)
        if beta_nums.dim() != 1 or len(beta_nums) != self.steps:
            raise ValueError("betas must be a 1-D tensor with length diffusion_steps.")
        if not ((beta_nums > 0).all() and (beta_nums <= 1).all()):
            raise ValueError("betas out of range.")
        self.register_buffer("beta_nums", beta_nums)
        self.diffusion_setting()

    def betas_num(self):
        start = self.noise_scale[0] * self.noise_min
        end = self.noise_scale[1] * self.noise_max
        if self.noise_schedule == "linear":
            return np.linspace(start, end, self.steps, dtype=np.float64)
        return betas_from_linear_variance(
            self.steps, np.linspace(start, end, self.steps, dtype=np.float64)
        )

    def diffusion_setting(self):
        alphas = 1.0 - self.beta_nums
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1, dtype=torch.float64), alphas_cumprod[:-1]]
        )
        alphas_cumprod_next = torch.cat(
            [alphas_cumprod[1:], torch.zeros(1, dtype=torch.float64)]
        )

        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("alphas_cumprod_next", alphas_cumprod_next)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod)
        )
        self.register_buffer("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        self.register_buffer(
            "sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1)
        )

        posterior_variance = (
            self.beta_nums * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer(
            "posterior_log_variance_clipped",
            torch.log(torch.cat([posterior_variance[1].unsqueeze(0), posterior_variance[1:]])),
        )
        self.register_buffer(
            "posterior_mean_coef1",
            self.beta_nums * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod),
        )
        self.register_buffer(
            "posterior_mean_coef2",
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod),
        )

    def calculate_losses(self, model, emb_s, reweight=False):
        batch_size = emb_s.size(0)
        timesteps = torch.randint(
            0, self.steps, (batch_size,), device=emb_s.device, dtype=torch.long
        )
        noise = torch.randn_like(emb_s)
        emb_t = self.forward_process(emb_s, timesteps, noise)
        model_output = model(emb_t, timesteps)
        if model_output.shape != emb_s.shape:
            raise ValueError("Diffusion model output shape must match input shape.")

        loss = mean_flat((emb_s - model_output) ** 2)
        if reweight:
            weight = self.SNR(timesteps - 1) - self.SNR(timesteps)
            weight = torch.where(timesteps == 0, torch.ones_like(weight), weight)
        else:
            weight = torch.ones_like(loss)
        return {"loss": weight * loss, "pred_xstart": model_output}

    def p_sample(self, model, emb_s, steps, sampling_noise=False):
        steps = min(int(steps), self.steps)
        if steps <= 0:
            return emb_s

        timesteps = torch.full(
            (emb_s.shape[0],), steps - 1, device=emb_s.device, dtype=torch.long
        )
        emb_t = self.forward_process(emb_s, timesteps, torch.randn_like(emb_s))
        for i in range(steps - 1, -1, -1):
            t = torch.full((emb_t.shape[0],), i, device=emb_t.device, dtype=torch.long)
            out = self.p_mean_variance(model, emb_t, t)
            if sampling_noise:
                noise = torch.randn_like(emb_t)
                nonzero_mask = (t != 0).float().view(-1, *([1] * (emb_t.dim() - 1)))
                variance = torch.exp(0.5 * out["log_variance"]).view(
                    -1, *([1] * (emb_t.dim() - 1))
                )
                emb_t = out["mean"] + nonzero_mask * variance * noise
            else:
                emb_t = out["mean"]
        return emb_t

    def forward_process(self, emb_s, t, noise=None):
        if noise is None:
            noise = torch.randn_like(emb_s)
        if noise.shape != emb_s.shape:
            raise ValueError("Noise shape must match source embedding shape.")
        return (
            self._extract_into_tensor(self.sqrt_alphas_cumprod, t, emb_s.shape) * emb_s
            + self._extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, emb_s.shape)
            * noise
        )

    def q_posterior_mean_variance(self, emb_s, emb_t, t):
        if emb_s.shape != emb_t.shape:
            raise ValueError("Posterior inputs must have the same shape.")
        posterior_mean = (
            self._extract_into_tensor(self.posterior_mean_coef1, t, emb_t.shape) * emb_s
            + self._extract_into_tensor(self.posterior_mean_coef2, t, emb_t.shape) * emb_t
        )
        posterior_variance = self._extract_into_tensor(
            self.posterior_variance, t, emb_t.shape[:1]
        )
        posterior_log_variance = self._extract_into_tensor(
            self.posterior_log_variance_clipped, t, emb_t.shape[:1]
        )
        return posterior_mean, posterior_variance, posterior_log_variance

    def p_mean_variance(self, model, x, t):
        model_output = model(x, t)
        model_mean, _, _ = self.q_posterior_mean_variance(
            emb_s=model_output, emb_t=x, t=t
        )
        model_variance = self._extract_into_tensor(self.posterior_variance, t, x.shape[:1])
        model_log_variance = self._extract_into_tensor(
            self.posterior_log_variance_clipped, t, x.shape[:1]
        )
        return {
            "mean": model_mean,
            "variance": model_variance,
            "log_variance": model_log_variance,
            "pred_xstart": model_output,
        }

    def SNR(self, t):
        t = t.clamp(min=0)
        return self.alphas_cumprod[t] / (1 - self.alphas_cumprod[t])

    def _extract_into_tensor(self, arr, timesteps, broadcast_shape):
        res = arr.to(timesteps.device)[timesteps].float()
        while len(res.shape) < len(broadcast_shape):
            res = res[..., None]
        return res.expand(broadcast_shape)


def timestep_embedding(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device)
        / half
    )
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


def betas_from_linear_variance(steps, variance, max_beta=0.999):
    alpha_bar = 1 - variance
    betas = [1 - alpha_bar[0]]
    for i in range(1, steps):
        betas.append(min(1 - alpha_bar[i] / alpha_bar[i - 1], max_beta))
    return np.array(betas)


def mean_flat(tensor):
    return tensor.mean(dim=list(range(1, len(tensor.shape))))


def _as_bool(value, default):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _config_alias(config, keys):
    for key in keys:
        value = config[key]
        if value is not None:
            return value
    return None


def _parse_float_list(value, default):
    if value is None:
        value = default
    if isinstance(value, str):
        value = [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, (list, tuple)):
        parsed = [float(v) for v in value]
    else:
        parsed = [float(value)]
    if len(parsed) == 1:
        parsed = [parsed[0], parsed[0]]
    if len(parsed) != 2:
        raise ValueError(f"Expected two diffusion_noise_scale values, got {parsed}.")
    return parsed
