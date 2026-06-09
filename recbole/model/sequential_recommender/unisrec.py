# -*- coding: utf-8 -*-

import os
import pickle

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.layers import TransformerEncoder
from recbole.model.loss import BPRLoss


class PWLayer(nn.Module):
    r"""Single parametric whitening layer used by UniSRec."""

    def __init__(self, input_size, output_size, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.bias = nn.Parameter(torch.zeros(input_size), requires_grad=True)
        self.lin = nn.Linear(input_size, output_size, bias=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)

    def forward(self, x):
        return self.lin(self.dropout(x) - self.bias)


class MoEAdaptorLayer(nn.Module):
    r"""Mixture-of-experts adaptor for PLM item representations."""

    def __init__(self, n_exps, layers, dropout=0.0, noise=True):
        super().__init__()
        self.n_exps = int(n_exps)
        self.noisy_gating = noise

        self.experts = nn.ModuleList(
            [PWLayer(layers[0], layers[1], dropout) for _ in range(self.n_exps)]
        )
        self.w_gate = nn.Parameter(torch.zeros(layers[0], self.n_exps), requires_grad=True)
        self.w_noise = nn.Parameter(torch.zeros(layers[0], self.n_exps), requires_grad=True)

    def noisy_top_k_gating(self, x, train, noise_epsilon=1e-2):
        clean_logits = x @ self.w_gate
        if self.noisy_gating and train:
            raw_noise_stddev = x @ self.w_noise
            noise_stddev = F.softplus(raw_noise_stddev) + noise_epsilon
            clean_logits = clean_logits + torch.randn_like(clean_logits) * noise_stddev
        return F.softmax(clean_logits, dim=-1)

    def forward(self, x):
        gates = self.noisy_top_k_gating(x, self.training)
        expert_outputs = [expert(x).unsqueeze(-2) for expert in self.experts]
        expert_outputs = torch.cat(expert_outputs, dim=-2)
        return (gates.unsqueeze(-1) * expert_outputs).sum(dim=-2)


class UniSRec(SequentialRecommender):
    r"""RecBole-compatible UniSRec.

    The original UniSRec repository loads PLM item features in a custom Dataset
    and injects them into each batch through a custom DataLoader transform. This
    implementation keeps the standard RecBole sequential data pipeline and loads
    PLM features inside the model according to RecBole's item token mapping.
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

        self.train_stage = config["train_stage"] or "transductive_ft"
        self.temperature = float(config["temperature"] or 0.07)
        self.lam = float(config["lambda"] or config["lam"] or 1e-3)
        self.item_drop_ratio = float(config["item_drop_ratio"] or 0.2)
        self.item_drop_coefficient = float(config["item_drop_coefficient"] or 0.9)
        self.plm_freeze = config["plm_freeze"]
        if self.plm_freeze is None:
            self.plm_freeze = True

        if self.train_stage not in {"pretrain", "inductive_ft", "transductive_ft"}:
            raise ValueError(
                "train_stage should be one of "
                "['pretrain', 'inductive_ft', 'transductive_ft']."
            )

        plm_weight = self._load_plm_weight(config, dataset, aug=False)
        self.plm_size = plm_weight.size(1)
        configured_plm_size = config["plm_size"]
        if configured_plm_size is not None and int(configured_plm_size) != self.plm_size:
            raise ValueError(
                f"plm_size={configured_plm_size}, but the loaded PLM feature "
                f"dimension is {self.plm_size}."
            )

        adaptor_layers = config["adaptor_layers"] or config["adapter_layers"]
        if adaptor_layers is None:
            adaptor_layers = [self.plm_size, self.hidden_size]
        adaptor_layers = [int(size) for size in adaptor_layers]
        if len(adaptor_layers) != 2:
            raise ValueError("adaptor_layers should be a two-element list, e.g. [768, 300].")
        if adaptor_layers[0] != self.plm_size:
            raise ValueError(
                f"adaptor_layers[0]={adaptor_layers[0]}, but PLM feature "
                f"dimension is {self.plm_size}."
            )
        if adaptor_layers[-1] != self.hidden_size:
            raise ValueError(
                f"adaptor_layers[-1]={adaptor_layers[-1]} should equal "
                f"hidden_size={self.hidden_size}."
            )

        self.item_embedding = None
        if self.train_stage == "transductive_ft":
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
        self.moe_adaptor = MoEAdaptorLayer(
            config["n_exps"] or 8,
            adaptor_layers,
            config["adaptor_dropout_prob"] or 0.2,
        )

        if self.loss_type == "BPR":
            self.loss_fct = BPRLoss()
        elif self.loss_type == "CE":
            self.loss_fct = nn.CrossEntropyLoss()
        else:
            raise NotImplementedError("Make sure 'loss_type' in ['BPR', 'CE']!")

        self.apply(self._init_weights)

        self.plm_embedding = self._weight2embedding(plm_weight)
        self.plm_embedding_aug = None
        if self.train_stage == "pretrain":
            plm_weight_aug = self._load_plm_weight(config, dataset, aug=True)
            if plm_weight_aug.size(1) != self.plm_size:
                raise ValueError(
                    f"Augmented PLM feature dimension {plm_weight_aug.size(1)} "
                    f"does not match main PLM dimension {self.plm_size}."
                )
            self.plm_embedding_aug = self._weight2embedding(plm_weight_aug)

        self._load_pretrained_parameters(config)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def _weight2embedding(self, weight):
        embedding = nn.Embedding(weight.size(0), weight.size(1), padding_idx=0)
        embedding.weight.requires_grad = not bool(self.plm_freeze)
        embedding.weight.data.copy_(weight)
        return embedding.to(self.device)

    def _load_pretrained_parameters(self, config):
        pre_model_path = config["pre_model_path"]
        if not pre_model_path:
            return

        checkpoint = torch.load(pre_model_path, map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint)
        current_state = self.state_dict()
        filtered_state = {}
        skipped = []
        for key, value in state_dict.items():
            if key.startswith("plm_embedding") or key.startswith("plm_embedding_aug"):
                skipped.append(key)
                continue
            if key in current_state and current_state[key].shape == value.shape:
                filtered_state[key] = value
            else:
                skipped.append(key)

        self.load_state_dict(filtered_state, strict=False)
        self.logger.info(f"Load pretrained UniSRec parameters from {pre_model_path}.")
        if skipped:
            self.logger.info(f"Skipped {len(skipped)} incompatible pretrained parameters.")

        if config["fix_enc"]:
            self.logger.info("Fix UniSRec sequence encoder parameters.")
            for parameter in self.position_embedding.parameters():
                parameter.requires_grad = False
            for parameter in self.trm_encoder.parameters():
                parameter.requires_grad = False

    def _resolve_feature_path(self, config, aug=False):
        if aug:
            explicit_path = config["plm_feature_path_aug"]
            suffix = config["plm_suffix_aug"]
        else:
            explicit_path = config["plm_feature_path"]
            suffix = config["plm_suffix"]

        if explicit_path:
            return explicit_path
        if not suffix:
            if aug:
                return None
            suffix = "feat1CLS"

        dataset_name = str(config["dataset"]).split("/")[-1]
        return os.path.join(config["data_path"], f"{dataset_name}.{suffix}")

    def _resolve_feature_paths(self, config, aug=False):
        path = self._resolve_feature_path(config, aug=aug)
        if path is None or os.path.isfile(path):
            return path

        dataset_name = str(config["dataset"]).split("/")[-1]
        pt_datasets_path = os.path.join(config["data_path"], f"{dataset_name}.pt_datasets")
        if not os.path.isfile(pt_datasets_path):
            return path

        suffix = config["plm_suffix_aug"] if aug else config["plm_suffix"]
        if not suffix:
            return path
        with open(pt_datasets_path, "r", encoding="utf-8") as file:
            dataset_names = [name.strip() for name in file.read().split(",") if name.strip()]
        paths = [os.path.join(config["data_path"], f"{name}.{suffix}") for name in dataset_names]
        if all(os.path.isfile(candidate_path) for candidate_path in paths):
            self.logger.info(f"Load multi-domain PLM features from {pt_datasets_path}.")
            return paths
        return path

    def _load_plm_weight(self, config, dataset, aug=False):
        path = self._resolve_feature_paths(config, aug=aug)
        if path is None:
            path = self._resolve_feature_paths(config, aug=False)
            self.logger.warning("plm_feature_path_aug/plm_suffix_aug is not set; reuse main PLM features.")
        if isinstance(path, (list, tuple)):
            missing_paths = [candidate_path for candidate_path in path if not os.path.isfile(candidate_path)]
            if missing_paths:
                raise ValueError(f"PLM feature files {missing_paths} do not exist.")
            source = [self._load_feature_source(candidate_path, config) for candidate_path in path]
            display_path = ",".join(path)
        elif not os.path.isfile(path):
            raise ValueError(f"PLM feature file [{path}] does not exist.")
        else:
            source = self._load_feature_source(path, config)
            display_path = path

        mapped_weight = self._map_feature_source(source, config, dataset, display_path, aug)
        return mapped_weight.float().contiguous()

    def _load_feature_source(self, path, config):
        lower_path = path.lower()
        if lower_path.endswith((".pt", ".pth")):
            source = torch.load(path, map_location="cpu")
            if isinstance(source, dict):
                for key in ("feat", "features", "embedding", "embeddings", "weight"):
                    if key in source:
                        source = source[key]
                        break
            return self._as_tensor_or_mapping(source, path)

        if lower_path.endswith((".pkl", ".pickle")):
            with open(path, "rb") as file:
                source = pickle.load(file)
            return self._as_tensor_or_mapping(source, path)

        try:
            source = np.load(path, allow_pickle=True)
            if isinstance(source, np.lib.npyio.NpzFile):
                keys = list(source.keys())
                if not keys:
                    raise ValueError(f"NPZ feature file [{path}] is empty.")
                source = source[keys[0]]
            return self._as_tensor_or_mapping(source, path)
        except Exception:
            plm_size = config["plm_size"]
            if plm_size is None:
                raise ValueError(
                    f"Raw binary PLM file [{path}] requires plm_size in config."
                )
            array = np.fromfile(path, dtype=np.float32)
            plm_size = int(plm_size)
            if array.size % plm_size != 0:
                raise ValueError(
                    f"Raw binary PLM file [{path}] contains {array.size} floats, "
                    f"which is not divisible by plm_size={plm_size}."
                )
            return torch.from_numpy(array.reshape(-1, plm_size))

    def _as_tensor_or_mapping(self, source, path):
        if isinstance(source, torch.Tensor):
            return source.detach().cpu().float()
        if isinstance(source, np.ndarray):
            if source.dtype == object and source.shape == ():
                source = source.item()
            else:
                return torch.from_numpy(source).float()
        if isinstance(source, dict):
            matrix_keys = ("feat", "features", "embedding", "embeddings", "weight")
            for key in matrix_keys:
                if key in source and not isinstance(source[key], dict):
                    return self._as_tensor_or_mapping(source[key], path)
            return source
        if isinstance(source, (list, tuple)):
            return torch.as_tensor(source, dtype=torch.float32)
        raise ValueError(f"Unsupported PLM feature object in [{path}]: {type(source)}.")

    def _pool_feature_tensor(self, feature, config, path, aug=False):
        feature = torch.as_tensor(feature, dtype=torch.float32)
        if feature.dim() == 3:
            pooling = (
                config["plm_feature_pooling_aug"]
                if aug and config["plm_feature_pooling_aug"]
                else config["plm_feature_pooling"]
            )
            pooling = pooling or config["feature_pooling"] or "first"
            if pooling in {"first", "cls"}:
                feature = feature[:, 0, :]
            elif pooling == "mean":
                feature = feature.mean(dim=1)
            else:
                raise ValueError(
                    f"Unsupported plm_feature_pooling [{pooling}] for [{path}]. "
                    "Use 'first', 'cls', or 'mean'."
                )
        if feature.dim() != 2:
            raise ValueError(f"PLM feature file [{path}] should be 2-D or 3-D, got {feature.shape}.")
        return feature

    def _map_feature_source(self, source, config, dataset, path, aug=False):
        if isinstance(source, (list, tuple)):
            return self._map_multi_domain_feature_source(source, config, dataset, path, aug)
        if isinstance(source, dict):
            return self._map_feature_dict(source, config, dataset, path)

        feature = self._pool_feature_tensor(source, config, path, aug)
        feature_index_offset = config["plm_feature_index_offset"]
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
            source_id = self._feature_source_index(token, internal_id, feature_index_offset)
            if 0 <= source_id < feature.size(0):
                mapped_weight[internal_id] = feature[source_id]
            else:
                missing += 1

        self._log_missing_features(missing, path)
        return mapped_weight

    def _map_multi_domain_feature_source(self, source, config, dataset, path, aug=False):
        features = [self._pool_feature_tensor(feature, config, path, aug) for feature in source]
        if not features:
            raise ValueError(f"No multi-domain PLM features were loaded from [{path}].")
        feature_size = features[0].size(1)
        for feature in features:
            if feature.size(1) != feature_size:
                raise ValueError(f"All multi-domain PLM features should have the same dim in [{path}].")

        feature_index_offset = config["plm_feature_index_offset"]
        if feature_index_offset is None:
            feature_index_offset = config["feature_index_offset"] or 0
        feature_index_offset = int(feature_index_offset)

        mapped_weight = torch.zeros(self.n_items, feature_size, dtype=torch.float32)
        missing = 0
        id_tokens = dataset.field2id_token[self.ITEM_ID]
        for internal_id, token in enumerate(id_tokens):
            token = self._normalize_token(token)
            if token == "[PAD]":
                continue
            try:
                domain_id, source_id = self._multi_domain_source_index(
                    token, internal_id, feature_index_offset
                )
            except ValueError:
                missing += 1
                continue
            if 0 <= domain_id < len(features) and 0 <= source_id < features[domain_id].size(0):
                mapped_weight[internal_id] = features[domain_id][source_id]
            else:
                missing += 1

        self._log_missing_features(missing, path)
        return mapped_weight

    def _map_feature_dict(self, source, config, dataset, path):
        first_value = next(iter(source.values()))
        first_tensor = torch.as_tensor(first_value, dtype=torch.float32)
        if first_tensor.dim() > 1:
            first_tensor = first_tensor.reshape(-1)
        feature_size = first_tensor.numel()

        mapped_weight = torch.zeros(self.n_items, feature_size, dtype=torch.float32)
        index_to_raw = self._load_index_to_raw_id(config)
        missing = 0
        id_tokens = dataset.field2id_token[self.ITEM_ID]
        for internal_id, token in enumerate(id_tokens):
            token = self._normalize_token(token)
            if token == "[PAD]":
                continue
            value = self._lookup_feature_value(source, token, index_to_raw)
            if value is None:
                missing += 1
                continue
            value = torch.as_tensor(value, dtype=torch.float32).reshape(-1)
            if value.numel() != feature_size:
                raise ValueError(
                    f"Feature dim for item token [{token}] is {value.numel()}, "
                    f"expected {feature_size} from [{path}]."
                )
            mapped_weight[internal_id] = value

        self._log_missing_features(missing, path)
        return mapped_weight

    def _normalize_token(self, token):
        if isinstance(token, bytes):
            return token.decode("utf-8")
        return str(token)

    def _feature_source_index(self, token, internal_id, offset):
        if "-" in token:
            token = token.split("-")[-1]
        try:
            return int(token) + offset
        except (TypeError, ValueError):
            return internal_id - 1 + offset

    def _multi_domain_source_index(self, token, internal_id, offset):
        if "-" in token:
            domain_token, item_token = token.split("-", 1)
            return int(domain_token), int(item_token) + offset
        return 0, self._feature_source_index(token, internal_id, offset)

    def _load_index_to_raw_id(self, config):
        mapping_path = config["item_id_mapping_path"]
        if not mapping_path:
            dataset_name = str(config["dataset"]).split("/")[-1]
            mapping_path = os.path.join(config["data_path"], f"{dataset_name}.item2index")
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

    def _lookup_feature_value(self, source, token, index_to_raw):
        keys = [token]
        if token in index_to_raw:
            keys.append(index_to_raw[token])
        try:
            keys.append(int(token))
        except (TypeError, ValueError):
            pass

        for key in keys:
            if key in source:
                return source[key]
        return None

    def _log_missing_features(self, missing, path):
        if missing:
            self.logger.warning(
                f"{missing} item PLM feature rows were missing when loading [{path}]. "
                "Check feature_index_offset, plm_feature_index_offset, and item mapping."
            )

    def forward(self, item_seq, item_emb, item_seq_len):
        position_ids = torch.arange(
            item_seq.size(1), dtype=torch.long, device=item_seq.device
        )
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)

        input_emb = item_emb + self.position_embedding(position_ids)
        if self.train_stage == "transductive_ft":
            input_emb = input_emb + self.item_embedding(item_seq)
        input_emb = self.LayerNorm(input_emb)
        input_emb = self.dropout(input_emb)

        attention_mask = self.get_attention_mask(item_seq)
        trm_output = self.trm_encoder(
            input_emb, attention_mask, output_all_encoded_layers=True
        )
        output = trm_output[-1]
        return self.gather_indexes(output, item_seq_len - 1)

    def _plm_item_embedding(self, item_ids):
        return self.moe_adaptor(self.plm_embedding(item_ids))

    def _all_item_embedding(self):
        item_emb = self.moe_adaptor(self.plm_embedding.weight)
        if self.train_stage == "transductive_ft":
            item_emb = item_emb + self.item_embedding.weight
        return item_emb

    def _augment_sequence(self, item_seq, item_seq_len):
        keep_prob = 1.0 - self.item_drop_ratio
        keep_mask = torch.rand(item_seq.shape, device=item_seq.device) < keep_prob
        keep_mask = keep_mask | item_seq.eq(0)
        keep_mask[:, 0] = True

        use_item_drop = torch.rand((), device=item_seq.device) < self.item_drop_coefficient
        if use_item_drop:
            item_seq_aug = torch.zeros_like(item_seq)
            item_seq_len_aug = torch.zeros_like(item_seq_len)
            for row_id in range(item_seq.size(0)):
                valid_len = int(item_seq_len[row_id].item())
                valid_items = item_seq[row_id, :valid_len]
                valid_keep = keep_mask[row_id, :valid_len]
                kept_items = valid_items[valid_keep]
                if kept_items.numel() == 0 and valid_len > 0:
                    kept_items = valid_items[:1]
                kept_len = min(kept_items.numel(), item_seq.size(1))
                if kept_len > 0:
                    item_seq_aug[row_id, :kept_len] = kept_items[:kept_len]
                item_seq_len_aug[row_id] = max(kept_len, 1)
            item_emb_seq_aug = self.plm_embedding(item_seq_aug)
        else:
            item_seq_aug = item_seq
            item_seq_len_aug = item_seq_len
            aug_embedding = self.plm_embedding_aug or self.plm_embedding
            item_emb_seq = self.plm_embedding(item_seq)
            full_item_emb_seq_aug = aug_embedding(item_seq)
            item_emb_seq_aug = torch.where(
                keep_mask.unsqueeze(-1), item_emb_seq, full_item_emb_seq_aug
            )

        return item_seq_aug, item_seq_len_aug, item_emb_seq_aug

    def _contrastive_loss(self, anchor, positive, same_pos_id):
        pos_logits = (anchor * positive).sum(dim=1) / self.temperature
        all_logits = torch.matmul(anchor, positive.transpose(0, 1)) / self.temperature
        all_logits = all_logits.masked_fill(same_pos_id, -1e9)
        log_prob = pos_logits - torch.logsumexp(all_logits, dim=1)
        return -log_prob.mean()

    def pretrain(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]

        item_emb_list = self._plm_item_embedding(item_seq)
        seq_output = self.forward(item_seq, item_emb_list, item_seq_len)
        seq_output = F.normalize(seq_output, dim=1)

        pos_items = interaction[self.POS_ITEM_ID]
        pos_items_emb = F.normalize(self._plm_item_embedding(pos_items), dim=1)

        same_pos_id = pos_items.unsqueeze(1).eq(pos_items.unsqueeze(0))
        same_pos_id.fill_diagonal_(False)

        loss_seq_item = self._contrastive_loss(seq_output, pos_items_emb, same_pos_id)

        item_seq_aug, item_seq_len_aug, item_emb_seq_aug = self._augment_sequence(
            item_seq, item_seq_len
        )
        item_emb_seq_aug = self.moe_adaptor(item_emb_seq_aug)
        seq_output_aug = self.forward(item_seq_aug, item_emb_seq_aug, item_seq_len_aug)
        seq_output_aug = F.normalize(seq_output_aug, dim=1)
        loss_seq_seq = self._contrastive_loss(seq_output, seq_output_aug, same_pos_id)

        return loss_seq_item + self.lam * loss_seq_seq

    def calculate_loss(self, interaction):
        if self.train_stage == "pretrain":
            return self.pretrain(interaction)

        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        item_emb_list = self._plm_item_embedding(item_seq)
        seq_output = self.forward(item_seq, item_emb_list, item_seq_len)
        seq_output = F.normalize(seq_output, dim=1)
        pos_items = interaction[self.POS_ITEM_ID]

        if self.loss_type == "BPR":
            neg_items = interaction[self.NEG_ITEM_ID]
            all_item_emb = F.normalize(self._all_item_embedding(), dim=1)
            pos_items_emb = all_item_emb[pos_items]
            neg_items_emb = all_item_emb[neg_items]
            pos_score = torch.sum(seq_output * pos_items_emb, dim=-1)
            neg_score = torch.sum(seq_output * neg_items_emb, dim=-1)
            return self.loss_fct(pos_score, neg_score)

        test_item_emb = F.normalize(self._all_item_embedding(), dim=1)
        logits = torch.matmul(seq_output, test_item_emb.transpose(0, 1)) / self.temperature
        return self.loss_fct(logits, pos_items)

    def predict(self, interaction):
        scores = self.full_sort_predict(interaction)
        test_item = interaction[self.ITEM_ID]
        return scores.gather(1, test_item.view(-1, 1)).squeeze(1)

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        item_emb_list = self._plm_item_embedding(item_seq)
        seq_output = self.forward(item_seq, item_emb_list, item_seq_len)

        seq_output = F.normalize(seq_output, dim=-1)
        test_items_emb = F.normalize(self._all_item_embedding(), dim=-1)
        return torch.matmul(seq_output, test_items_emb.transpose(0, 1))
