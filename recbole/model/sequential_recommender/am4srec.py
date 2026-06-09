# -*- coding: utf-8 -*-
# @Time   : 2025/10/26
# @Author : Adapted for RecBole
# @File   :am4srec.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import os
from recbole.model.sequential_recommender.sasrec import SASRec
from recbole.model.abstract_recommender import SequentialRecommender
from recbole.utils import InputType
from recbole.model.layers import VanillaAttention
import random

# ============================================================================
# Part 1: Basic Transformer Modules (Adapted from modules.py)
# ============================================================================
class ExpertLayer(nn.Module):
    """Single Parametric Whitening Layer
    """
    def __init__(self, input_size, output_size, dropout=0.0):
        super(ExpertLayer, self).__init__()

        self.dropout = nn.Dropout(p=dropout)
        self.lin = nn.Linear(input_size, output_size)
        self.norm = nn.LayerNorm(output_size, eps=1e-12)
        self.apply(self._init_weights)

    def gelu(self, x):
        return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=0.02)

    def forward(self, x):
        return self.norm(self.dropout(self.lin(x)))

class MoELayer(nn.Module):
    """
    MoE-enhanced Adaptor
    """
    def __init__(self, n_exps, layers, dropout=0.0, noise=True):
        super(MoELayer, self).__init__()

        self.n_exps = n_exps
        self.noisy_gating = noise

        self.experts = nn.ModuleList([ExpertLayer(layers[0], layers[1], dropout) for i in range(n_exps)])
        self.w_gate = nn.Parameter(torch.zeros(layers[0], n_exps), requires_grad=True)
        self.w_noise = nn.Parameter(torch.zeros(layers[0], n_exps), requires_grad=True)

    def top_k_gating(self, x):
        clean_logits = x @ self.w_gate
        logits = clean_logits
        gates = F.softmax(logits, dim=-1)
        return gates

    def forward(self, x):
        gates = self.top_k_gating(x) # (B, n_E)
        expert_outputs = [self.experts[i](x).unsqueeze(-2) for i in range(self.n_exps)] # [(B, 1, D)]
        expert_outputs = torch.cat(expert_outputs, dim=-2)
        multiple_outputs = gates.unsqueeze(-1) * expert_outputs
        return multiple_outputs.sum(dim=-2)

class AttnLayer(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.feature_att_layer = VanillaAttention(input_size, hidden_size)

    def forward(self, input_tensor):
        result, _ = self.feature_att_layer(input_tensor)
        return result

class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_inner, dropout):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_inner)
        self.w_2 = nn.Linear(d_inner, d_model)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout = nn.Dropout(dropout)
        self.activate = nn.ReLU()

    def forward(self, x):
        residual = x
        x = self.dropout(self.w_2(self.activate(self.w_1(x))))
        return self.layer_norm(residual + x)

class SelfAttention(nn.Module):
    def __init__(self, temperature, dropout):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(dropout)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, query, key, value, mask=None):
        attn = torch.matmul(query, key.transpose(-2, -1)) / self.temperature
        if mask is not None:
            attn = attn + mask
        p_attn = self.dropout(self.softmax(attn))
        return torch.matmul(p_attn, value), p_attn

class MultiHeadedAttention(nn.Module):
    def __init__(self, n_heads, d_model, dropout):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.d_v = self.d_k

        self.w_Q = nn.Linear(d_model, n_heads * self.d_k, bias=False)
        self.w_K = nn.Linear(d_model, n_heads * self.d_k, bias=False)
        self.w_V = nn.Linear(d_model, n_heads * self.d_v, bias=False)
        self.fc = nn.Linear(n_heads * self.d_v, d_model, bias=False)

        self.self_attention = SelfAttention(temperature=self.d_k**0.5, dropout=dropout)
        self.dropout = nn.Dropout(p=dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, query, key, value, mask=None):
        sz_b, len_q, len_k, len_v = query.size(0), query.size(1), key.size(1), value.size(1)
        residual = query
        q = self.w_Q(query).view(sz_b, len_q, self.n_heads, self.d_k).transpose(1, 2)
        k = self.w_K(key).view(sz_b, len_k, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_V(value).view(sz_b, len_v, self.n_heads, self.d_v).transpose(1, 2)

        x, _ = self.self_attention(q, k, v, mask=mask)
        x = x.transpose(1, 2).contiguous().view(sz_b, len_q, self.d_model)
        x = self.dropout(self.fc(x))
        return self.layer_norm(residual + x)

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_inner, dropout):
        super().__init__()
        self.multi_head_attention = MultiHeadedAttention(n_heads, d_model, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_inner, dropout)

    def forward(self, block_input, mask=None):
        output = self.multi_head_attention(block_input, block_input, block_input, mask)
        return self.feed_forward(output)

# ============================================================================
# Part 2: Special QKKV Modules (Adapted from modules.py)
# ============================================================================

class SelfAttention_QKKV(nn.Module):
    def __init__(self, temperature, dropout):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(dropout)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, query, key, key_modal, value):
        # Q * K^T
        attn = torch.matmul(query, key.transpose(-2, -1)) / self.temperature
        # Q * K_modal^T (Cross attention with ID features)
        attn_modal = torch.matmul(query, key_modal.transpose(-2, -1)) / self.temperature
        # Sum them up
        attn = attn + attn_modal 
        p_attn = self.dropout(self.softmax(attn))
        return torch.matmul(p_attn, value), p_attn

class MultiHeadedAttention_QKKV(nn.Module):
    def __init__(self, n_heads, d_model, dropout):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.d_v = self.d_k

        self.w_Q = nn.Linear(d_model, n_heads * self.d_k, bias=False)
        self.w_K = nn.Linear(d_model, n_heads * self.d_k, bias=False)
        self.w_V = nn.Linear(d_model, n_heads * self.d_v, bias=False)
        self.fc = nn.Linear(n_heads * self.d_v, d_model, bias=False)

        self.self_attention = SelfAttention_QKKV(temperature=self.d_k**0.5, dropout=dropout)
        self.dropout = nn.Dropout(p=dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, query, key, key_modal, value):
        sz_b = query.size(0)
        residual = query
        q = self.w_Q(query).view(sz_b, -1, self.n_heads, self.d_k).transpose(1, 2)
        k = self.w_K(key).view(sz_b, -1, self.n_heads, self.d_k).transpose(1, 2)
        # key_modal corresponds to ID embeddings
        k_modal = self.w_K(key_modal).view(sz_b, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_V(value).view(sz_b, -1, self.n_heads, self.d_v).transpose(1, 2)

        x, _ = self.self_attention(q, k, k_modal, v)
        x = x.transpose(1, 2).contiguous().view(sz_b, -1, self.d_model)
        x = self.dropout(self.fc(x))
        return self.layer_norm(residual + x)

class MultiScaleFusionAttention(nn.Module):
    def __init__(self, n_heads, hidden_size, dropout=0.1):
        super(MultiScaleFusionAttention, self).__init__()
        self.n_heads = n_heads
        self.hidden_size = hidden_size
        self.d_k = hidden_size // n_heads

        self.W_Q = nn.Linear(hidden_size, hidden_size)
        self.W_K = nn.Linear(hidden_size, hidden_size)
        self.W_V = nn.Linear(hidden_size, hidden_size)
        
        # 模态融合权重（QKKV思想的体现）
        self.fusion_gate = nn.Parameter(torch.ones(n_heads, 1, 1) * 0.5)
        
        self.fc = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

        # 定义多尺度衰减因子 (Temporal Decay Factors)
        # 从 1.0 (专注极短时间) 到 0.0 (全局关注)
        scales = [1.0 / math.pow(2, i) for i in range(n_heads)]
        self.register_buffer('scales', torch.tensor(scales).view(1, n_heads, 1, 1))
        
        self.dropout = nn.Dropout(p=dropout)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-6)

    def forward(self, Q, K, K_modal, V, mask=None):
        """
        Q: 当前模态的 Query
        K: 当前模态的 Key
        V: 当前模态的 Value
        K_modal: 辅助模态的 Key (Fusion 思想)
        """
        batch_size = Q.size(0)
        residual = Q
        len_q, len_k = Q.size(1), K.size(1)

        # 1. 线性变换
        q = self.W_Q(Q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_K(K).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_V(V).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        # 2. 计算自模态注意力分数 (Self-Attention Energy)
        attn_score = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 3. 融入辅助模态信息 (Fusion Logic)
        if K_modal is not None:
            # 将辅助模态的 Key 映射到多头空间
            k_m = K_modal.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
            attn_modal = torch.matmul(q, k_m.transpose(-2, -1)) / math.sqrt(self.d_k)
            # 根据 fusion_gate 动态融合两组分数
            attn_score = self.fusion_gate * attn_score + (1 - self.fusion_gate) * attn_modal

        # 4. 核心改进：多尺度时间窗过滤 (Multi-Scale Temporal Bias)
        # 计算相对位置距离 d = |i - j|
        dist = torch.arange(len_q, device=Q.device).view(-1, 1) - \
               torch.arange(len_k, device=Q.device).view(1, -1)
        dist = dist.float().abs().unsqueeze(0).unsqueeze(0) # [1, 1, len_q, len_k]
        
        # 对不同的 Head 施加不同程度的时间惩罚
        # bias = - scale * dist
        temporal_bias = -1.0 * self.scales * dist
        attn_score += temporal_bias

        attn_prob = F.softmax(attn_score, dim=-1)
        attn_prob = self.dropout(attn_prob)

        out = torch.matmul(attn_prob, v)
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.hidden_size)
        out = self.dropout(self.fc(out))
        return self.layer_norm(residual + out)

class MultiScaleFusionAttention_new(nn.Module):
    def __init__(self, n_heads=2, hidden_size=64, dropout=0.1):
        super(MultiScaleFusionAttention, self).__init__()
        self.n_heads = n_heads
        self.d_k = hidden_size // n_heads

        self.W_Q = nn.Linear(hidden_size, hidden_size)
        self.W_K = nn.Linear(hidden_size, hidden_size)
        self.W_V = nn.Linear(hidden_size, hidden_size)
        
        # 保持原有的静态融合门控
        self.fusion_gate = nn.Parameter(torch.ones(n_heads, 1, 1) * 0.5)
        
        # --- 核心改进 1: 可学习的对数尺度 ---
        # 初始值设为 [0.0, -2.0]，对应 exp 后约为 [1.0, 0.13]
        # Head 1 负责极短期，Head 2 初始负责较长时期
        self.log_scales = nn.Parameter(torch.tensor([0.0, -2.0]).view(1, n_heads, 1, 1))
        
        # --- 核心改进 2: 每个头独立的温度调节系数 ---
        self.temp_weight = nn.Parameter(torch.ones(1, n_heads, 1, 1))

        self.fc = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-6)

    def forward(self, Q, K, K_modal, V, mask=None):
        batch_size = Q.size(0)
        len_q, len_k = Q.size(1), K.size(1)

        q = self.W_Q(Q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_K(K).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_V(V).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        # 应用可学习的温度缩放
        attn_score = torch.matmul(q, k.transpose(-2, -1)) / (math.sqrt(self.d_k) * self.temp_weight)

        if K_modal is not None:
            k_m = K_modal.view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
            attn_modal = torch.matmul(q, k_m.transpose(-2, -1)) / (math.sqrt(self.d_k) * self.temp_weight)
            attn_score = self.fusion_gate * attn_score + (1 - self.fusion_gate) * attn_modal

        # --- 核心改进 3: 精细化的时域偏置 ---
        dist = torch.arange(len_q, device=Q.device).view(-1, 1) - \
               torch.arange(len_k, device=Q.device).view(1, -1)
        dist = dist.float().abs().unsqueeze(0).unsqueeze(0)
        
        # 通过 exp 确保 scale > 0，模型会自动寻找长短期兴趣的最优分界点
        learned_scales = torch.exp(self.log_scales)
        temporal_bias = -1.0 * learned_scales * dist
        attn_score += temporal_bias

        if mask is not None:
            attn_score = attn_score.masked_fill(mask == 0, -1e9)

        attn_prob = F.softmax(attn_score, dim=-1)
        attn_prob = self.dropout(attn_prob)

        out = torch.matmul(attn_prob, v)
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.hidden_size)
        
        # 统一 FC 与 Dropout 顺序以稳定残差
        out = self.dropout(self.fc(out))
        return self.layer_norm(Q + out)   

class TransformerBlock_QKKV(nn.Module):
    def __init__(self, d_model, n_heads, d_inner, dropout):
        super().__init__()
        self.multi_head_attention = MultiScaleFusionAttention(n_heads, d_model, dropout)
        # self.multi_head_attention = MultiHeadedAttention_QKKV(n_heads, d_model, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_inner, dropout)

    def forward(self, modal_input, id_input):
        # query=modal, key=modal, key_modal=id, value=modal
        output = self.multi_head_attention(modal_input, modal_input, id_input, modal_input)
        return self.feed_forward(output)

# ============================================================================
# Part 3: Fusion Layers (IMT and MT)
# ============================================================================

class MergedAttentionFusion(nn.Module):
    """Corresponds to IMT in original code"""
    def __init__(self, embedding_dim, dropout, n_heads, n_layers, num_words_title, modal_sentence_len):
        super(MergedAttentionFusion, self).__init__()
        self.num_words_title = num_words_title
        self.modal_sentence_len = modal_sentence_len
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(embedding_dim, n_heads, embedding_dim * 4, dropout)
            for _ in range(n_layers)
        ])
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, id_feats, id_mask, lang_feats, lang_mask, visn_feats, visn_mask):
        def process_mask(mask):
            mask = mask.unsqueeze(1).unsqueeze(2)
            return (1.0 - mask) * -10000.0

        lang_mask = process_mask(lang_mask)
        visn_mask = process_mask(visn_mask)
        id_mask = process_mask(id_mask)

        att_output = torch.cat([lang_feats, visn_feats, id_feats], dim=1)
        att_output = self.dropout(att_output)
        
        mask_output = torch.cat([lang_mask, visn_mask, id_mask], dim=-1)
        mask_output = mask_output.expand((-1, -1, mask_output.size(-1), -1))

        for transformer in self.transformer_blocks:
            att_output = transformer(att_output, mask_output)

        # Slice outputs (Original Logic)
        z = att_output[:, -self.modal_sentence_len:, :][:, 0] # ID
        x = att_output[:, :self.num_words_title, :][:, 0] # Text
        y = att_output[:, self.num_words_title:-self.modal_sentence_len, :][:, 0] # Visual
        
        return z, x, y

class MergedAttentionFusion_QKKV(nn.Module):
    """Corresponds to MT in original code"""
    def __init__(self, embedding_dim, dropout, n_heads, n_layers):
        super(MergedAttentionFusion_QKKV, self).__init__()
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock_QKKV(embedding_dim, n_heads, embedding_dim * 4, dropout)
            for _ in range(max(1, n_layers)) 
        ])

    def forward(self, id_feats, modal_feats):
        att_output = modal_feats
        for transformer in self.transformer_blocks:
            att_output = transformer(att_output, id_feats)
        return att_output

# ============================================================================
# Part 4: User Encoder (Adapted from user_encoders.py)
# ============================================================================

class CustomTransformerEncoder(nn.Module):
    def __init__(self, n_vocab, n_position, d_model, n_heads, dropout, n_layers):
        super(CustomTransformerEncoder, self).__init__()
        self.position_embedding = nn.Embedding(n_position, d_model)
        self.dropout = nn.Dropout(p=dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_model * 4, dropout)
            for _ in range(n_layers)
        ])
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            nn.init.xavier_normal_(module.weight.data)
        elif isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight.data)
            if module.bias is not None:
                nn.init.constant_(module.bias.data, 0)

    def forward(self, input_embs, log_mask, att_mask):
        # Generate position IDs
        position_ids = torch.arange(log_mask.size(1), dtype=torch.long, device=log_mask.device)
        position_ids = position_ids.unsqueeze(0).expand_as(log_mask)
        
        output = self.layer_norm(input_embs + self.position_embedding(position_ids))
        output = self.dropout(output)
        for transformer in self.transformer_blocks:
            output = transformer(output, att_mask)
        return output

# ============================================================================
# Part 5: Main Model Class (AM4SRec)
# ============================================================================

class AM4SRec(SASRec):
    """
    Multi-Modal SASRec migrated from custom PyTorch implementation.
    Includes IMT and MT(QKKV) fusion modules.
    """
    # input_type = InputType.PAIRwise 

    def __init__(self, config, dataset):
        super(AM4SRec, self).__init__(config, dataset)

        # --- Hyperparameters ---
        self.embedding_dim = config['hidden_size'] # args.embedding_dim
        self.max_seq_len = config['max_seq_len'] 
        self.n_layers = config['n_layers'] # args.transformer_block
        self.n_heads = config['n_heads'] # args.num_attention_heads
        self.attn_dropout_prob = config['attn_dropout_prob'] # args.drop_rate
        
        # Fusion Params
        # self.num_words_title = config['num_words_title']
        # self.image_sentence_len = config['image_sentence_len']
        # self.modal_sentence_len = config['modal_sentence_len']
        self.merged_att_layers = config['merged_att_layers']
        self.modal_dim = 768

        # 动态 Alpha 配置
        self.start_alpha = config['start_alpha'] if 'start_alpha' in config else 1.0
        self.end_alpha = config['end_alpha'] if 'end_alpha' in config else 1.5
        self.total_epochs = config['epochs'] 
        self.current_epoch = 0 # 初始 epoch

        # Loss Params
        self.tau = config['tau']
        self.temper = config['temper'] 
        self.nip_lambda = config['nip_lambda']
        self.ml_lambda = config['ml_lambda']
        self.cmcl_lambda = config['cmcl_lambda']
        self.norm_lambda = config['norm_lambda']

        self.mt_flag = config['mt_flag']
        self.sm_flag = config['sm_flag']
        self.fuse_flag = config['fuse_flag']
        self.auxiliary_flag = config['auxiliary_flag']
        self.alpha_flag = config['alpha_flag']
        self.weighted_score_flag = config['weighted_score_flag']
        self.idt_len = config['idt_len']
        self.idv_len = config['idv_len']
        self.id_fusion = config['id_fusion']
        self.sm_prob = config['sm_prob']

        # Define embeddings for text 
        trans_text = nn.Linear(30, 8).to('cpu')
        t_feat = torch.zeros((self.n_items, 30, 768))
        # t_feat[:, :30, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/t_feat_Sport_30.pt",map_location='cpu')
        t_feat[:, :30, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/t_feat_Art_30.pt",map_location='cpu')
        # t_feat[:, :30, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/t_feat_Electronics_30.pt",map_location='cpu')
        # t_feat[:, :30, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/t_feat_M_ML-1M_30.pt",map_location='cpu')
        # t_feat[:, :30, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/t_feat_Office_30.pt",map_location='cpu')
        t_feat = trans_text(t_feat[1:, :30, :].transpose(1, 2)).transpose(1, 2).detach().numpy()
        self.t_embs = torch.from_numpy(t_feat).float().to(self.device)
        del t_feat

        # Define embeddings for vision 
        trans_visual = nn.Linear(50, 8).to('cpu')
        v_feat  = torch.zeros((self.n_items, 50, 768))
        # v_feat[:, :50, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/v_feat_Sport.pt",map_location='cpu')
        v_feat[:, :50, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/v_feat_Art.pt",map_location='cpu')
        # v_feat[:, :50, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/v_feat_Electronics.pt",map_location='cpu')
        # v_feat[:, :50, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/v_feat_M_ML-1M.pt",map_location='cpu')
        # v_feat[:, :50, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/v_feat_Office.pt",map_location='cpu')
        v_feat = trans_visual(v_feat[1:, :50, :].transpose(1, 2)).transpose(1, 2).detach().numpy()
        self.v_embs = torch.from_numpy(v_feat).float().to(self.device)
        del v_feat

        # Define embeddings for anchor id 
        id_t_feat  = torch.zeros((self.n_items, 4, 768))
        # id_t_feat[:, :4, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/m_feat_Sport_4_30.pt",map_location='cpu')
        # id_t_feat[:, :4, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/m_feat_Art_4_15.pt",map_location='cpu')
        id_t_feat[:, :4, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/m_feat_Art_4_" + str(self.idt_len) + ".pt",map_location='cpu')
        # id_t_feat[:, :4, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/m_feat_Electronics_4_30.pt",map_location='cpu')
        # id_t_feat[:, :4, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/m_feat_Electronics_4_" + str(self.idt_len) + ".pt",map_location='cpu')
        # id_t_feat[:, :4, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/m_feat_M_ML-1M_4_" + str(self.idt_len) + ".pt",map_location='cpu')
        # id_t_feat[:, :4, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/m_feat_Office_4_" + str(self.idt_len) + ".pt",map_location='cpu')
        id_v_feat  = torch.zeros((self.n_items, 4, 768))
        # id_v_feat[:, :4, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/i_feat_Sport_4_30.pt",map_location='cpu')
        # id_v_feat[:, :4, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/i_feat_Art_4_30.pt",map_location='cpu')
        id_v_feat[:, :4, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/i_feat_Art_4_" + str(self.idv_len) + ".pt",map_location='cpu')
        # id_v_feat[:, :4, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/i_feat_Electronics_4_30.pt",map_location='cpu')
        # id_v_feat[:, :4, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/i_feat_Electronics_4_" + str(self.idv_len) + ".pt",map_location='cpu')
        # id_v_feat[:, :4, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/i_feat_M_ML-1M_4_" + str(self.idv_len) + ".pt",map_location='cpu')
        # id_v_feat[:, :4, :] = torch.load("/home/tuijiansuanfa/liruixin/program/MMT/code/i_feat_Office_4_" + str(self.idv_len) + ".pt",map_location='cpu')
        self.id_embs = torch.stack((id_t_feat[1:, :4, :].float(), id_v_feat[1:, :4, :].float()), dim=2).reshape(id_t_feat[1:, :4, :].float().shape[0], -1, id_t_feat[1:, :4, :].float().shape[2]).to(self.device)
        del id_t_feat,id_v_feat

        # --- 1. Projections ---
        # self.id_proj = nn.Linear(self.embedding_dim, self.embedding_dim)
        # self.text_proj= nn.Linear(self.embedding_dim, self.embedding_dim)
        # self.image_proj = nn.Linear(self.embedding_dim, self.embedding_dim)

        # --- 2. Fusion Layers ---
        # 2a. Triple-modal MOE (Initial Fusion)
        # Define layers for id encoder
        self.id_embedding = nn.Embedding(self.n_items, self.modal_dim, padding_idx=0)
        self.id_embedding.weight.requires_grad = False
        self.id_attn = AttnLayer(self.modal_dim, self.hidden_size)
        self.moe_0 = MoELayer(
            config['n_exps'],
            [self.modal_dim, self.hidden_size],
            config['adaptor_dropout_prob']
        )

        # Define layers for text encoder
        self.desc_embedding = nn.Embedding(self.n_items, self.modal_dim, padding_idx=0)
        self.desc_embedding.weight.requires_grad = False
        self.desc_attn = AttnLayer(self.modal_dim, self.hidden_size)
        self.moe_1 = MoELayer(
            config['n_exps'],
            [self.modal_dim, self.hidden_size],
            config['adaptor_dropout_prob']
        )

        # Define layers for image encoder
        self.img_embedding = nn.Embedding(self.n_items, self.modal_dim, padding_idx=0)
        self.img_embedding.weight.requires_grad = False
        self.img_attn = AttnLayer(self.modal_dim, self.hidden_size)
        self.moe_2 = MoELayer(
            config['n_exps'],
            [self.modal_dim, self.hidden_size],
            config['adaptor_dropout_prob']
        )

        # 2b. IMT (Initial Fusion)
        # self.IMT = MergedAttentionFusion(
        #     embedding_dim=self.embedding_dim,
        #     dropout=self.dropout_prob,
        #     n_heads=self.merged_att_layers,
        #     n_layers=self.merged_att_layers,
        #     num_words_title=self.num_words_title,
        #     modal_sentence_len=self.modal_sentence_len
        # )
        
        # 2b. MT (QKKV Fusion)
        self.MT = MergedAttentionFusion_QKKV(
            embedding_dim=self.embedding_dim,
            dropout=self.attn_dropout_prob,
            n_heads=self.n_heads,
            n_layers=self.merged_att_layers
        )

        # 3. Score Attention Mechanism
        self.confidence_gate = nn.Sequential(
            nn.Linear(self.hidden_size * 3, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, 3),
            nn.Softmax(dim=-1)
        )

    # --- Loss Helper Functions ---
    def next_item_pred_task(self, seq_output, same_pos_id, pos_item_emb):
        pos_items_emb = F.normalize(pos_item_emb, dim=1)

        pos_logits1 = torch.exp((seq_output * pos_items_emb).sum(dim=1, keepdim=True) / self.temper)
        # pos_logits2 = torch.exp((seq_output_aug * pos_items_emb).sum(dim=1, keepdim=True) / self.temperature)

        neg_logits1 = torch.matmul(seq_output, pos_items_emb.transpose(0, 1)) / self.temper
        # neg_logits2 = torch.matmul(seq_output_aug, pos_items_emb.transpose(0, 1)) / self.temperature

        neg_logits1 = torch.where(same_pos_id, torch.tensor([0], dtype=torch.float, device=same_pos_id.device), neg_logits1)
        # neg_logits2 = torch.where(same_pos_id, torch.tensor([0], dtype=torch.float, device=same_pos_id.device), neg_logits2)

        neg_logits1 = torch.exp(neg_logits1).sum(dim=1)
        # neg_logits2 = torch.exp(neg_logits2).sum(dim=1)

        # loss = -torch.log((pos_logits1 + pos_logits2) / (neg_logits1 + neg_logits2))
        loss = -torch.log((pos_logits1) / (neg_logits1))
        return loss.mean()

    def next_item_pred_task_fuse(self, seq_output, same_pos_id, pos_item_emb, seq_output_aug=None, seq_output_aug_2=None):
        pos_items_emb = F.normalize(pos_item_emb, dim=1)

        pos_logits1 = torch.exp((seq_output * pos_items_emb).sum(dim=1, keepdim=True) / self.temper)
        pos_logits2 = torch.exp((seq_output_aug * pos_items_emb).sum(dim=1, keepdim=True) / self.temper)
        pos_logits3 = torch.exp((seq_output_aug_2 * pos_items_emb).sum(dim=1, keepdim=True) / self.temper)

        neg_logits1 = torch.matmul(seq_output, pos_items_emb.transpose(0, 1)) / self.temper
        neg_logits2 = torch.matmul(seq_output_aug, pos_items_emb.transpose(0, 1)) / self.temper
        neg_logits3 = torch.matmul(seq_output_aug_2, pos_items_emb.transpose(0, 1)) / self.temper

        # FIX 1: Mask with -1e9 instead of 0, so exp(-1e9) becomes 0 in the denominator
        mask_val = torch.tensor([-1e9], dtype=torch.float, device=same_pos_id.device)
        neg_logits1 = torch.where(same_pos_id, mask_val, neg_logits1)
        neg_logits2 = torch.where(same_pos_id, mask_val, neg_logits2)
        neg_logits3 = torch.where(same_pos_id, mask_val, neg_logits3)

        # FIX 2: Add keepdim=True to prevent (B, 1) / (B,) broadcasting into a (B, B) matrix
        neg_logits1 = torch.exp(neg_logits1).sum(dim=1, keepdim=True)
        neg_logits2 = torch.exp(neg_logits2).sum(dim=1, keepdim=True)
        neg_logits3 = torch.exp(neg_logits3).sum(dim=1, keepdim=True)

        numerator = pos_logits1 + pos_logits2 + pos_logits3
        denominator = neg_logits1 + neg_logits2 + neg_logits3

        # FIX 3: Add 1e-8 epsilon to prevent log(0) underflows
        return -torch.log((numerator / (denominator + 1e-8)) + 1e-8).mean()

    def mutual_learing_task(self, logits_S, logits_T, tau=0.3):
        """
        Calculate the cross entropy between seq_output and seq_output_aug

        :param seq_output_T: Tensor of shape (batch_size, length, num_labels) or (batch_size, num_labels)
        :param seq_output_S: Tensor of shape (batch_size, length, num_labels) or (batch_size, num_labels)
        :param tau: A float or a tensor of shape (batch_size, length) or (batch_size,)
        """

        beta_logits_S = logits_S / tau
        beta_logits_T = logits_T / tau
        
        p_T = F.softmax(beta_logits_T, dim=-1)
        loss = -(p_T * F.log_softmax(beta_logits_S, dim=-1)).sum(dim=-1).mean()

        return loss * (tau * tau)

    def mutual_learning_task_auxiliary(self, logits_S, logits_T, tau=0.3):
        """
        改进版：对称动态温度互学习
        Calculate the cross entropy between seq_output and seq_output_aug

        :param seq_output_T: Tensor of shape (batch_size, length, num_labels) or (batch_size, num_labels)
        :param seq_output_S: Tensor of shape (batch_size, length, num_labels) or (batch_size, num_labels)
        :param tau: A float or a tensor of shape (batch_size, length) or (batch_size,)
        """

        # 1. 动态温度计算（基于分布的确定性）
        # 确定性越高，温度越低（更尖锐）
        entropy = -torch.sum(F.softmax(logits_T, dim=-1) * F.log_softmax(logits_T, dim=-1), dim=-1)
        
        # 2. 归一化熵 (H_norm = H / log(N))
        # 假设 num_items 是分类的总数，N 越大，max_entropy 越大
        num_items = logits_T.size(-1)
        max_entropy = math.log(num_items)
        normalized_entropy = entropy / max_entropy
        
        # 3. Tanh 映射逻辑
        # 我们希望 normalized_entropy 在 0.4~0.6 之间时，tau 接近 0.3
        # 当 alpha=2 时，H_norm 从 0.2 到 0.8 变化，tau 会平滑地从 0.25 变到 0.35
        alpha = 2.0 
        center = 0.5 # 这里的 center 可以根据你之前观察到的 normalized_entropy 均值微调
        
        # 计算动态偏移量，范围在 [-0.1, 0.1]
        offset = 0.1 * torch.tanh(alpha * (normalized_entropy - center))
        tau_dynamic = tau + offset
        
        # 物理保底收缩（防止极端 N 导致溢出）
        tau_dynamic = torch.clamp(tau_dynamic, min=0.2, max=0.4).mean()
        
        beta_logits_S = logits_S / tau_dynamic
        beta_logits_T = logits_T / tau_dynamic
        
        p_T = F.softmax(beta_logits_T, dim=-1)
        loss = -(p_T * F.log_softmax(beta_logits_S, dim=-1)).sum(dim=-1).mean()

        return loss * (tau_dynamic * tau_dynamic)

    def modality_contrastive_task(self, mod1, mod2, pos_id):
        mod1 = F.normalize(mod1, dim=1)
        mod2 = F.normalize(mod2, dim=1)
        
        # 确保你在 __init__ 中有 self.temper = config['tau'] 或类似赋值
        temper = self.temper 
        
        # 1. 计算正样本得分
        pos_logits = torch.exp((mod1 * mod2).sum(dim=1, keepdim=True) / temper)
        
        # 2. 计算所有成对的 logits
        neg_logits1 = torch.matmul(mod1, mod2.t()) / temper
        neg_logits2 = torch.matmul(mod1, mod1.t()) / temper
        neg_logits3 = torch.matmul(mod2, mod2.t()) / temper

        # 3. 创建 Mask：排除对角线（自身与自身）
        bs = pos_id.shape[0]
        mask = torch.eye(bs, dtype=torch.bool, device=mod1.device)
        
        # 4. 核心修复：使用极小负数 (-1e9) 进行 Mask
        # 这样在 exp(-1e9) 之后会变成 0，不会像你之前的代码那样导致分母出现负数
        mask_val = torch.tensor([-1e9], dtype=torch.float, device=mod1.device)
        neg_logits1 = torch.where(mask, mask_val, neg_logits1)
        neg_logits2 = torch.where(mask, mask_val, neg_logits2)
        neg_logits3 = torch.where(mask, mask_val, neg_logits3)

        # 5. 计算负样本指数和（因为 Mask 已经是 -1e9，直接 sum 即可）
        neg_sum1 = torch.exp(neg_logits1).sum(dim=1, keepdim=True)
        neg_sum2 = torch.exp(neg_logits2).sum(dim=1, keepdim=True)
        neg_sum3 = torch.exp(neg_logits3).sum(dim=1, keepdim=True)

        # 6. 计算最终 Loss，加入 1e-8 防止 log(0)
        # 注意：不再需要减去 neg_logits22，因为上一步已经通过 Mask 把它变 0 了
        loss1 = -torch.log((pos_logits + 1e-8) / (neg_sum1 + neg_sum2 + 1e-8))
        loss2 = -torch.log((pos_logits + 1e-8) / (neg_sum1 + neg_sum3 + 1e-8))
        
        return (loss1.mean() + loss2.mean()) / 2.0

    def get_current_alpha(self):
            """线性增长策略：随着 epoch 增加，alpha 从 start 变到 end"""
            if self.total_epochs <= 1:
                return self.start_alpha
            
            # 计算进度比例 (0.0 ~ 1.0)
            progress = min(self.current_epoch / self.total_epochs, 1.0)
            # 线性插值
            alpha = self.start_alpha + (self.end_alpha - self.start_alpha) * progress
            return alpha

    def modality_contrastive_task_alpha(self, mod1, mod2, pos_id):
        """内置动态 Alpha 的硬负样本挖掘对比损失"""
        mod1 = F.normalize(mod1, dim=1)
        mod2 = F.normalize(mod2, dim=1)
        temper = self.temper
        
        # 获取当前的动态 alpha
        alpha = self.get_current_alpha()
        
        # 1. 计算所有成对的相似度 (Logits)
        # 注意：这里先不加 exp，因为要对负样本做 alpha 缩放
        pos_logits = (mod1 * mod2).sum(dim=1, keepdim=True) / temper # [B, 1]
        neg_logits1 = torch.matmul(mod1, mod2.t()) / temper        # [B, B]
        neg_logits2 = torch.matmul(mod1, mod1.t()) / temper        # [B, B]
        neg_logits3 = torch.matmul(mod2, mod2.t()) / temper        # [B, B]

        # 2. 构造 Mask 排除对角线
        bs = pos_id.shape[0]
        mask = torch.eye(bs, dtype=torch.bool, device=mod1.device)
        mask_val = torch.tensor([-1e9], device=mod1.device)
        
        # 3. 硬负样本挖掘核心：对负样本 Logits 进行 alpha 次方缩放
        # 逻辑：logits * alpha 之后再取 exp，等同于 exp(logits)^alpha
        def get_hard_neg_sum(logits, mask, alpha):
            masked_logits = torch.where(mask, mask_val, logits)
            return torch.exp(masked_logits * alpha).sum(dim=1, keepdim=True)

        neg_sum1 = get_hard_neg_sum(neg_logits1, mask, alpha)
        neg_sum2 = get_hard_neg_sum(neg_logits2, mask, alpha)
        neg_sum3 = get_hard_neg_sum(neg_logits3, mask, alpha)

        # 4. 计算 Loss
        # 分母需要统一：由于负样本被 alpha 缩放了，正样本也需要对应处理以保持量级一致
        # 但通常为了保持正样本吸引力稳定，分子使用 exp(pos_logits)，分母加入缩放后的负样本
        loss1 = -torch.log(torch.exp(pos_logits) / (torch.exp(pos_logits) + neg_sum1 + neg_sum2 + 1e-8))
        loss2 = -torch.log(torch.exp(pos_logits) / (torch.exp(pos_logits) + neg_sum1 + neg_sum3 + 1e-8))
        
        return (loss1.mean() + loss2.mean()) / 2.0

    def uniformity_loss(self, x, t=2.0):
        """计算特征的均匀分布损失"""
        # x shape: [B, H]
        # 1. 投影到单位超球面 (L2 归一化)
        x = F.normalize(x, dim=-1)
        
        # 2. 计算 Batch 内两两样本的欧式距离平方
        # pdist 效率极高，返回的是一维的压缩距离矩阵
        sq_dist = torch.pdist(x, p=2).pow(2)
        
        # 3. 计算排斥力
        return torch.log(torch.exp(-t * sq_dist).mean())

    # --- Core Logic ---

    def forward(self, item_seq, item_emb, item_seq_len):
        position_ids = torch.arange(item_seq.size(1), dtype=torch.long, device=item_seq.device)
        position_ids = position_ids.unsqueeze(0).expand_as(item_seq)
        position_embedding = self.position_embedding(position_ids)

        input_emb = item_emb + position_embedding
        input_emb = self.LayerNorm(input_emb)
        input_emb = self.dropout(input_emb)

        extended_attention_mask = self.get_attention_mask(item_seq)

        trm_output = self.trm_encoder(input_emb, extended_attention_mask, output_all_encoded_layers=True)
        output = trm_output[-1]
        output = self.gather_indexes(output, item_seq_len - 1)

        return output  # [B H]

    def triple_seq_mixup(self, sequence, emb_id, emb_text, emb_visual):  # id, text, visual
        prob = random.uniform(0, 0.5)
        # prob = random.uniform(0, self.sm_prob)

        mask1 = torch.bernoulli(torch.full(emb_id.shape[:2], prob))[:, :, None].to(emb_id.device)
        mask2 = torch.bernoulli(torch.full(emb_id.shape[:2], prob))[:, :, None].to(emb_id.device)
        mask2 = mask2 * (1 - mask1)
        mask3 = 1 - mask1 - mask2

        masked_items = (sequence == 0)  # mask/pad token should use attr emb
        mask1[masked_items] = 0
        mask2[masked_items] = 0
        mask3[masked_items] = 0

        result_id = emb_id

        if self.id_fusion:
            # ID 模态
            result_id = emb_id * mask1 + emb_text * mask2 + emb_visual * mask3
        
        # Text 模态
        result_text = emb_text * mask1 + emb_id * mask2 + emb_visual * mask3

        # Visual 模态
        result_visual = emb_visual * mask1 + emb_id * mask2 + emb_text * mask3

        return result_id, result_text, result_visual

    def calculate_loss(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        # pos_id = interaction['item_id']   
        pos_id = interaction[self.POS_ITEM_ID]

        # Forward Pass
        id_embs = self.id_attn(self.id_embs)
        self.id_embedding.weight.data[1:].copy_(id_embs)
        t_embs = self.desc_attn(self.t_embs)
        self.desc_embedding.weight.data[1:].copy_(t_embs)
        v_embs = self.img_attn(self.v_embs)
        self.img_embedding.weight.data[1:].copy_(v_embs)

        # id_embs = self.id_attn(self.id_embs)
        # self.id_embedding.weight.data[1:].copy_(id_embs)
        # t_embs = self.desc_attn(self.t_embs)
        # self.desc_embedding.weight.data[1:].copy_(t_embs)
        # v_embs = self.img_attn(self.id_embs)
        # self.img_embedding.weight.data[1:].copy_(v_embs)

        # multimodal feature embeddings of all items in a seq, and adapt by MoE layers
        id_seq = self.moe_0(self.id_embedding(item_seq))
        t_seq = self.moe_1(self.desc_embedding(item_seq))
        v_seq = self.moe_2(self.img_embedding(item_seq))
        if self.mt_flag:
            t_seq = self.MT(id_seq, t_seq)
            v_seq = self.MT(id_seq, v_seq)
            
        # triple modals sequence mixup    
        if self.sm_flag:
            id_seq, t_seq, v_seq =self.triple_seq_mixup(item_seq, id_seq, t_seq, v_seq)

        # transformer layers
        seq_output_id = self.forward(item_seq, id_seq, item_seq_len)
        seq_output_desc = self.forward(item_seq, t_seq, item_seq_len)
        seq_output_img = self.forward(item_seq, v_seq, item_seq_len)

        # multimodal feature projection
        # seq_output_id = self.id_proj(seq_output_id)
        # seq_output_desc = self.text_proj(seq_output_desc)
        # seq_output_img = self.image_proj(seq_output_img)

        seq_output_id = F.normalize(seq_output_id, dim=1)
        seq_output_desc = F.normalize(seq_output_desc, dim=1)
        seq_output_img = F.normalize(seq_output_img, dim=1)

        # remove sequences with the same next item
        same_pos_id = (pos_id.unsqueeze(1) == pos_id.unsqueeze(0)) # diagonal true others false B, B
        same_pos_id = torch.logical_xor(same_pos_id, torch.eye(pos_id.shape[0], dtype=torch.bool, device=pos_id.device)) # every thing is false

        # positive item embedding after MoE layers
        pos_item_emb_id = self.moe_0(self.id_embedding.weight)[pos_id, :]
        pos_item_emb_desc = self.moe_1(self.desc_embedding.weight)[pos_id, :]
        pos_item_emb_img = self.moe_2(self.img_embedding.weight)[pos_id, :]

        # --- Compute Logits ---
        id_logits = torch.matmul(seq_output_id, self.moe_0(self.id_embedding.weight).T)
        t_logits = torch.matmul(seq_output_desc, self.moe_1(self.desc_embedding.weight).T)
        v_logits = torch.matmul(seq_output_img, self.moe_2(self.img_embedding.weight).T)

        # Embeddings of all items for prediction
        # 1. Next item prediction loss
        if self.fuse_flag :
            nip_loss = self.nip_lambda * (
                self.next_item_pred_task_fuse(seq_output_id, same_pos_id, pos_item_emb_id, seq_output_desc, seq_output_img) +
                self.next_item_pred_task_fuse(seq_output_desc, same_pos_id, pos_item_emb_desc, seq_output_id, seq_output_img) + 
                self.next_item_pred_task_fuse(seq_output_img, same_pos_id, pos_item_emb_img, seq_output_desc, seq_output_desc)
            )
        else:
            nip_loss = self.nip_lambda * (
                self.next_item_pred_task(seq_output_id, same_pos_id, pos_item_emb_id) +
                self.next_item_pred_task(seq_output_desc, same_pos_id, pos_item_emb_desc) + 
                self.next_item_pred_task(seq_output_img, same_pos_id, pos_item_emb_img)
            )
    
        # 2. KL loss (Mutual)
        if self.auxiliary_flag:
            ml_loss = self.ml_lambda * (
                self.mutual_learning_task_auxiliary(id_logits, (t_logits + v_logits)/2, self.tau) + 
                self.mutual_learning_task_auxiliary(t_logits, id_logits, self.tau) + 
                self.mutual_learning_task_auxiliary(v_logits, id_logits, self.tau)
            )
        else:
            ml_loss = self.ml_lambda * (
                self.mutual_learing_task(id_logits, (t_logits + v_logits)/2, self.tau) + 
                self.mutual_learing_task(t_logits, id_logits, self.tau) + 
                self.mutual_learing_task(v_logits, id_logits, self.tau)
            )
        # 3. CMCL Loss (Contrastive)
        if self.alpha_flag:
            cmcl_loss = self.cmcl_lambda * (
            self.modality_contrastive_task_alpha(seq_output_desc, seq_output_id, same_pos_id) +
            self.modality_contrastive_task_alpha(seq_output_img, seq_output_id, same_pos_id) +
            self.modality_contrastive_task_alpha(seq_output_desc, seq_output_img, same_pos_id)
        )
        else:
            cmcl_loss = self.cmcl_lambda * (
                self.modality_contrastive_task(seq_output_desc, seq_output_id, same_pos_id) +
                self.modality_contrastive_task(seq_output_img, seq_output_id, same_pos_id) +
                self.modality_contrastive_task(seq_output_desc, seq_output_img, same_pos_id)
            )

        # 4. Auxiliary Norm Loss

        norm_loss =self.norm_lambda * (
            self.uniformity_loss(seq_output_desc) +
            self.uniformity_loss(seq_output_id) +
            self.uniformity_loss(seq_output_img) 
        )
        


        total_loss = nip_loss + ml_loss + cmcl_loss + norm_loss

        self.loss_dict = {
            "nip_loss": nip_loss.detach(),
            "ml_loss": ml_loss.detach(),
            "cmcl_loss": cmcl_loss.detach(),
            "norm_loss": norm_loss.detach()
        }
        # print("nip_loss:", nip_loss.shape)
        # print("ml_loss:", ml_loss.shape)
        # print("cmcl_loss:", cmcl_loss.shape)
        # print("norm_loss:", norm_loss.shape)
        return total_loss

    def get_weighted_score(self, seq_output_id, seq_output_desc, seq_output_img, id_embs, desc_embs, img_embs):
        # 1. 拼接三个模态的序列表示
        combined_features = torch.cat([seq_output_id, seq_output_desc, seq_output_img], dim=-1) # [B, H*3]
        
        # 2. 计算动态权重 (alpha, beta, gamma)
        weights = self.confidence_gate(combined_features) # [B, 3]
        alpha = weights[:, 0].unsqueeze(1)
        beta = weights[:, 1].unsqueeze(1)
        gamma = weights[:, 2].unsqueeze(1)
        
        # 3. 分别计算各模态的原始分数 (假设进行全量物品内积)
        score_id = torch.matmul(seq_output_id, id_embs.transpose(0, 1))
        score_desc = torch.matmul(seq_output_desc, desc_embs.transpose(0, 1))
        score_img = torch.matmul(seq_output_img, img_embs.transpose(0, 1))
        
        # 4. 加权求和得到最终分数
        final_score = alpha * score_id + beta * score_desc + gamma * score_img
        return final_score

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]

        # text and image encoders
        id_embs = self.id_attn(self.id_embs)
        self.id_embedding.weight.data[1:].copy_(id_embs)
        t_embs = self.desc_attn(self.t_embs)
        self.desc_embedding.weight.data[1:].copy_(t_embs)
        v_embs = self.img_attn(self.v_embs)  
        self.img_embedding.weight.data[1:].copy_(v_embs)
        
        id_embs = self.moe_0(self.id_embedding.weight)
        t_embs = self.moe_1(self.desc_embedding.weight)
        v_embs = self.moe_2(self.img_embedding.weight)

        # multimodal feature embeddings of all items in a seq, and adapt by MoE layers
        id_seq = self.moe_0(self.id_embedding(item_seq))
        t_seq = self.moe_1(self.desc_embedding(item_seq))
        v_seq = self.moe_2(self.img_embedding(item_seq))
        if self.mt_flag:
            t_seq = self.MT(id_seq, t_seq)
            v_seq = self.MT(id_seq, v_seq)
        # # triple modals sequence mixup    
        # if self.sm_flag:
        #     id_seq, t_seq, v_seq =self.triple_seq_mixup(item_seq, id_seq, t_seq, v_seq)
        # transformer layers
        seq_output_id = self.forward(item_seq, id_seq, item_seq_len)
        seq_output_desc = self.forward(item_seq, t_seq, item_seq_len)
        seq_output_img = self.forward(item_seq, v_seq, item_seq_len)
        
        # compute the prediction score
        seq_output_id = F.normalize(seq_output_id, dim=-1)
        id_embs = F.normalize(id_embs, dim=-1)
        seq_output_desc = F.normalize(seq_output_desc, dim=-1)
        t_embs = F.normalize(t_embs, dim=-1)
        seq_output_img = F.normalize(seq_output_img, dim=-1)
        v_embs = F.normalize(v_embs, dim=-1)

        if self.weighted_score_flag:
            scores = self.get_weighted_score(seq_output_id, seq_output_desc, seq_output_img, id_embs, t_embs, v_embs) 
        else:
            scores = torch.matmul(seq_output_id, id_embs.transpose(0, 1)) + torch.matmul(seq_output_desc, t_embs.transpose(0, 1)) + torch.matmul(seq_output_img, v_embs.transpose(0, 1))
        return scores

