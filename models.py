import torch
from torch import nn
from einops import rearrange
import torch.nn.functional as F
import numpy as np


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


class AttentionPool(nn.Module):
    def __init__(self, feat_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 2),
            nn.Tanh(),
            nn.Linear(feat_dim // 2, 1)
        )

    def forward(self, x):
        attn_weights = torch.softmax(self.attention(x), dim=1)
        context_vector = torch.sum(attn_weights * x, dim=1)
        return context_vector


class EEGAugmentor:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, x):
        if torch.rand(1) < self.p:
            x = self.add_noise(x)
            x = self.random_scale(x)
            x = self.time_warp(x)
            x = self.channel_dropout(x)
        return x

    @staticmethod
    def add_noise(x, std=0.05):
        return x + torch.randn_like(x) * std

    @staticmethod
    def random_scale(x, scale_range=(0.8, 1.2)):
        scale = torch.empty(x.size(0), device=x.device).uniform_(*scale_range)
        return x * scale.view(-1, 1, 1).to(x.device)

    @staticmethod
    def time_warp(x, warp_factor=0.1):
        b, c, t = x.shape
        if t <= 1: return x
        warp_points = max(1, min(int(t * warp_factor), t - 1))
        start = torch.randint(0, t - warp_points + 1, (1,)).item()
        end = start + warp_points
        speed_val = torch.empty(1).uniform_(0.9, 1.1).item()
        segment_to_warp = x[:, :, start:end]
        new_length = max(1, int(segment_to_warp.shape[2] * speed_val))
        if segment_to_warp.shape[2] > 0:
            x_warp = F.interpolate(segment_to_warp, size=new_length, mode='linear', align_corners=False)
        else:
            x_warp = segment_to_warp
        if start == 0:
            return torch.cat([x_warp, x[:, :, end:]], dim=2) if end != t else x_warp
        elif end == t:
            return torch.cat([x[:, :, :start], x_warp], dim=2)
        else:
            return torch.cat([x[:, :, :start], x_warp, x[:, :, end:]], dim=2)

    @staticmethod
    def channel_dropout(x, p=0.1):
        if p <= 0: return x
        mask = torch.rand(x.size(0), x.size(1), 1) > p
        return x * mask.to(x.device)


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm1d(out_channels), nn.GELU()
        )
        self.shortcut = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        return self.conv(x) + self.shortcut(x)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        pe = self.pe[:x.size(1), :]
        return x + pe.unsqueeze(0)


class GraphChannelAttention(nn.Module):
    def __init__(self, in_channels, num_channels=64, num_heads=8):
        super().__init__()
        self.adj_mask = nn.Parameter(torch.randn(num_channels, num_channels))
        
        self.num_heads = num_heads
        self.head_dim = in_channels // num_heads
        assert self.head_dim * num_heads == in_channels, "in_channels must be divisible by num_heads"

        self.query = nn.Conv1d(in_channels, in_channels, 1)
        self.key = nn.Conv1d(in_channels, in_channels, 1)
        self.value = nn.Conv1d(in_channels, in_channels, 1)
        self.proj = nn.Conv1d(in_channels, in_channels, 1)

    def forward(self, x):
        b, c, t = x.shape
        q = self.query(x).view(b, self.num_heads, self.head_dim, t) 
        k = self.key(x).view(b, self.num_heads, self.head_dim, t)   
        v = self.value(x).view(b, self.num_heads, self.head_dim, t) # [B, H, C_head, T]
        scores = torch.matmul(q, k.transpose(-2, -1)) / (t ** 0.5) # -> [B, H, C_head, C_head]
        mask_per_head = []
        for i in range(self.num_heads):
            start, end = i * self.head_dim, (i + 1) * self.head_dim
            mask_per_head.append(self.adj_mask[start:end, start:end])
        head_specific_mask = torch.stack(mask_per_head, dim=0) # -> [H, C_head, C_head]
        scores = scores + head_specific_mask.unsqueeze(0)

        attn = F.softmax(scores, dim=-1)
        context = torch.matmul(attn, v)

        context = context.contiguous().view(b, c, t) # -> [B, C, T]
        return self.proj(context)


class DomainAttentionHead(nn.Module):
    def __init__(self, feat_dim, num_channels=64):
        super().__init__()
        self.attention_generator = nn.Sequential(
            nn.Conv1d(feat_dim, feat_dim // 2, kernel_size=1, bias=False),
            nn.BatchNorm1d(feat_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv1d(feat_dim // 2, 2, kernel_size=1, bias=False) # domain和task
        )

    def forward(self, x):
        channel_descriptors = x.mean(dim=2, keepdim=True) 

        attention_logits = self.attention_generator(channel_descriptors) 
        
        attention_scores = torch.sigmoid(attention_logits) 

        domain_attention = attention_scores[:, 0, :].squeeze(-1) 
        task_attention = attention_scores[:, 1, :].squeeze(-1)   

        return domain_attention, task_attention


class FrequencyFeatureExtractor(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv_freq = nn.Sequential(
            nn.Conv1d(in_channels * 2, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels), nn.GELU()
        )
    def forward(self, x):
        x_freq = torch.fft.rfft(x, dim=2)
        x_freq_combined = torch.cat([x_freq.real, x_freq.imag], dim=1)
        return self.conv_freq(x_freq_combined)


class FeatureAlignmentModule(nn.Module):
    def __init__(self, feat_dim):
        super().__init__()
        self.feat_dim = feat_dim 
        self.instance_norm = nn.InstanceNorm1d(feat_dim, affine=True)
        self.domain_specific_affine = nn.ModuleDict({
            'source': nn.Sequential(nn.Linear(feat_dim, feat_dim), nn.Sigmoid()),
            'target': nn.Sequential(nn.Linear(feat_dim, feat_dim), nn.Sigmoid())
        })
    def forward(self, x, domain='source'):
        x_norm = self.instance_norm(x)
        x_reshaped = x_norm.transpose(1, 2).reshape(-1, self.feat_dim)
        x_aligned = self.domain_specific_affine[domain](x_reshaped)
        return x_aligned.view(x_norm.size(0), -1, self.feat_dim).transpose(1, 2)


class EnhancedSSLEncoder(nn.Module):
    def __init__(self, in_channels=64, feat_dim=128, dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.feat_dim = feat_dim
        self.conv_block = nn.ModuleList([
            ResBlock(in_channels, 128),
            ResBlock(128, 256),
            ResBlock(256, feat_dim)
        ])
        self.freq_extractor = FrequencyFeatureExtractor(in_channels, feat_dim)
        
        self.channel_attn = GraphChannelAttention(feat_dim, num_channels=feat_dim)

        self.pos_encoder = PositionalEncoding(feat_dim, max_len=512)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=feat_dim, nhead=8, dim_feedforward=dim_feedforward,
                                       dropout=dropout, batch_first=True), num_layers=3)
        self.fusion = nn.Sequential(
            nn.Conv1d(feat_dim * 2, feat_dim, kernel_size=1),
            nn.BatchNorm1d(feat_dim), nn.GELU()
        )
        self.feature_alignment = FeatureAlignmentModule(feat_dim)

    def forward(self, x, domain='source'):
        time_features = x
        for block in self.conv_block:
            time_features = block(time_features)
        
        time_features = self.channel_attn(time_features)
        
        freq_features = self.freq_extractor(x)
        if time_features.shape[2] != freq_features.shape[2]:
            freq_features = F.interpolate(freq_features, size=time_features.shape[2], mode='linear', align_corners=False)

        fused_features = self.fusion(torch.cat([time_features, freq_features], dim=1))
        aligned_features = self.feature_alignment(fused_features, domain)
        
        transformer_input = rearrange(aligned_features, 'b c t -> b t c')
        transformer_input = self.pos_encoder(transformer_input)
        transformer_output = self.transformer(transformer_input)
        
        return transformer_output, aligned_features


class SSLDecoder(nn.Module):
    def __init__(self, feat_dim=128, out_channels=64):
        super().__init__()
        self.recon = nn.Sequential(
            nn.ConvTranspose1d(feat_dim, 128, 5, stride=2),
            nn.BatchNorm1d(128), nn.GELU(),
            nn.ConvTranspose1d(128, out_channels, 7)
        )
    def forward(self, x, original_t=None):
        if x.size(1) > x.size(2):
            x = x.transpose(1, 2)
        x_recon = self.recon(x)
        if original_t is not None and x_recon.shape[2] != original_t:
            x_recon = F.interpolate(x_recon, size=original_t, mode='linear', align_corners=False)
        return x_recon


def gaussian_kernel(source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    n_samples = int(source.size(0)) + int(target.size(0))
    total = torch.cat([source, target], dim=0)
    total0 = total.unsqueeze(0).expand(n_samples, n_samples, total.size(1))
    total1 = total.unsqueeze(1).expand(n_samples, n_samples, total.size(1))
    L2_distance = ((total0 - total1) ** 2).sum(2)
    if fix_sigma:
        bandwidth = fix_sigma
    else:
        bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)
    bandwidth /= kernel_mul ** (kernel_num // 2)
    bandwidth_list = [bandwidth * (kernel_mul ** i) for i in range(kernel_num)]
    kernel_val = [torch.exp(-L2_distance / band) for band in bandwidth_list]
    return sum(kernel_val) / len(kernel_val)


def multi_scale_mmd_loss(source_features, target_features, kernel_multipliers=[0.5, 1.0, 2.0, 5.0, 10.0]):
    batch_size = source_features.size(0)
    total_mmd = 0
    for kernel_mul in kernel_multipliers:
        kernels = gaussian_kernel(source_features, target_features, kernel_mul=kernel_mul, kernel_num=1)
        XX, YY = kernels[:batch_size, :batch_size], kernels[batch_size:, batch_size:]
        XY, YX = kernels[:batch_size, batch_size:], kernels[batch_size:, :batch_size]
        loss = torch.mean(XX + YY - XY - YX)
        total_mmd += loss
    return total_mmd / len(kernel_multipliers)


class EEGDualNetDA(nn.Module):
    def __init__(self, num_subjects=64, total_epochs_for_alpha=100, feat_dim=128):
        super().__init__()
        self.feat_dim = feat_dim
        self.encoder = EnhancedSSLEncoder(feat_dim=feat_dim)
        self.decoder = SSLDecoder(feat_dim=feat_dim)
        self.attention_pool = AttentionPool(feat_dim)

        self.domain_attention_head = DomainAttentionHead(feat_dim, num_channels=feat_dim)

        self.classifier = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(feat_dim, 64), nn.BatchNorm1d(64),
            nn.GELU(), nn.Dropout(0.3), nn.Linear(64, 2)
        )
        self.domain_clf = nn.Sequential(
            nn.Linear(feat_dim, 128), nn.BatchNorm1d(128), nn.GELU(),
            nn.Dropout(0.3), nn.Linear(128, 1)
        )
        self.grl = GradientReversal.apply
        self.alpha_schedule_values = torch.linspace(0, 1, total_epochs_for_alpha)

    def get_alpha(self, epoch):
        if epoch < len(self.alpha_schedule_values):
            return self.alpha_schedule_values[epoch]
        return self.alpha_schedule_values[-1]

    def forward(self, x_source, mode='train', epoch=None, x_target_unlabeled=None):
        original_t_source = x_source.shape[2]
        
        features_source_time_series, aligned_features_source = self.encoder(x_source, domain='source')
        
        if mode == 'pretrain':
            return self.decoder(features_source_time_series.transpose(1, 2), original_t=original_t_source)

        features_source_pooled = self.attention_pool(features_source_time_series)
        logits = self.classifier(features_source_pooled)

        if mode == 'finetune' or mode == 'test_time_augment':
            return logits

        elif mode == 'domain_adapt':
            alpha = self.get_alpha(epoch)
            
            domain_att_src, task_att_src = self.domain_attention_head(aligned_features_source)

            reversed_features_source = self.grl(features_source_pooled, alpha)
            domain_pred_source = self.domain_clf(reversed_features_source)
            
            if x_target_unlabeled is not None:
                features_target_time_series, aligned_features_target = self.encoder(x_target_unlabeled, domain='target')
                features_target_pooled = self.attention_pool(features_target_time_series)
                
                domain_att_tgt, task_att_tgt = self.domain_attention_head(aligned_features_target)
                
                reversed_features_target = self.grl(features_target_pooled, alpha)
                domain_pred_target = self.domain_clf(reversed_features_target)
                domain_pred = torch.cat((domain_pred_source, domain_pred_target), dim=0)

                avg_features_source = features_source_time_series.mean(dim=1)
                avg_features_target = features_target_time_series.mean(dim=1)
                mmd_calc_loss = multi_scale_mmd_loss(avg_features_source, avg_features_target)
                
                return logits, domain_pred, mmd_calc_loss, domain_att_src, domain_att_tgt
            
            else: 
                domain_pred = domain_pred_source
                mmd_calc_loss = torch.tensor(0.0, device=x_source.device)
                return logits, domain_pred, mmd_calc_loss, domain_att_src, None

        return logits