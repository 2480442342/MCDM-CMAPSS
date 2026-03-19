import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# --- 基础组件 ---
def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2: embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        return self.mlp(t_freq)

class DiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, cond_dim, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(hidden_size, mlp_hidden_dim), nn.GELU(), nn.Linear(mlp_hidden_dim, hidden_size))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 6 * hidden_size, bias=True))
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x_norm = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + gate_msa.unsqueeze(1) * attn_out
        x_norm = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(x_norm)
        return x

class FinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels, cond_dim):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 2 * hidden_size, bias=True))
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)

# --- 上下采样 (针对 Length 维度) ---
class Downsample(nn.Module):
    def __init__(self, dim, dim_out):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim_out, kernel_size=3, stride=2, padding=1)
    def forward(self, x): # (B, L, C)
        x = x.transpose(1, 2) # -> (B, C, L)
        x = self.conv(x)
        return x.transpose(1, 2)

class Upsample(nn.Module):
    def __init__(self, dim, dim_out):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv = nn.Conv1d(dim, dim_out, kernel_size=3, padding=1)
    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.up(x)
        x = self.conv(x)
        return x.transpose(1, 2)

# --- 主网络 ---
class U_DiT(nn.Module):
    def __init__(self, dim=32, dim_mults=(1, 2, 4), channels=21, feature_dim=None, num_classes=4, cond_drop_prob=0.1):
        super().__init__()
        self.cond_drop_prob = cond_drop_prob
        self.channels = channels
        
        # Embeddings
        self.x_embedder = nn.Linear(channels, dim)
        self.t_embedder = TimestepEmbedder(dim)
        self.y_embedder = nn.Linear(num_classes, dim) # Condition embedding
        
        # U-Net Structure
        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        dims = [dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))
        
        # Encoder
        for dim_in, dim_out in in_out:
            self.downs.append(nn.ModuleList([
                DiTBlock(dim_in, 4, dim), DiTBlock(dim_in, 4, dim), Downsample(dim_in, dim_out)
            ]))
            
        mid_dim = dims[-1]
        self.mid_block1 = DiTBlock(mid_dim, 8, dim)
        self.mid_block2 = DiTBlock(mid_dim, 8, dim)
        
        # Decoder
        for dim_in, dim_out in reversed(in_out):
            self.ups.append(nn.ModuleList([
                nn.Linear(dim_out + dim_in, dim_out), # Skip connection fuse
                DiTBlock(dim_out, 4, dim), DiTBlock(dim_out, 4, dim), Upsample(dim_out, dim_in)
            ]))
            
        self.final_layer = FinalLayer(dim, channels, dim)

    def forward(self, x, t, labels):
        # x: (Batch, Channels, Length) or (Batch, Length, Channels)
        # 强制转换为 (Batch, Length, Channels) 供 Transformer 处理
        if x.shape[1] == self.channels: 
            x = x.transpose(1, 2)
        
        original_length = x.shape[1] # 记录原始长度 (e.g., 30)
        
        if labels.ndim == 3:
            # 取最后一个时间步作为该窗口的条件 (Context)
            # 或者取平均: labels = labels.mean(dim=1)
            labels = labels[:, -1, :]

        # 1. Embeddings
        x = self.x_embedder(x) # (B, L, Dim)
        t_emb = self.t_embedder(t)
        y_emb = self.y_embedder(labels)
        
        # Condition Fusion (简单相加或 concat)
        c = t_emb + y_emb 
        
        # [SHAPE MONITOR]
        # if torch.rand(1).item() < 0.01: print(f"[SHAPE MONITOR] UDiT Internal: x={x.shape}, c={c.shape}")

        h_skips = []
        
        # 2. Down
        for block1, block2, down in self.downs:
            x = block1(x, c); x = block2(x, c)
            h_skips.append(x)
            x = down(x)
            
        # 3. Mid
        x = self.mid_block1(x, c)
        x = self.mid_block2(x, c)
        
        # 4. Up
        for fuse, block1, block2, up in self.ups:
            h = h_skips.pop()
            # 长度对齐: 如果 Up 后的 x 和 Skip 的 h 长度不一致 (因为奇数下采样)
            if x.shape[1] != h.shape[1]:
                x = x.transpose(1, 2)
                x = F.interpolate(x, size=h.shape[1], mode='nearest')
                x = x.transpose(1, 2)
            
            x = torch.cat([x, h], dim=-1)
            x = fuse(x)
            x = block1(x, c); x = block2(x, c)
            x = up(x)
            
        # 5. Final Output Alignment
        # 强制恢复到 original_length (解决 30 -> 32 问题)
        if x.shape[1] != original_length:
            x = x.transpose(1, 2)
            x = F.interpolate(x, size=original_length, mode='linear', align_corners=False)
            x = x.transpose(1, 2)
            
        x = self.final_layer(x, c)
        
        # 返回 (Batch, Channels, Length) 以匹配 Diffusion Loss 计算
        return x.transpose(1, 2)