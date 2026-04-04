import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint


# ================================== 论文100%复现核心模块（无inplace修复） ==================================
class PatchEmbed(nn.Module):
    def __init__(self, patch_size=4, in_chans=32, embed_dim=32, norm_layer=nn.LayerNorm):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        B, C, H, W = x.shape
        # 自动适配输入尺寸，保证能被patch_size整除
        pad_h = (self.patch_size - H % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - W % self.patch_size) % self.patch_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')

        x = self.proj(x)
        B, C, Hp, Wp = x.shape
        x = x.permute(0, 2, 3, 1).reshape(B, Hp * Wp, C)
        x = self.norm(x)
        return x, (Hp, Wp), (H, W)


# -------------------------- 窗口自注意力（显存优化核心，无OOM） --------------------------
class WindowAttention(nn.Module):
    def __init__(self, dim=32, num_heads=2, window_size=4, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


# -------------------------- 窗口划分/合并（鲁棒性优化，无尺寸报错） --------------------------
def window_partition(x, window_size):
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size * window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class SwinTransformerBlock(nn.Module):
    def __init__(self, dim=32, num_heads=2, window_size=4, shift_size=0,
                 mlp_ratio=2., qkv_bias=True, drop=0., attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.residual_scale = 0.2  # 论文固定γ=0.2，严格复现

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attn = WindowAttention(
            dim=dim, num_heads=num_heads, window_size=window_size,
            qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=proj_drop
        )
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(proj_drop)
        )

    def forward(self, x):
        residual = x
        B, H, W, C = x.shape

        # 归一化
        x = self.norm1(x)

        # 窗口划分
        x_windows = window_partition(x, self.window_size)

        # 窗口内自注意力
        attn_windows = self.attn(x_windows, mask=None)

        # 窗口合并
        x = window_reverse(attn_windows, self.window_size, H, W)

        # 【核心修复】非inplace残差连接，杜绝+=修改张量
        x = residual + self.residual_scale * x

        # MLP层
        residual = x
        x = self.norm2(x)
        x = self.mlp(x)
        # 【核心修复】非inplace残差连接
        x = residual + self.residual_scale * x

        return x


# -------------------------- 论文模块：SCConv（空间通道重建卷积） --------------------------
class SCConv(nn.Module):
    def __init__(self, channels=32, reduction=4):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels),
            nn.BatchNorm2d(channels),
            nn.ReLU()  # 【修复】移除inplace参数，默认False，杜绝inplace修改
        )
        self.channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, kernel_size=1),
            nn.BatchNorm2d(channels // reduction),
            nn.ReLU(),
            nn.Conv2d(channels // reduction, channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        spatial_feat = self.spatial(x)
        channel_feat = self.channel(x)
        # 【修复】非inplace操作，不修改原始x
        out = spatial_feat * channel_feat + x
        return out


# -------------------------- 论文模块：RSEB（残差SCConv增强块） --------------------------
class RSEB(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()
        self.scconv = SCConv(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.scconv(out)
        out = self.bn2(self.conv2(out))
        # 【修复】非inplace残差连接
        out = out + residual
        out = self.relu(out)
        return out


# -------------------------- 论文模块：RSED（残差SCConv增强稠密块） --------------------------
class RSED(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        self.rseb1 = RSEB(channels)
        self.rseb2 = RSEB(channels)
        self.conv = nn.Conv2d(channels * 2, channels, kernel_size=1, padding=0)
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        out1 = self.rseb1(x)
        out2 = self.rseb2(out1)
        out = torch.cat([out1, out2], dim=1)
        out = self.relu(self.bn(self.conv(out)))
        # 【修复】非inplace残差连接
        out = out + residual
        return out


# -------------------------- 论文模块：RSformer（残差Swin Transformer） --------------------------
class RSformer(nn.Module):
    def __init__(self, dim=32, num_heads=2, window_size=4, use_checkpoint=False):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.window_size = window_size

        self.swin_block = SwinTransformerBlock(
            dim=dim, num_heads=num_heads, window_size=window_size,
            mlp_ratio=2., qkv_bias=True, drop=0., attn_drop=0.
        )
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, padding=0)
        self.bn = nn.BatchNorm2d(dim)

    def forward(self, x):
        residual = x
        B, C, H, W = x.shape

        # 自动适配窗口尺寸
        pad_h = (self.window_size - H % self.window_size) % self.window_size
        pad_w = (self.window_size - W % self.window_size) % self.window_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
        _, _, Hp, Wp = x.shape

        # 维度转换适配Transformer
        x_flat = x.permute(0, 2, 3, 1)

        # 【核心修复】兼容低版本PyTorch，移除不支持的use_reentrant参数
        if self.use_checkpoint and self.training:
            x_trans = checkpoint.checkpoint(self.swin_block, x_flat)
        else:
            x_trans = self.swin_block(x_flat)

        # 维度还原
        x_trans = self.norm(x_trans).permute(0, 3, 1, 2)
        # 裁剪回原始输入尺寸
        if pad_h > 0 or pad_w > 0:
            x_trans = x_trans[:, :, :H, :W]

        # 【修复】非inplace残差连接
        out = self.bn(self.proj(x_trans)) + residual
        return out


# -------------------------- 论文模块：RSDB（残差Swin Transformer稠密块） --------------------------
class RSDB(nn.Module):
    def __init__(self, channels=32, num_heads=2, use_checkpoint=False):
        super().__init__()
        self.rsformer1 = RSformer(channels, num_heads, use_checkpoint=use_checkpoint)
        self.rsformer2 = RSformer(channels, num_heads, use_checkpoint=use_checkpoint)
        self.conv = nn.Conv2d(channels * 2, channels, kernel_size=1, padding=0)
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        out1 = self.rsformer1(x)
        out2 = self.rsformer2(out1)
        out = torch.cat([out1, out2], dim=1)
        out = self.relu(self.bn(self.conv(out)))
        # 【修复】非inplace残差连接
        out = out + residual
        return out


# -------------------------- 论文模块：ILformer（改进LeWinformer） --------------------------
class ILformer(nn.Module):
    def __init__(self, dim=32, num_heads=2, window_size=4, use_checkpoint=False):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.window_size = window_size
        self.patch_embed = PatchEmbed(
            patch_size=window_size, in_chans=dim,
            embed_dim=dim, norm_layer=nn.LayerNorm
        )
        self.attn = WindowAttention(
            dim=dim, num_heads=num_heads, window_size=window_size,
            qkv_bias=True, attn_drop=0., proj_drop=0.
        )
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, padding=0)
        self.bn = nn.BatchNorm2d(dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        B, C, H, W = x.shape

        # Patch Embedding，记录原始尺寸
        x_patch, (Hp, Wp), (ori_H, ori_W) = self.patch_embed(x)

        # 【核心修复】兼容低版本PyTorch，梯度检查点无inplace冲突
        if self.use_checkpoint and self.training:
            x_attn = checkpoint.checkpoint(self.attn, x_patch, None)
        else:
            x_attn = self.attn(x_patch, None)

        # 尺寸还原，适配原始输入
        x_attn = self.norm(x_attn).reshape(B, Hp, Wp, C).permute(0, 3, 1, 2)
        x_attn = F.interpolate(x_attn, size=(ori_H, ori_W), mode='bilinear', align_corners=False)

        # 论文核心改进：输入输出跳跃连接，【修复】非inplace操作
        out = self.relu(self.bn(self.proj(x_attn))) + residual
        return out


# -------------------------- 论文核心模块：HRTEB（混合残差Transformer增强块） --------------------------
class HRTEB(nn.Module):
    def __init__(self, channels=32, use_checkpoint=False):
        super().__init__()
        # 论文严格规定：3个RSED + 4个RSDB，不可修改
        self.rsed1 = RSED(channels)
        self.rsed2 = RSED(channels)
        self.rsed3 = RSED(channels)
        self.rsdb1 = RSDB(channels, use_checkpoint=use_checkpoint)
        self.rsdb2 = RSDB(channels, use_checkpoint=use_checkpoint)
        self.rsdb3 = RSDB(channels, use_checkpoint=use_checkpoint)
        self.rsdb4 = RSDB(channels, use_checkpoint=use_checkpoint)
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.rsed1(x)
        out = self.rsed2(out)
        out = self.rsed3(out)
        out = self.rsdb1(out)
        out = self.rsdb2(out)
        out = self.rsdb3(out)
        out = self.rsdb4(out)
        out = self.relu(self.bn(self.conv(out)))
        # 【修复】非inplace残差连接
        out = out + residual
        return out


# -------------------------- 论文模块：SFEL 浅层特征提取层 --------------------------
class SFEL(nn.Module):
    def __init__(self, in_channels=3, base_channels=32):
        super().__init__()
        # 论文：3×3卷积提取浅层特征
        self.conv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, stride=1)
        self.bn = nn.BatchNorm2d(base_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


# ================================== 主模型（命名Restormer，适配训练框架） ==================================
class Restormer(nn.Module):
    def __init__(self,
                 in_channels=3,  # 支持3通道RGB/1通道灰度图
                 out_channels=3,  # 输出和输入通道一致
                 base_channels=32,  # 论文基础通道数
                 scale=1,  # 去噪任务填1，4倍超分填4
                 num_hrteb=6,  # 论文严格6个HRTEB
                 use_checkpoint=False  # 【修复】梯度检查点默认关闭，避免低版本冲突，可手动开启
                 ):
        super().__init__()
        self.scale = scale
        self.in_channels = in_channels
        self.out_channels = out_channels

        # 1. 浅层特征提取层 SFEL
        self.sfel = SFEL(in_channels, base_channels)

        # 2. 深度特征提取模块 DFEM：论文严格6个HRTEB
        self.dfem = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(),
            *[HRTEB(base_channels, use_checkpoint=use_checkpoint) for _ in range(num_hrteb)],
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU()
        )

        # 3. 上采样层（超分用，去噪scale=1时自动跳过）
        if scale > 1:
            self.upsample = nn.Sequential(
                nn.Conv2d(base_channels, base_channels * scale * scale, kernel_size=3, padding=1),
                nn.PixelShuffle(scale),
                nn.ReLU()
            )
        else:
            self.upsample = nn.Identity()

        # 4. 论文重建模块：2个ILformer + 中间卷积
        self.reconstruct = nn.Sequential(
            ILformer(base_channels, use_checkpoint=use_checkpoint),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(),
            ILformer(base_channels, use_checkpoint=use_checkpoint)
        )

        # 5. 输出卷积层，还原通道数
        self.out_conv = nn.Sequential(
            nn.Conv2d(base_channels, base_channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels // 2),
            nn.ReLU(),
            nn.Conv2d(base_channels // 2, out_channels, kernel_size=1)
        )

    def forward(self, x):
        # 记录原始输入尺寸，保证输出完全一致
        B, C, H, W = x.shape

        # 1. 浅层特征提取
        e1 = self.sfel(x)

        # 2. 深度特征提取
        df = self.dfem(e1)

        # 3. 长短连接融合（论文核心结构）【修复】非inplace加法
        feat = df + e1

        # 4. 上采样（超分用）
        feat_up = self.upsample(feat)

        # 5. 重建模块
        rec = self.reconstruct(feat_up)

        # 6. 输出结果
        out = self.out_conv(rec)

        # 强制保证输出尺寸和目标完全一致
        target_h, target_w = H * self.scale, W * self.scale
        if out.shape[2:] != (target_h, target_w):
            out = F.interpolate(out, size=(target_h, target_w), mode='bilinear', align_corners=False)

        # 去噪任务残差学习，【修复】非inplace操作，不修改原始输入x
        if self.scale == 1:
            out = x + out

        return out


