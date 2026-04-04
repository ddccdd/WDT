import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    def __init__(self, num_feat, squeeze_factor=16):
        super().__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_feat, num_feat // squeeze_factor, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_feat // squeeze_factor, num_feat, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.attention(x)


class CAB(nn.Module):
    def __init__(self, num_feat, compress_ratio=4, squeeze_factor=16):
        super().__init__()
        self.cab = nn.Sequential(
            nn.Conv2d(num_feat, num_feat // compress_ratio, 3, 1, 1),
            nn.GELU(),
            nn.Conv2d(num_feat // compress_ratio, num_feat, 3, 1, 1),
            ChannelAttention(num_feat, squeeze_factor)
        )

    def forward(self, x):
        return self.cab(x)


class SS2D(nn.Module):
    def __init__(self, d_model, d_conv=3, expand=2., dropout=0.):
        super().__init__()
        self.d_model = d_model
        self.d_inner = int(expand * d_model)

        # 双向扫描机制
        self.proj = nn.Sequential(
            nn.Conv2d(d_model, self.d_inner, 1),
            nn.GELU()
        )
        self.conv = nn.Conv2d(self.d_inner, self.d_inner, d_conv, 1, (d_conv - 1) // 2, groups=self.d_inner)
        self.attn = nn.Conv2d(self.d_inner, d_model, 1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        shortcut = x
        x = self.proj(x)
        x = self.conv(x) + x  # 残差连接
        x = self.attn(x)
        return shortcut + self.dropout(x)


class VSSBlock(nn.Module):
    def __init__(self, hidden_dim, drop_path=0.):
        super().__init__()
        self.ss2d = SS2D(hidden_dim)
        self.cab = CAB(hidden_dim)
        self.norm = nn.BatchNorm2d(hidden_dim)
        self.drop_path = nn.Dropout(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):
        # 空间扫描分支
        x = x + self.drop_path(self.ss2d(self.norm(x)))
        # 卷积注意力分支
        x = x + self.cab(x)
        return x


class MambaIR(nn.Module):
    def __init__(self, in_chans=3, embed_dim=64, num_blocks=8):
        super().__init__()
        # 初始卷积
        self.head = nn.Conv2d(in_chans, embed_dim, 3, 1, 1)

        # 主干网络
        self.body = nn.Sequential(*[
            VSSBlock(embed_dim) for _ in range(num_blocks)
        ])

        # 重建层
        self.tail = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, 3, 1, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(embed_dim, in_chans, 3, 1, 1)
        )

        # 初始化权重
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        shortcut = x
        x = self.head(x)
        x = self.body(x) + x  # 局部残差
        x = self.tail(x)
        return x + shortcut  # 全局残差


