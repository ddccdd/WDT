import torch
import torch.nn as nn
import torch.nn.functional as F
from torchinfo import summary


class DAFM(nn.Module):
    def __init__(self, channels, num_heads):
        super(DAFM, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(1, num_heads, 1, 1))

        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=False)
        self.qkv_conv1 = nn.Conv2d(channels * 3, channels * 3, kernel_size=3, padding=1, groups=channels * 3, bias=False)
        self.qkv_conv2 = nn.Conv2d(channels * 3, channels * 3, kernel_size=5, padding=2, groups=channels * 3, bias=False)
        self.project_out = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        self.dks = DKSModule(channels, channels, kernel_sizes=(3, 5, 7, 9), dilations=(1, 1, 1, 1))

    def forward(self, x):
        b, c, h, w = x.shape

        dks_out = self.dks(x)

        qkv1 = self.qkv_conv1(self.qkv(x))
        qkv2 = self.qkv_conv2(self.qkv(x))
        q1, k1, v1 = qkv1.chunk(3, dim=1)
        q2, k2, v2 = qkv2.chunk(3, dim=1)

        q1 = q1.reshape(b, self.num_heads, -1, h * w)
        k1 = k1.reshape(b, self.num_heads, -1, h * w)
        v1 = v1.reshape(b, self.num_heads, -1, h * w)
        q2 = q2.reshape(b, self.num_heads, -1, h * w)
        k2 = k2.reshape(b, self.num_heads, -1, h * w)
        v2 = v2.reshape(b, self.num_heads, -1, h * w)

        q1, k1 = F.normalize(q1, dim=-1), F.normalize(k1, dim=-1)
        q2, k2 = F.normalize(q2, dim=-1), F.normalize(k2, dim=-1)

        attn1 = torch.softmax(torch.matmul(q1, k1.transpose(-2, -1).contiguous()) * self.temperature, dim=-1)
        attn2 = torch.softmax(torch.matmul(q2, k2.transpose(-2, -1).contiguous()) * self.temperature, dim=-1)

        out1 = torch.matmul(attn1, v1).reshape(b, -1, h, w)
        out2 = torch.matmul(attn2, v2).reshape(b, -1, h, w)

        dsa_out = self.project_out(out1 + out2)

        output = dsa_out * dks_out
        output = output + dks_out

        return output


class FFN(nn.Module):
    def __init__(self, channels, expansion_factor):
        super(FFN, self).__init__()

        hidden_channels = int(channels * expansion_factor)
        self.project_in = nn.Conv2d(channels, hidden_channels * 2, kernel_size=1, bias=False)
        self.conv = nn.Conv2d(hidden_channels * 2, hidden_channels * 2, kernel_size=3, padding=1,
                              groups=hidden_channels * 2, bias=False)
        self.project_out = nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=False)

    def forward(self, x):
        x1, x2 = self.conv(self.project_in(x)).chunk(2, dim=1)
        x = self.project_out(F.gelu(x1) * x2)
        return x


class WDTBlock(nn.Module):
    def __init__(self, channels, num_heads, expansion_factor):
        super(WDTBlock, self).__init__()

        self.norm1 = nn.LayerNorm(channels)
        self.attn = DAFM(channels, num_heads)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = FFN(channels, expansion_factor)

    def forward(self, x):
        b, c, h, w = x.shape
        x = x + self.attn(self.norm1(x.reshape(b, c, -1).transpose(-2, -1).contiguous()).transpose(-2, -1)
                          .contiguous().reshape(b, c, h, w))
        x = x + self.ffn(self.norm2(x.reshape(b, c, -1).transpose(-2, -1).contiguous()).transpose(-2, -1)
                         .contiguous().reshape(b, c, h, w))
        return x


class DownSample(nn.Module):
    def __init__(self, channels):
        super(DownSample, self).__init__()
        self.body = nn.Sequential(nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)


class UpSample(nn.Module):
    def __init__(self, channels):
        super(UpSample, self).__init__()
        self.body = nn.Sequential(nn.Conv2d(channels, channels * 2, kernel_size=3, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)


class WDT(nn.Module):
    def __init__(self, num_blocks=[4,6,6,8],
                       num_heads=[1,2,4,8],
                       channels=[48,96,192,384],
                       num_refinement=4,
                       expansion_factor=2.66,
                       wave='haar'):
        super(WDT, self).__init__()

        self.embed_conv = nn.Conv2d(3, channels[0], kernel_size=3, padding=1, bias=False)

        self.encoders = nn.ModuleList([
            nn.Sequential(*[WDTBlock(nc, nh, expansion_factor)
                            for _ in range(nb)])
            for nb, nh, nc in zip(num_blocks, num_heads, channels)
        ])
        self.downs = nn.ModuleList([DownSample(nc) for nc in channels[:-1]])
        self.ups   = nn.ModuleList([UpSample(nc) for nc in channels[::-1][:-1]])
        self.reduces = nn.ModuleList([
            nn.Conv2d(channels[i], channels[i-1], kernel_size=1, bias=False)
            for i in reversed(range(2, len(channels)))
        ])
        self.decoders = nn.ModuleList([
            nn.Sequential(*[WDTBlock(channels[2], num_heads[2], expansion_factor)
                            for _ in range(num_blocks[2])]),
            nn.Sequential(*[WDTBlock(channels[1], num_heads[1], expansion_factor)
                            for _ in range(num_blocks[1])]),
            nn.Sequential(*[WDTBlock(channels[1], num_heads[0], expansion_factor)
                            for _ in range(num_blocks[0])]),
        ])
        self.refinement = nn.Sequential(*[WDTBlock(channels[1], num_heads[0], expansion_factor)
                                          for _ in range(num_refinement)])
        self.output = nn.Conv2d(channels[1], 3, kernel_size=3, padding=1, bias=False)

        self.ccam1 = CCAM(channels[2], wave)
        self.ccam2 = CCAM(channels[3], wave)

    def forward(self, x):
        fo = self.embed_conv(x)
        out_enc1 = self.encoders[0](fo)
        out_enc2 = self.encoders[1](self.downs[0](out_enc1))

        out_enc3 = self.encoders[2](self.downs[1](out_enc2))
        out_enc3 = self.ccam1(out_enc3)

        out_enc4 = self.encoders[3](self.downs[2](out_enc3))
        out_enc4 = self.ccam2(out_enc4)

        out_dec3 = self.decoders[0](
            self.reduces[0](torch.cat([self.ups[0](out_enc4), out_enc3], dim=1))
        )
        out_dec2 = self.decoders[1](
            self.reduces[1](torch.cat([self.ups[1](out_dec3), out_enc2], dim=1))
        )
        fd = self.decoders[2](
            torch.cat([self.ups[2](out_dec2), out_enc1], dim=1)
        )
        fr = self.refinement(fd)
        out = self.output(fr) + x
        return out


model = WDT()
batch_size = 1
summary(model, input_size=(batch_size, 3, 128, 128))