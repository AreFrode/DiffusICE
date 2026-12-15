import torch
from torch import nn
from torchvision.ops import stochastic_depth

class CondGroupNorm(nn.Module):
    # Close to original GroupNorm
    # But GN(x) is modulated (conditioned / scale + shift) of the noise
    # See FiLM (arxiv:1709.07871)
    def __init__(self, channels, emb_channels):
        super().__init__()
        self.norm = nn.GroupNorm(32 if channels >= 32 else channels, channels, affine = False)
        self.proj = nn.Conv2d(emb_channels, 2 * channels, 1)

    def forward(self, x, emb):
        gamma, beta = self.proj(emb).chunk(2, dim = 1)
        return self.norm(x) * (1 + gamma) + beta

class CondResNetBlock(nn.Module):
    def __init__(self, in_channels, emb_channels, drop_path_rate = 0., padding_mode = 'zeros'):
        super().__init__()
        self.drop_path_rate = drop_path_rate

        self.norm1 = CondGroupNorm(in_channels, emb_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels = in_channels,
                               out_channels = in_channels,
                               kernel_size = 3,
                               padding = 1,
                               padding_mode = padding_mode,
                               bias = False)

    

        self.norm2 = CondGroupNorm(in_channels, emb_channels)
        self.act2 = nn.SiLU()
        self.conv2 = nn.Conv2d(in_channels = in_channels,
                      out_channels = in_channels,
                      kernel_size = 3,
                      padding = 1,
                      padding_mode = padding_mode,
                      bias = False)


    def forward(self, x, emb):
        h = self.conv1(self.act1(self.norm1(x, emb)))
        h = self.conv2(self.act2(self.norm2(h, emb)))

        return x + stochastic_depth(
            h,
            p = self.drop_path_rate,
            mode = 'batch',
            training = self.training
       )
       
class CondConvBottleneck(nn.Module):
    def __init__(self, in_channels, emb_channels, n_blocks, drop_path_rates):
        super().__init__()
        self.blocks = nn.ModuleList([
            CondResNetBlock(in_channels, emb_channels, drop_path_rate = drop_path_rates[i])
            for i in range(n_blocks)
        ])

    def forward(self, x, noise):
        for block in self.blocks:
            x = block(x, noise)
        return x