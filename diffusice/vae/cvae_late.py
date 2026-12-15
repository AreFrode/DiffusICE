import sys
import pathlib
import torch
from torch import nn

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent))
from backbone.unet import Encoder, Decoder, ConvBottleneck, construct_multiples
from backbone.film import CondResNetBlock

class GlobalGaussianHead(nn.Module):
    def __init__(self, in_channels, z_channels):
        super().__init__()
        self.norm = nn.GroupNorm(32, in_channels)
        self.act = nn.SiLU()
        self.proj = nn.Conv2d(in_channels, 2 * z_channels, 1)

    def forward(self, h):
        # Global average pool on activation (B, N, 1, 1)
        h = self.act(self.norm(h)).mean(dim = (2, 3), keepdim = True)
        mu, logvar = self.proj(h).float().chunk(2, dim = 1)

        return mu, logvar.clamp(-6, 3)

class CVAELate(nn.Module):
    # Based on arxiv:1806.05034
    def __init__(self,
                 cond_channels,
                 channels,
                 encoder_multiples,
                 decoder_multiples,
                 n_bottleneck,
                 z_channels = 32,
                 z_emb_channel = 256,
                 n_head_blocks = 2,
                 n_posterior_bottleneck = 2,
                 max_drop_path_rate = 0.2):
        super().__init__()
        self.z_channels = z_channels

        encoder_multiples = construct_multiples(encoder_multiples, channels[:-1])
        decoder_multiples = construct_multiples(decoder_multiples, channels[:-1])

        total_encoder_blocks = sum(encoder_multiples)
        total_decoder_blocks = sum(decoder_multiples)
        total_blocks = total_encoder_blocks + n_bottleneck + total_decoder_blocks
        drop_path_rates = [i * max_drop_path_rate / (total_blocks - 1) for i in range(total_blocks)]
        encoder_rates = drop_path_rates[:total_encoder_blocks]
        bottleneck_rates = drop_path_rates[total_encoder_blocks:total_encoder_blocks + n_bottleneck]
        decoder_rates = drop_path_rates[total_encoder_blocks + n_bottleneck:]

        # Deterministic UNet
        self.EmbedInput = nn.Conv2d(cond_channels, channels[0], 1)
        self.encoder = Encoder(channels, encoder_multiples, encoder_rates)
        self.bottleneck = ConvBottleneck(channels[-1], n_bottleneck, bottleneck_rates)
        self.decoder = Decoder(channels[::-1], decoder_multiples, decoder_rates)

        # Learnt prior p(z|c) from the bottleneck features
        self.prior_head = GlobalGaussianHead(channels[-1], z_channels)
        nn.init.zeros_(self.prior_head.proj.weight)
        nn.init.zeros_(self.prior_head.proj.bias)

        # Posterior q(z|y,c)
        self.EmbedPosteriorInput = nn.Conv2d(cond_channels + 1, channels[0], 1)
        self.posterior_encoder = Encoder(channels, encoder_multiples, [0.0] * total_encoder_blocks)
        self.posterior_bottleneck = ConvBottleneck(channels[-1], n_posterior_bottleneck, [0.0] * n_posterior_bottleneck)
        self.posterior_head = GlobalGaussianHead(channels[-1], z_channels)

        # Late, full resolution, z-conditioned head (FiLM)
        self.EmbedLatent = nn.Sequential(
            nn.Conv2d(z_channels, z_emb_channel, 1),
            nn.GELU(),
            nn.Conv2d(z_emb_channel, z_emb_channel, 1),
        )
        self.head_blocks = nn.ModuleList([CondResNetBlock(channels[0], z_emb_channel) for _ in range(n_head_blocks)])
        self.out_norm = nn.GroupNorm(1, channels[0])
        self.out_act = nn.ReLU()
        self.output_layer = nn.Conv2d(channels[0], 1, 1)

    def deterministic_unet(self, c):
        h, encoder_features = self.encoder(self.EmbedInput(c))
        h = self.bottleneck(h)
        features = self.decoder(h, encoder_features[::-1])
        return h, features

    def probabilistic_head(self, features, z):
        emb = self.EmbedLatent(z)
        for block in self.head_blocks:
            features = block(features, emb)
        return self.output_layer(self.out_act(self.out_norm(features)))

    def forward(self, c, y):
        h, features = self.deterministic_unet(c)
        mu_prior, logvar_prior = self.prior_head(h)

        h_q, _ = self.posterior_encoder(self.EmbedPosteriorInput(torch.cat([y, c], dim = 1)))
        mu_posterior, logvar_posterior = self.posterior_head(self.posterior_bottleneck(h_q))

        z = mu_posterior + torch.randn_like(mu_posterior) * torch.exp(0.5 * logvar_posterior)
        y_hat = self.probabilistic_head(features, z)

        kl = 0.5 * (logvar_prior - logvar_posterior + (logvar_posterior.exp() + (mu_posterior - mu_prior) ** 2) / logvar_prior.exp() - 1)
        return y_hat, kl.flatten(1).mean(dim = 0)

    @torch.no_grad()
    def sample(self, c, n_members = 1, temperature = 1.0):
        # The deterministic unet only runs once
        h, features = self.deterministic_unet(c)
        mu_prior, logvar_prior = self.prior_head(h)
        std = (0.5 * logvar_prior).exp() * temperature

        mu = mu_prior.repeat(n_members, 1, 1, 1)
        z = mu + torch.randn_like(mu) * std.repeat(n_members, 1, 1, 1)

        return self.probabilistic_head(features.repeat(n_members, 1, 1, 1), z)