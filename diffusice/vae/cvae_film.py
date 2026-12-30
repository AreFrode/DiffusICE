import sys
import pathlib
import torch
from torch import nn

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent))
from backbone.unet import  Encoder, Decoder, ConvBottleneck, construct_multiples
from backbone.film import CondConvBottleneck

class CVAEFiLM(nn.Module):
    def __init__(self, cond_channels, channels, encoder_multiples, decoder_multiples, n_bottleneck, z_channels = 8, z_emb_channel = 512, max_drop_path_rate = 0.2):
        super().__init__()
        self.z_channels = z_channels
        self.EmbedInput = nn.Conv2d(cond_channels, channels[0], 1)

        self.EmbedLatent = nn.Sequential(
            nn.Conv2d(z_channels, z_emb_channel, 1),
            nn.GELU(),
            nn.Conv2d(z_emb_channel, z_emb_channel, 1),
        )

        encoder_multiples = construct_multiples(encoder_multiples, channels[:-1])
        decoder_multiples = construct_multiples(decoder_multiples, channels[:-1])

        total_encoder_blocks = sum(encoder_multiples)
        total_decoder_blocks = sum(decoder_multiples)
        total_blocks = total_encoder_blocks + n_bottleneck + total_decoder_blocks
        drop_path_rates = [i * max_drop_path_rate / (total_blocks - 1) for i in range(total_blocks)]
        encoder_rates = drop_path_rates[:total_encoder_blocks]
        bottleneck_rates = drop_path_rates[total_encoder_blocks:total_encoder_blocks + n_bottleneck]
        decoder_rates = drop_path_rates[total_encoder_blocks + n_bottleneck:]

        # Main path
        self.encoder = Encoder(channels, encoder_multiples, encoder_rates)
        self.bottleneck = CondConvBottleneck(channels[-1], z_emb_channel, n_bottleneck, bottleneck_rates)
        self.decoder = Decoder(channels[::-1], decoder_multiples, decoder_rates)
        self.out_norm = nn.GroupNorm(1, channels[0])
        self.out_act = nn.ReLU()
        self.output_layer = nn.Conv2d(channels[0], 1, 1)

        # In this variant, the latent z is used to modulate the bottleneck features, rather than concatenation
        # Learn prior p(z|c), starts as N(0,I)
        self.prior_head = nn.Sequential(
            nn.GroupNorm(32, channels[-1]),
            nn.SiLU(),
            nn.Conv2d(channels[-1], 2 * z_channels, 1),
        )

        nn.init.zeros_(self.prior_head[-1].weight)
        nn.init.zeros_(self.prior_head[-1].bias)

        # Posterior q(z|y,c), only used during training
        self.EmbedPosteriorInput = nn.Conv2d(cond_channels + 1, channels[0], 1)
        self.posterior_encoder = Encoder(channels, encoder_multiples, [0.0] * total_encoder_blocks)
        self.posterior_bottleneck = ConvBottleneck(channels[-1], n_bottleneck, [0.0] * n_bottleneck)
        self.posterior_head = nn.Sequential(
            nn.GroupNorm(32, channels[-1]),
            nn.SiLU(),
            nn.Conv2d(channels[-1], 2 * z_channels, 1),
        )

    def sample_gaussian(self, params):
        mu, logvar = params.float().chunk(2, dim = 1)
        return mu, logvar.clamp(-6, 3)

    def decode(self, z, last_h, encoder_features):
        out = self.bottleneck(last_h, self.EmbedLatent(z))
        out = self.decoder(out, encoder_features[::-1])
        return self.output_layer(self.out_act(self.out_norm(out)))

    def forward(self, c, y):
        # Main encoder
        last_h, encoder_features = self.encoder(self.EmbedInput(c))

        # Get prior
        mu_prior, logvar_prior = self.sample_gaussian(self.prior_head(last_h))

        # Posterior encoder
        h_q, _ = self.posterior_encoder(self.EmbedPosteriorInput(torch.cat([y, c], dim = 1)))
        h_q = self.posterior_bottleneck(h_q)

        # Get posterior 
        mu_posterior, logvar_posterior = self.sample_gaussian(self.posterior_head(h_q))


        # Sample posterior latent
        z = mu_posterior + torch.randn_like(mu_posterior) * torch.exp(0.5 * logvar_posterior)
        y_hat = self.decode(z, last_h, encoder_features)

        kl = 0.5 * (logvar_prior - logvar_posterior + (logvar_posterior.exp() + (mu_posterior - mu_prior) ** 2) / logvar_prior.exp() - 1)
        return y_hat, kl.mean(dim=(0, 2, 3))

    @torch.no_grad()
    def sample(self, c):
        last_h, encoder_features = self.encoder(self.EmbedInput(c))
        mu_prior, logvar_prior = self.sample_gaussian(self.prior_head(last_h))
        
        z = mu_prior + torch.randn_like(mu_prior) * (0.5 * logvar_prior).exp()
        return self.decode(z, last_h, encoder_features)