import sys
import pathlib
import torch
from torch import nn

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent))
from backbone.unet import Encoder, Decoder, ConvBottleneck, construct_multiples

class ConvEncoder(nn.Module):
    def __init__(self, in_channels, channels, out_channels, n_bottleneck = 2):
        super().__init__()
        multiples = construct_multiples(2, channels[:-1])
        self.embed = nn.Conv2d(in_channels, channels[0], 1)
        self.encoder = Encoder(channels, multiples, [0.0] * sum(multiples))
        self.bottleneck = ConvBottleneck(channels[-1], n_bottleneck, [0.0] * n_bottleneck)
        self.out = nn.Sequential(
            nn.GroupNorm(32, channels[-1]),
            nn.SiLU(),
            nn.Conv2d(channels[-1], out_channels, 1)
        )

    def forward(self, x):
        h, feature_maps = self.encoder(self.embed(x))
        return self.out(self.bottleneck(h)), feature_maps


class CVAE(nn.Module):
    def __init__(self, cond_channels, channels, z_channels = 8, cond_features = 64):
        super().__init__()
        self.z_channels = z_channels

        self.cond_encoder = ConvEncoder(cond_channels, channels, cond_features)
        self.posterior_encoder = ConvEncoder(1 + cond_channels, channels, 2 * z_channels)

        multiples = construct_multiples(2, channels[:-1])
        self.latent_embedding = nn.Conv2d(z_channels + cond_features, channels[-1], 1)
        self.decoder_bottleneck = ConvBottleneck(channels[-1], 2, [0.0, 0.0])
        self.decoder = Decoder(channels[::-1], multiples, [0.0] * sum(multiples))

        self.out_norm = nn.GroupNorm(1, channels[0])
        self.out_act = nn.SiLU()
        self.output_layer = nn.Conv2d(channels[0], 1, 1)

        # Learnt prior
        self.prior_head = nn.Conv2d(cond_features, 2 * z_channels, 1)
        nn.init.zeros_(self.prior_head.weight)
        nn.init.zeros_(self.prior_head.bias)

    def prior(self, h_c):
        mu, logvar = self.prior_head(h_c).float().chunk(2, dim = 1)
        return mu, logvar.clamp(-6, 3)

    def decode(self, z, h_c, encoder_features):
        x = self.latent_embedding(torch.cat([z, h_c], dim = 1))
        x = self.decoder(self.decoder_bottleneck(x), encoder_features[::-1])
        return self.output_layer(self.out_act(self.out_norm(x)))

    def forward(self, c, y):
        h_c, encoder_features = self.cond_encoder(c)

        # Get posterior 
        mu_posterior, logvar_posterior = self.posterior_encoder(torch.cat([y, c], dim = 1))[0].float().chunk(2, dim=1)
        logvar_posterior = logvar_posterior.clamp(-6, 3)

        # Get prior
        mu_prior, logvar_prior = self.prior(h_c)

        # Sample posterior latent
        z = mu_posterior + torch.randn_like(mu_posterior) * torch.exp(0.5 * logvar_posterior)

        y_hat = self.decode(z, h_c, encoder_features)

        kl = 0.5 * (logvar_prior - logvar_posterior + (logvar_posterior.exp() + (mu_posterior - mu_prior) ** 2) / logvar_prior.exp() - 1)

        return y_hat, kl.mean(dim=(0, 2, 3))

    @torch.no_grad()
    def sample(self, c):
        h_c, encoder_features = self.cond_encoder(c)
        mu_prior, logvar_prior = self.prior(h_c)
        
        z = mu_prior + torch.randn_like(mu_prior) * (0.5 * logvar_prior).exp()
        return self.decode(z, h_c, encoder_features)

    @staticmethod
    def slerp(z0, z1, t, eps = 1e-7):
        """Spherical interpolation between two latents"""
        a, b = z0.flatten(1), z1.flatten(1)
        a_n, b_n = a / a.norm(dim = 1, keepdim = True), b / b.norm(dim = 1, keepdim = True)
        omega = torch.acos((a_n * b_n).sum(1, keepdim = True).clamp(-1 + eps, 1 - eps))
        so = torch.sin(omega)
        out = (torch.sin((1 - t) * omega) / so) * a + (torch.sin(t * omega) / so) * b
        return out.view_as(z0)

    @torch.no_grad()
    def sample_interpolated(self, c, n_steps = 8, eps_a = None, eps_b = None):
        h_c, encoder_features = self.cond_encoder(c)
        mu_prior, logvar_prior = self.prior(h_c)
        std_prior = (0.5 * logvar_prior).exp()

        eps_a = torch.randn_like(mu_prior) if eps_a is None else epa_a
        eps_b = torch.randn_like(mu_prior) if eps_b is None else epa_b

        frames = []
        for t in torch.linspace(0, 1, n_steps, device = c.device):
            z = mu_prior + std_prior * self.slerp(eps_a, eps_b, t)
            frames.append(self.decode(z, h_c, encoder_features))
        return torch.cat(frames)

    @torch.no_grad()
    def sample_mode(self, c):
        h_c, encoder_features = self.cond_encoder(c)
        mu_prior, _ = self.prior(h_c)

        return self.decode(mu_prior, h_c, encoder_features)