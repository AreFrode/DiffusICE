import sys
import pathlib
import torch
from torch import nn
from typing import override

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent))
from backbone.unet import Encoder, Decoder, ConvBottleneck, construct_multiples
from cvae import CVAE


class CVAEbalancing(CVAE):
    def __init__(self, cond_channels, channels, z_channels = 8, cond_features = 64):
        super().__init__(cond_channels, channels, z_channels, cond_features)

    @staticmethod
    def kl_gauss(mu_post, logvar_post, mu_prior, logvar_prior):
        return 0.5 * (logvar_prior - logvar_post + (logvar_post.exp() + (mu_post - mu_prior) ** 2) / logvar_prior.exp() - 1)

    @override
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

        kl_prior = self.kl_gauss(mu_posterior.detach(), logvar_posterior.detach(), mu_prior, logvar_prior)
        kl_posterior = self.kl_gauss(mu_posterior, logvar_posterior, mu_prior.detach(), logvar_prior.detach())

        return y_hat, kl_prior.mean(dim=(0, 2, 3)), kl_posterior.mean(dim=(0, 2, 3))
