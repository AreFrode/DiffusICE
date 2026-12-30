import sys
import pathlib
import torch
from torch import nn

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent))
from backbone.unet import  Encoder, Decoder, ConvBottleneck, construct_multiples
from backbone.film import CondConvBottleneck


class GlobalHead(nn.Module):
    def __init__(self, ch, d, k=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(32, ch),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(k),
            nn.Flatten(),
            nn.Linear(ch * k * k, 2 * d),
        )

    def forward(self, h):
        with torch.autocast(device_type = h.device.type, enabled=False):
            mu, logvar = self.net(h.float()).chunk(2, dim=1)

        # soft-clamp the variance
        return mu, 3 * torch.tanh(logvar / 3)

class CVAEglobal(nn.Module):
    def __init__(self, cond_channels, channels, z_dim, z_emb_dim, head_pool = 1, encoder_multiples = 2, n_bottleneck = 2, decoder_multiples = 2):
        super().__init__()
        self.z_dim = z_dim
        self.EmbedInput = nn.Conv2d(cond_channels, channels[0], 1)

        encoder_multiples = construct_multiples(encoder_multiples, channels[:-1])
        decoder_multiples = construct_multiples(decoder_multiples, channels[:-1])
        total_encoder_blocks = sum(encoder_multiples)
        total_decoder_blocks = sum(decoder_multiples)

        # Conditioning path
        self.cond_encoder = Encoder(channels, encoder_multiples, [0.0] * total_encoder_blocks)
        self.cond_bottleneck = ConvBottleneck(channels[-1], n_bottleneck, [0.0] * n_bottleneck)

        # Prior path
        self.prior_head = GlobalHead(channels[-1], z_dim, head_pool)
        nn.init.zeros_(self.prior_head.net[-1].weight)
        nn.init.zeros_(self.prior_head.net[-1].bias)

        # Posterior path
        self.EmbedPosteriorInput = nn.Conv2d(cond_channels + 1, channels[0], 1)
        self.posterior_encoder = Encoder(channels, encoder_multiples, [0.0] * total_encoder_blocks)
        self.posterior_bottleneck = ConvBottleneck(channels[-1], n_bottleneck, [0.0] * n_bottleneck)
        self.posterior_head = GlobalHead(channels[-1], z_dim, head_pool)

        # Latent embeddings
        self.z_mlp = nn.Sequential(
            nn.Linear(z_dim, z_emb_dim),
            nn.SiLU(),
            nn.Linear(z_emb_dim, z_emb_dim),
        )

        # Inject stochasticity (FiLM-style)
        self.bottleneck = CondConvBottleneck(channels[-1], z_emb_dim, n_bottleneck, [0.0] * n_bottleneck)

        # Decoder path
        self.decoder = Decoder(channels[::-1], decoder_multiples, [0.0] * total_decoder_blocks)

        # Output head
        self.out_norm = nn.GroupNorm(1, channels[0])
        self.out_act = nn.ReLU()
        self.output_layer = nn.Conv2d(channels[0], 1, 1)

    def forward(self, c, y):
        # Process condition
        last_h, encoder_features = self.cond_encoder(self.EmbedInput(c))
        last_h = self.cond_bottleneck(last_h)

        # Sample prior
        mu_prior, logvar_prior = self.prior_head(last_h)

        # Sample posterior
        h_q, _ = self.posterior_encoder(self.EmbedPosteriorInput(torch.cat([y, c], dim = 1)))
        h_q = self.posterior_bottleneck(h_q)
        mu_posterior, logvar_posterior = self.posterior_head(h_q)

        z_posterior = mu_posterior + torch.randn_like(mu_posterior) * torch.exp(0.5 * logvar_posterior)
        z_posterior_emb = self.z_mlp(z_posterior)[:, :, None, None]

        # shared pathway
        h_out = self.bottleneck(last_h, z_posterior_emb)
        out = self.decoder(h_out, encoder_features[::-1])

        kl = 0.5 * (logvar_prior - logvar_posterior + (logvar_posterior.exp() + (mu_posterior - mu_prior) ** 2) / logvar_prior.exp() - 1)
        return self.output_layer(self.out_act(self.out_norm(out))), kl.mean(dim=(0))

    @torch.no_grad()
    def sample(self, c):
        # Encode
        last_h, encoder_features = self.cond_encoder(self.EmbedInput(c))
        last_h = self.cond_bottleneck(last_h)

        # Sample prior
        mu_prior, logvar_prior = self.prior_head(last_h)
        z_prior = mu_prior + torch.randn_like(mu_prior) * (0.5 * logvar_prior).exp()
        z_prior_emb = self.z_mlp(z_prior)[:, :, None, None]

        # Inject stochasticity
        h_out = self.bottleneck(last_h, z_prior_emb)

        # Decode
        return self.output_layer(self.out_act(self.out_norm(self.decoder(h_out, encoder_features[::-1]))))




if __name__ == "__main__":
    device = "cuda"

    c = torch.randn(2, 4, 480, 544, device=device)
    y = torch.randn(2, 1, 480, 544, device=device)
    
    net = CVAEglobal(4, [64, 128, 256, 512], 8, 256).to(device)

    y_hat = net(c,y)

    print(y_hat.size())