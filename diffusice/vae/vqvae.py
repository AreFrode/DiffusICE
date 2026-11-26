import sys
import pathlib
import torch
from torch import nn
from torch.nn import functional as F

from .base import BaseVAE

sys.path.append(str(pathlib.Path(__file__).resolve().parent.parent))
from backbone.unet import Encoder, ConvBottleneck, ResNetBlock, construct_multiples


class UpSample(nn.Module):
    def __init__(self, in_channels, out_channels, padding_mode = "reflect"):
        super().__init__()
        self.norm = nn.GroupNorm(32, in_channels) if in_channels >= 32 else nn.GroupNorm(in_channels, in_channels)
        self.upsampling = nn.Upsample(scale_factor = 2, mode = "bilinear", align_corners = False)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding = 1, padding_mode = padding_mode)

    def forward(self, x):
        x = self.norm(x)
        x = self.upsampling(x)
        return self.conv(x)

class Decoder(nn.Module):
    def __init__(self, channels, multiples, drop_path_rates, padding_mode = "reflect"):
        super().__init__()
        self.upsamples = nn.ModuleList([
            UpSample(channels[i], channels[i+1], padding_mode=padding_mode) for i in range(len(channels) - 1)
        ])

        self.decoder_blocks = nn.ModuleList()
        block_idx = 0
        for in_channels, num_blocks in zip(channels[1:], multiples):
            self.decoder_blocks.append(nn.Module())
            self.decoder_blocks[-1].blocks = nn.ModuleList([
                ResNetBlock(in_channels, drop_path_rate=drop_path_rates[block_idx + i], padding_mode=padding_mode) for i in range(num_blocks)
            ])

            block_idx += num_blocks

    def forward(self, x):
        for upsample, conv in zip(self.upsamples, self.decoder_blocks):
            x = upsample(x)

            for block in conv.blocks:
                x = block(x)

        return x

class VectorQuantizer(nn.Module):
    def __init__(self,
                 num_embeddings,
                 embedding_dim,
                 beta):
        super(VectorQuantizer, self).__init__()
        self.K = num_embeddings
        self.D = embedding_dim
        self.beta = beta

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(-1. / self.K, 1. / self.K)

    def forward(self, z):
        z = z.permute(0, 2, 3, 1).contiguous() # [B x C x H x W] -> [B x H x W x C]
        z_flat = z.view(-1, self.D)

        # Compute L2 distance between latents and embedding weights
        dist = torch.sum(z_flat ** 2, dim = 1, keepdims = True) + \
               torch.sum(self.embedding.weight ** 2, dim = 1) - \
               2 * torch.matmul(z_flat, self.embedding.weight.t())

        # Find closest encodings
        min_encoding_inds = torch.argmin(dist, dim = 1).unsqueeze(1)
        encoding_one_hot = torch.zeros(min_encoding_inds.size(0), self.K, device = z.device)
        encoding_one_hot.scatter_(1, min_encoding_inds, 1)

        # Get quntized latent vectors
        z_q = torch.matmul(encoding_one_hot, self.embedding.weight).view(z.shape)

        # Compute VQ losses
        commitment_loss = F.mse_loss(z_q.detach(), z)
        codebook_loss = F.mse_loss(z_q, z.detach())

        vq_loss = codebook_loss + self.beta * commitment_loss

        # Reattach gradients
        z_q = z + (z_q - z).detach()

        # perplexity (codebook utilization)
        e_mean = torch.mean(encoding_one_hot, dim = 0)
        perplexity = torch.exp(-torch.sum(e_mean * torch.log(e_mean + 1e-10)))

        # Reshape back to original latent space
        z_q = z_q.permute(0, 3, 1, 2).contiguous()

        return z_q, vq_loss, perplexity

class VectorQuantizerEMA(nn.Module):
    def __init__(self,
                 num_embeddings,
                 embedding_dim,
                 beta,
                 gamma = 0.99,
                 epsilon = 1e-5):
        super().__init__()
        self.K = num_embeddings
        self.D = embedding_dim
        self.beta = beta
        self.gamma = gamma
        self.epsilon = epsilon

        self.embedding = nn.Embedding(self.K, self.D)
        self.embedding.weight.data.uniform_(-1. / self.K, 1. / self.K)
        self.dead_threshold = 0.5
        self.n_dead = 0
        self.register_buffer("ema_cluster_size", torch.ones(self.K))
        self.register_buffer("ema_positions", self.embedding.weight.clone())
        self.register_buffer("initted", torch.tensor(False))
        

    def forward(self, z):
        z = z.permute(0, 2, 3, 1).contiguous() # [B x C x H x W] -> [B x H x W x C]
        z_flat = z.view(-1, self.D)

        if self.training and not self.initted:
            idx = torch.randperm(z_flat.size(0), device = z.device)[:self.K]
            self.embedding.weight.data.copy_(z_flat[idx].detach())
            self.ema_positions.copy_(self.embedding.weight.data)
            self.initted.fill_(True)

        # Compute L2 distance between latents and embedding weights
        dist = torch.sum(z_flat ** 2, dim = 1, keepdims = True) + \
               torch.sum(self.embedding.weight ** 2, dim = 1) - \
               2 * torch.matmul(z_flat, self.embedding.weight.t())

        # Find closest encodings
        min_encoding_inds = torch.argmin(dist, dim = 1).unsqueeze(1)
        encoding_one_hot = torch.zeros(min_encoding_inds.size(0), self.K, device = z.device)
        encoding_one_hot.scatter_(1, min_encoding_inds, 1)

        # perplexity (codebook utilization)
        e_mean = torch.mean(encoding_one_hot, dim = 0)
        perplexity = torch.exp(-torch.sum(e_mean * torch.log(e_mean + 1e-10)))

        if self.training:
            # Update cluster size
            instant_cluster_size = encoding_one_hot.sum(dim=0)
            self.ema_cluster_size = (
                self.gamma * self.ema_cluster_size
                + (1 - self.gamma) * instant_cluster_size
            )

            total_cluster_size = self.ema_cluster_size.sum(dim = -1, keepdims = True)
            # Laplace smooting
            self.ema_cluster_size = (
                (self.ema_cluster_size + self.epsilon)
                / (total_cluster_size + self.K * self.epsilon)
                * total_cluster_size
            )

            # Update positions
            instant_positions = encoding_one_hot.T.float() @ z_flat.detach()
            self.ema_positions = (
                self.gamma * self.ema_positions + (1 - self.gamma) * instant_positions
            )

            # Update codebook
            self.embedding.weight.data = self.ema_positions / self.ema_cluster_size.unsqueeze(-1)

            dead = self.ema_cluster_size < self.dead_threshold
            n_dead = int(dead.sum())

            # re-seed unused codes
            with torch.no_grad():
                if n_dead > 0:
                    idx = torch.randint(0, z_flat.size(0), (n_dead,), device = z_flat.device)
                    new_codes = z_flat[idx].detach()
                    self.embedding.weight[dead] = new_codes
                    self.ema_positions[dead] = new_codes
                    self.ema_cluster_size[dead] = 1.0

                self.n_dead = n_dead

        # Get quantized latent vectors
        z_q = torch.matmul(encoding_one_hot, self.embedding.weight).view(z.shape)

        # Compute VQ losses
        commitment_loss = F.mse_loss(z_q.detach(), z)
        # codebook_loss = F.mse_loss(z_q, z.detach())

        vq_loss = self.beta * commitment_loss

        # Reattach gradients
        z_q = z + (z_q - z).detach()


        # Reshape back to original latent space
        z_q = z_q.permute(0, 3, 1, 2).contiguous()

        return z_q, vq_loss, perplexity, self.n_dead


class VQVAE(BaseVAE):
    def __init__(self,
                 in_channels,
                 channels,
                 embedding_dim,
                 num_embeddings,
                 beta = 0.25,
                 field_size = [480, 544],
                 **kwargs):
        super(VQVAE, self).__init__()

        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.field_size = field_size
        self.beta = beta

        encoder_multiples = construct_multiples(2, channels[:-1])
        bn_multiples = 2
        decoder_multiples = construct_multiples(2, channels[:-1])
    
        total_encoder_blocks = sum(encoder_multiples)
        total_decoder_blocks = sum(decoder_multiples)

        encoder_drop_path_rates = [0 / (total_encoder_blocks - 1) for _ in range(total_encoder_blocks)]
        bn_drop_path_rates = [0 / (bn_multiples - 1) for i in range(bn_multiples)]
        decoder_drop_path_rates = [0 / (total_decoder_blocks - 1) for _ in range(total_decoder_blocks)]

        self.EmbedInput = nn.Conv2d(in_channels, channels[0], 1)
        self.encoder = Encoder(channels, encoder_multiples, encoder_drop_path_rates)
        self.bottleneck = ConvBottleneck(channels[-1], bn_multiples, bn_drop_path_rates)
        self.quantization_embedding = nn.Sequential(
            nn.GroupNorm(32, channels[-1]),
            nn.SiLU(),
            nn.Conv2d(channels[-1], self.embedding_dim, 1)
        )

        self.vector_quantization = VectorQuantizerEMA(self.num_embeddings, self.embedding_dim, self.beta)

        self.latent_embedding = nn.Conv2d(self.embedding_dim, channels[-1], 1)
        self.decoder_bottleneck = ConvBottleneck(channels[-1], bn_multiples, bn_drop_path_rates)
        self.decoder = Decoder(channels[::-1], decoder_multiples, decoder_drop_path_rates)

    
        self.out_norm = nn.GroupNorm(1, channels[0])
        self.out_act = nn.ReLU()
        self.output_layer = nn.Conv2d(in_channels = channels[0], out_channels=1, kernel_size=1)


    def encode(self, x):
        encoded, feature_maps = self.encoder(x)
        return self.bottleneck(encoded)

    def decode(self, x):
        decoded = self.decoder_bottleneck(x)
        return self.decoder(decoded)


    def forward(self, x):
        embedded = self.EmbedInput(x)
        encoded = self.encode(embedded)
        z = self.quantization_embedding(encoded)

        z, vq_loss, perplexity, n_dead = self.vector_quantization(z)

        z = self.latent_embedding(z)
        decoded = self.decode(z)

        out = self.output_layer(self.out_act(self.out_norm(decoded)))
        
        return out, vq_loss, perplexity, n_dead
