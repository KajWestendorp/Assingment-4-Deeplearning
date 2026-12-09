import torch
from torch import nn

from Q1 import Decoder, sample_bernoulli, sample_categorical
from Q2 import Encoder
from Q4 import kl, sample


class VAE(nn.Module):

    def __init__(self, latent_dim, hidden_dim, distribution):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(latent_dim, hidden_dim)
        self.decoder = Decoder(latent_dim, hidden_dim, distribution)

    def forward(self, x):
        mu, logvar = self.encoder(x)

        z = sample(mu, logvar)

        probabilities = self.decoder(z)

        return probabilities, mu, logvar

    def kl_to_prior(self, mu, logvar):
        return kl(mu, logvar)

    def sample_images_from_dist(self, num_of_pics):
        with torch.no_grad():
            device = next(self.parameters()).device
            z = torch.randn(num_of_pics, self.latent_dim, device=device)
            probabilities = self.decoder(z)

            if self.decoder.distribution == "bernoulli":
                return sample_bernoulli(probabilities)

            return sample_categorical(probabilities)
