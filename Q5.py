from Q1 import Decoder
from Q2 import Encoder
from Q4 import sample


class VAE(nn.Module):

    def __init__(self, latent_dim, hidden_dim, distribution):
        self.latent_dim = latent_dim
        self.encoder = Encoder(latent_dim, hidden_dim)
        self.decoder = Decoder(latent_dim, hidden_dim, distribution)

    def forward(self, x):
        mu, logvar = self.encoder(x)

        z = sample(mu, logvar)

        probabilities = self.decoder(z)

        return probabilities, mu, logvar

