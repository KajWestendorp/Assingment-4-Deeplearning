import torch
import torch.nn as nn

class Encoder(nn.Module):
    """Encodes images into the parameters of a Gaussian distribution in the latent space."""

    def __init__(self, latent_dim=16, hidden_dim=256):
        super().__init__()

        # flatten input images
        self.flatten = nn.Flatten()

        # hidden layers
        self.fc1 = nn.Linear(28 * 28, hidden_dim)
        self.relu = nn.ReLU()

        # mean layer and log variance layer
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        """Compute the mean and log variance of the approximate posterior."""
        x = self.flatten(x)
        hidden_features = self.relu(self.fc1(x))

        mu = self.fc_mu(hidden_features)
        logvar = self.fc_logvar(hidden_features)

        return mu, logvar
    
if __name__ == "__main__":
    encoder = Encoder(latent_dim=16, hidden_dim=256)

    # generate a batch of random images
    x = torch.rand(32, 1, 28, 28)

    # test encoder
    mu, logvar = encoder(x)

    print("Input shape:", x.shape)
    print("Mean shape:", mu.shape)
    print("Log variance shape:", logvar.shape)

    assert mu.shape == (32, 16)
    assert logvar.shape == (32, 16)

    print("Encoder test passed!")
    
    mu2, logvar2 = encoder(x)

    assert torch.allclose(mu, mu2)
    assert torch.allclose(logvar, logvar2)

    print("Deterministic encoder test passed!")