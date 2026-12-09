import torch

def sample(mu, logvar):
    """Sample latent vectors using the reparameterization trick."""

    # standard deviation calc
    std = torch.exp(0.5 * logvar)

    # sample standard normal noise
    epsilon = torch.randn_like(mu)
    
    # reparameterization trick
    z = mu + std * epsilon
    
    return z

def kl(mu, logvar):
    """Compute the KL divergence between the approximate posterior and the standard normal prior."""

    #calculate KLdivergence for each latent dimension
    KLdivergence = 0.5 * torch.sum(torch.exp(logvar) + mu ** 2 - 1 - logvar, dim=1)

    return KLdivergence