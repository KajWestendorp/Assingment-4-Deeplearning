import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from tqdm import trange
from Q4 import kl



def ELBO_loss(x, distribution, mu, logvar):
    """Calculates the negative EBLO loss"""
   
    #reconstruction loss formula
    log_probability = distribution.log_prob(x)
    log_probability = torch.flatten(log_probability, start_dim=1) # flattening to remove channel
    r_loss = -torch.sum(log_probability, dim=1)
    
    #KL divergence
    kl_loss = kl(mu, logvar)
    
    #adding them
    loss = kl_loss + r_loss
    
    #getting the mean
    loss = torch.mean(loss)
    
    return loss

import torch
from tqdm import trange

from Q4 import kl


def ELBO_loss(x, probabilities, mu, logvar, distribution):
    """Calculate the negative ELBO loss."""

    # reconstruction loss
    if distribution == "bernoulli":
        decoder_distribution = torch.distributions.Bernoulli(probs=probabilities)
        log_probability = decoder_distribution.log_prob(x.reshape_as(probabilities))

    elif distribution == "categorical":
        decoder_distribution = torch.distributions.Categorical(probs=probabilities)
        targets = (x * 255).round().long()
        targets = targets.reshape(probabilities.shape[:-1])
        log_probability = decoder_distribution.log_prob(targets)

    
    log_probability = torch.flatten(log_probability, start_dim=1) # remove channels dimension
    r_loss = -torch.sum(log_probability, dim=1)
    # KL divergence
    kl_loss = kl(mu, logvar)

    # combine losses and average over batch
    loss = torch.mean(r_loss + kl_loss)

    return loss


def train(model, optimizer, trainloader, valloader, epochs):
    """Train and validate the VAE."""

    device = next(model.parameters()).device
    distribution = model.decoder.distribution

    losses = []
    val_losses = []

    progress = trange(epochs, desc="Training", unit="epoch")
    for epoch, _ in enumerate(progress, start=1):
        model.train()
        running_loss = 0.0

        for x, _ in trainloader:
            x = x.to(device)

            optimizer.zero_grad()
            probabilities, mu, logvar = model(x)
            loss = ELBO_loss(x, probabilities, mu, logvar, distribution)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)

        losses.append(running_loss / len(trainloader.dataset))
        val_losses.append(validate(model, valloader))

        progress.set_postfix(
            loss=f"{losses[-1]:.3f}",
            val_loss=f"{val_losses[-1]:.3f}",
            refresh=False
        )

    return losses, val_losses


@torch.no_grad()
def validate(model, valloader):
    """Calculate the validation loss of the VAE."""
    device = next(model.parameters()).device
    distribution = model.decoder.distribution

    model.eval()
    running_loss = 0.0

    for x, _ in valloader:
        x = x.to(device)

        probabilities, mu, logvar = model(x)
        loss = ELBO_loss(x, probabilities, mu, logvar, distribution)

        running_loss += loss.item() * x.size(0)

    val_loss = running_loss / len(valloader.dataset)

    return val_loss
