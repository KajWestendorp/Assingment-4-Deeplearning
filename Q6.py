import torch
from tqdm import trange

from Q5 import VAE


def ELBO_loss(x, probabilities, kl_loss, distribution):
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

    log_probability = torch.flatten(log_probability, start_dim=1)  # remove channels dimension
    r_loss = -torch.sum(log_probability, dim=1)

    # check loss dimensions
    assert r_loss.shape == (x.size(0),)
    assert kl_loss.shape == (x.size(0),)

    loss = r_loss + kl_loss

    assert loss.shape == (x.size(0),)

    loss = torch.mean(loss)

    assert loss.ndim == 0

    return loss


def train(model, optimizer, trainloader, valloader, epochs, on_epoch=None):
    """Train and validate the VAE."""

    device = next(model.parameters()).device
    distribution = model.decoder.distribution

    losses = []
    val_losses = []

    # Epoch 0 lets us see what the model generates before any training
    if on_epoch is not None:
        on_epoch(model, 0)

    progress = trange(epochs, desc="Training", unit="epoch")
    for epoch, _ in enumerate(progress, start=1):
        model.train()
        running_loss = 0.0

        for x, _ in trainloader:
            x = x.to(device)

            optimizer.zero_grad()
            probabilities, mu, logvar = model(x)
            loss = ELBO_loss(x, probabilities, model.kl_to_prior(mu, logvar), distribution)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x.size(0)

        losses.append(running_loss / len(trainloader.dataset))
        val_losses.append(validate(model, valloader))

        if on_epoch is not None:
            on_epoch(model, epoch)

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
        loss = ELBO_loss(x, probabilities, model.kl_to_prior(mu, logvar), distribution)

        running_loss += loss.item() * x.size(0)

    val_loss = running_loss / len(valloader.dataset)

    return val_loss


if __name__ == "__main__":

    for distribution in ["bernoulli", "categorical"]:

        print(f"\nTesting {distribution}")

        model = VAE(16, 256, distribution)

        if distribution == "bernoulli":
            x = torch.randint(0, 2, (32, 1, 28, 28)).float()
        else:
            x = torch.rand(32, 1, 28, 28)

        probabilities, mu, logvar = model(x)

        loss = ELBO_loss(x, probabilities, model.kl_to_prior(mu, logvar), distribution)

        print("Final loss:", loss.item())
        print("Final shape:", loss.shape)

        loss.backward()

        print("Backpropagation successful")
