from pathlib import Path
import matplotlib.pyplot as plt
import torch
from Q1 import plot_samples
from Q5 import VAE
from Q9 import BATCH_SIZE, DEVICE, train_vae
from data import mnist_loaders


def plot_losses(train_losses, validation_losses):
    epochs = range(1, len(train_losses) + 1)

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(epochs, train_losses, label="Training")
    axis.plot(epochs, validation_losses, label="Validation")
    axis.set(xlabel="Epoch", ylabel="Negative ELBO")
    axis.legend()

    figure.savefig("plots/q7_losses.png", bbox_inches="tight", dpi=150)
    plt.close(figure)

@torch.no_grad()
def plot_reconstructions(model, test_loader):
    model.eval()
    x, _ = next(iter(test_loader))
    x = x[:10].to(DEVICE)

    #Using the mean so we get the same reconstruction every time
    mu, _ = model.encoder(x)
    reconstructions = model.decoder(mu)

    figure, axes = plt.subplots(2, 10, figsize=(15, 3))
    for i in range(10):
        axes[0, i].imshow(x[i, 0].cpu(), cmap="gray", vmin=0, vmax=1)
        axes[1, i].imshow(reconstructions[i, 0].cpu(), cmap="gray", vmin=0, vmax=1)

    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])

    axes[0, 0].set_ylabel("Original")
    axes[1, 0].set_ylabel("Reconstructed")

    figure.savefig("plots/q7_reconstructions.png", bbox_inches="tight", dpi=150)
    plt.close(figure)
