from pathlib import Path
import matplotlib.pyplot as plt
import torch
from Q1 import plot_samples
from Q5 import VAE
from Q9 import BATCH_SIZE, DEVICE, train_vae
from data import mnist_loaders
from sample_progress import SampleProgress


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
    
@torch.no_grad()
def generate_samples(model):
    model.eval()
    samples = model.sample_images_from_dist(16)

    figure, axis = plt.subplots(figsize=(6, 6))
    plot_samples(axis, samples.cpu(), "Generated samples")
    figure.savefig("plots/q7_samples.png", bbox_inches="tight", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    Path("plots").mkdir(exist_ok=True)

    distribution = "bernoulli"
    latent_dim = 16
    seed = 0

    sample_progress = SampleProgress()
    model, train_losses, validation_losses, _, _, _ = train_vae(
        VAE, latent_dim, distribution, seed, on_epoch=sample_progress.capture
    )
    _, _, test_loader = mnist_loaders(distribution, BATCH_SIZE, seed)

    plot_losses(train_losses, validation_losses)
    plot_reconstructions(model, test_loader)
    generate_samples(model)
    sample_progress.save("plots/q7_sample_progress.png", "Q7 · 16D VAE")
