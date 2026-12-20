from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from torch import nn

from Q5 import VAE
from Q6 import ELBO_loss, train, validate
from data import mnist_loaders
from sample_progress import SampleProgress

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
SEEDS = [0, 1, 2]
EPOCHS = 20
BATCH_SIZE = 128


@torch.no_grad()
def loss_terms(model, loader):
    model.eval()
    reconstruction_sum, kl_sum = 0.0, 0.0
    for x, _ in loader:
        x = x.to(DEVICE)
        probabilities, mu, logvar = model(x)
        kl_batch = model.kl_to_prior(mu, logvar)
        total = ELBO_loss(x, probabilities, kl_batch, model.decoder.distribution)
        kl_mean = kl_batch.mean()
        reconstruction_sum += (total - kl_mean).item() * x.size(0)
        kl_sum += kl_mean.item() * x.size(0)
    n = len(loader.dataset)
    return reconstruction_sum / n, kl_sum / n


def train_vae(model_class, latent_dim, distribution, seed, on_epoch=None):
    torch.manual_seed(seed)
    model = model_class(latent_dim, 256, distribution).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_loader, validation_loader, test_loader = mnist_loaders(distribution, BATCH_SIZE, seed)

    train_losses, validation_losses = train(
        model, optimizer, train_loader, validation_loader, EPOCHS, on_epoch=on_epoch
    )
    test_loss = validate(model, test_loader)
    test_re, test_kl = loss_terms(model, test_loader)
    print(f"{distribution}, seed {seed}: train {train_losses[-1]:.2f}, validation {validation_losses[-1]:.2f}, "
          f"lowest validation {min(validation_losses):.2f} in epoch {np.argmin(validation_losses) + 1}, "
          f"test {test_loss:.2f} (RE {test_re:.2f}, KL {test_kl:.2f})")
    return model, train_losses, validation_losses, test_loss, test_re, test_kl


def print_run_summary(prior_name, runs):
    _, _, validation_losses, test_losses, test_res, test_kls = zip(*runs)
    final_vals = [losses[-1] for losses in validation_losses]
    print(f"2D {prior_name} prior over seeds: val {np.mean(final_vals):.2f} ± {np.std(final_vals, ddof=1):.2f}, "
          f"test {np.mean(test_losses):.2f} ± {np.std(test_losses, ddof=1):.2f} "
          f"(RE {np.mean(test_res):.2f}, KL {np.mean(test_kls):.2f})")


@torch.no_grad()
def encode_test_set(model):
    _, _, test_loader = mnist_loaders("bernoulli", BATCH_SIZE, seed=0)
    means, labels, images = [], [], []
    for x, y in test_loader:
        mu, _ = model.encoder(x.to(DEVICE))
        means.append(mu.cpu())
        labels.append(y)
        images.append(x[:, 0])
    return torch.cat(means).numpy(), torch.cat(labels).numpy(), torch.cat(images).numpy()


def plot_classes(axis, means, labels):
    points = axis.scatter(means[:, 0], means[:, 1], c=labels, cmap="tab10", s=2)
    axis.legend(*points.legend_elements(), title="digit", loc="center left", bbox_to_anchor=(1, 0.5))
    axis.set(xlabel="z1", ylabel="z2", aspect="equal")


def plot_prior(axis, mean, L, color):
    """Draw the prior N(mean, L L^T) as contours at 1, 2 and 3 standard deviations."""
    angles = np.linspace(0, 2 * np.pi, 200)
    circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    for radius in [1, 2, 3]:
        contour = mean + radius * circle @ L.T
        axis.plot(contour[:, 0], contour[:, 1], "--", color=color, linewidth=0.8)


def plot_images(axis, means, images):
    # one image per grid cell, otherwise they cover each other
    cells = np.floor(means / np.ptp(means, axis=0).max() * 40)
    _, chosen = np.unique(cells, axis=0, return_index=True)

    axis.scatter(means[chosen, 0], means[chosen, 1], s=0)
    for i in chosen:
        axis.add_artist(AnnotationBbox(OffsetImage(images[i], cmap="gray_r", zoom=0.4), means[i], frameon=False))
    axis.set(xlabel="z1", ylabel="z2", aspect="equal")


class GaussianPriorVAE(VAE):
    """VAE with a learned prior N(prior_mean, L L^T) instead of N(0, I)."""

    def __init__(self, latent_dim, hidden_dim, distribution):
        super().__init__(latent_dim, hidden_dim, distribution)
        self.prior_mean = nn.Parameter(torch.zeros(latent_dim))
        self.prior_weights = nn.Parameter(torch.zeros(latent_dim, latent_dim))

    def prior_L(self):
        # exp keeps the diagonal positive, so L L^T is always a valid covariance
        return self.prior_weights.tril(-1) + torch.diag(self.prior_weights.diagonal().exp())

    def kl_to_prior(self, mu, logvar):
        L = self.prior_L()
        precision = torch.linalg.inv(L @ L.T)
        difference = mu - self.prior_mean

        trace = (logvar.exp() * precision.diagonal()).sum(dim=1)
        distance = ((difference @ precision) * difference).sum(dim=1)
        log_determinants = 2 * L.diagonal().log().sum() - logvar.sum(dim=1)
        return 0.5 * (trace + distance - self.latent_dim + log_determinants)

    def sample_prior(self, count):
        return self.prior_mean + super().sample_prior(count) @ self.prior_L().T


if __name__ == "__main__":
    Path("plots").mkdir(exist_ok=True)
    sample_progress = SampleProgress()
    runs = []
    for seed in SEEDS:
        # Use seed 0 for the plots so they match the Q8 run
        on_epoch = sample_progress.capture if seed == SEEDS[0] else None
        runs.append(train_vae(GaussianPriorVAE, 2, "bernoulli", seed, on_epoch=on_epoch))
    sample_progress.save("plots/q9_sample_progress.png", "Q9 · 2D VAE with learned Gaussian prior")
    print_run_summary("learned", runs)
    models = [run[0] for run in runs]

    for model in models:
        L = model.prior_L().detach().cpu().numpy()
        print(f"prior mean {model.prior_mean.tolist()}, covariance {(L @ L.T).tolist()}")

    # check closed-form KL against PyTorch MultivariateNormal
    with torch.no_grad():
        check_model = models[0].cpu()
        mu = torch.randn(32, 2)
        logvar = torch.randn(32, 2)
        L_t = check_model.prior_L()
        q = torch.distributions.MultivariateNormal(mu, torch.diag_embed(logvar.exp()))
        p = torch.distributions.MultivariateNormal(check_model.prior_mean, L_t @ L_t.T)
        kl_diff = (check_model.kl_to_prior(mu, logvar) - torch.distributions.kl_divergence(q, p)).abs().max().item()
        print(f"Max multivariate KL diff vs torch.distributions: {kl_diff:.2e}")
        models[0].to( next(models[1].parameters()).device )

    means, labels, images = encode_test_set(models[0])
    prior_mean = models[0].prior_mean.detach().cpu().numpy()
    L = models[0].prior_L().detach().cpu().numpy()

    figure, axis = plt.subplots(figsize=(7, 6))
    plot_classes(axis, means, labels)
    plot_prior(axis, np.zeros(2), np.eye(2), "grey")
    plot_prior(axis, prior_mean, L, "black")
    figure.savefig("plots/q9_latent_scatter.png", bbox_inches="tight", dpi=150)

    figure, axis = plt.subplots(figsize=(8, 8))
    plot_images(axis, means, images)
    figure.savefig("plots/q9_latent_images.png", bbox_inches="tight", dpi=150)
