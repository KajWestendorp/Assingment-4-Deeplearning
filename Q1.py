from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical
from torchvision.utils import make_grid

IMAGE_SHAPE = (1, 28, 28)
PIXEL_COUNT = 28 * 28
GREY_LEVELS = 256

OUTPUT_PATH = Path("plots/q1_untrained_samples.png")
SEED = 0
SAMPLE_COUNT = 16
LATENT_DIM = 16
HIDDEN_DIM = 256


def two_layer_network(latent_dim, hidden_dim, output_size):
    return nn.Sequential(nn.Linear(latent_dim, hidden_dim),
                         nn.ReLU(),
                         nn.Linear(hidden_dim, output_size))


class BernoulliDecoder(nn.Module):
    def __init__(self, latent_dim, hidden_dim):
        super().__init__()
        self.network = two_layer_network(latent_dim, hidden_dim, PIXEL_COUNT)

    def forward(self, z):
        logits = self.network(z).reshape(-1, *IMAGE_SHAPE)
        return torch.sigmoid(logits)


class CategoricalDecoder(nn.Module):

    def __init__(self, latent_dim, hidden_dim):
        super().__init__()
        self.network = two_layer_network(latent_dim, hidden_dim, PIXEL_COUNT * GREY_LEVELS)

    def forward(self, z):

        logits = self.network(z).reshape(-1, *IMAGE_SHAPE, GREY_LEVELS)
        return torch.softmax(logits, dim=-1)


def sample_bernoulli(probabilities):
    return Bernoulli(probs=probabilities).sample()


def sample_categorical(probabilities):
    return Categorical(probs=probabilities).sample()


def plot_samples(axis, images, title):
    grid = make_grid(images.float(), nrow=4, normalize=True)
    axis.imshow(grid.permute(1, 2, 0))
    axis.set_title(title)
    axis.axis("off")


if __name__ == "__main__":
    torch.manual_seed(SEED)
    bernoulli_decoder = BernoulliDecoder(LATENT_DIM, HIDDEN_DIM)
    categorical_decoder = CategoricalDecoder(LATENT_DIM, HIDDEN_DIM)

    with torch.no_grad():
        z = torch.randn(SAMPLE_COUNT, LATENT_DIM)
        bernoulli_samples = sample_bernoulli(bernoulli_decoder(z))
        categorical_samples = sample_categorical(categorical_decoder(z))

    figure, (bernoulli_axis, categorical_axis) = plt.subplots(1, 2, figsize=(8, 4))
    plot_samples(bernoulli_axis, bernoulli_samples, "Bernoulli")
    plot_samples(categorical_axis, categorical_samples, "Categorical (256)")
    figure.suptitle("Samples from untrained decoders, z ~ N(0, I)")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH, bbox_inches="tight")
    print(f"Saved {OUTPUT_PATH}")
