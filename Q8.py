from pathlib import Path

import matplotlib.pyplot as plt

from Q5 import VAE
from Q9 import encode_test_set, plot_classes, plot_images, train_vae


if __name__ == "__main__":
    plot_dir = Path("plots")
    plot_dir.mkdir(exist_ok=True)

    # Keep the standard normal prior and give each digit two latent coordinates
    model, *_ = train_vae(VAE, latent_dim=2, distribution="bernoulli", seed=0)

    # Use the encoder means so each test image gets a fixed spot in both plots
    means, labels, images = encode_test_set(model)

    figure, axis = plt.subplots(figsize=(7, 6))
    plot_classes(axis, means, labels)
    figure.savefig(plot_dir / "q8_latent_scatter.png", bbox_inches="tight", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 8))
    plot_images(axis, means, images)
    figure.savefig(plot_dir / "q8_latent_images.png", bbox_inches="tight", dpi=150)
    plt.close(figure)
