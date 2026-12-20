from pathlib import Path

import matplotlib.pyplot as plt

from Q5 import VAE
from Q9 import SEEDS, encode_test_set, plot_classes, plot_images, print_run_summary, train_vae
from sample_progress import SampleProgress


if __name__ == "__main__":
    plot_dir = Path("plots")
    plot_dir.mkdir(exist_ok=True)

    sample_progress = SampleProgress()
    runs = []
    for seed in SEEDS:
        # Train on all three seeds and use seed 0 for the figures
        on_epoch = sample_progress.capture if seed == SEEDS[0] else None
        runs.append(train_vae(VAE, 2, "bernoulli", seed, on_epoch=on_epoch))

    print_run_summary("standard normal", runs)
    model = runs[0][0]
    sample_progress.save(plot_dir / "q8_sample_progress.png", "Q8 · 2D VAE with standard normal prior")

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
