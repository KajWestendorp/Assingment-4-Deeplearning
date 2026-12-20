from copy import deepcopy

import matplotlib.pyplot as plt
import torch

from Q1 import plot_samples


class SampleProgress:
    def __init__(self):
        self.epochs = (0, 1, 5, 10, 20)
        self.samples = {}

    @torch.no_grad()
    def capture(self, model, epoch):
        if epoch not in self.epochs:
            return

        # Sample from a CPU copy so the training model stays on its device
        snapshot = deepcopy(model).cpu().eval()

        # Use the same random draws each time without changing the training RNG
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            self.samples[epoch] = snapshot.sample_images_from_dist(16)

    def save(self, path, title):
        figure, axes = plt.subplots(1, len(self.samples), figsize=(12.5, 3), squeeze=False)
        for axis, (epoch, images) in zip(axes[0], self.samples.items()):
            plot_samples(axis, images, f"Epoch {epoch}")

        figure.suptitle(title)
        figure.tight_layout()
        figure.savefig(path, bbox_inches="tight", dpi=150)
        plt.close(figure)
