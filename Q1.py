import torch
from torch import nn

IMAGE_SIDE = 28


class BernoulliHead(nn.Module):
    values_per_pixel = 1

    def forward(self, logits):
        return torch.sigmoid(logits)


class CategoricalHead(nn.Module):
    values_per_pixel = 256

    def forward(self, logits):
        return torch.softmax(logits, dim=1)


class Decoder(nn.Module):

    def __init__(self, latent_dim, hidden_dim, head):
        super().__init__()
        self.head = head
        self.f_theta = nn.Sequential(nn.Linear(latent_dim, hidden_dim),
                                     nn.ReLU(),
                                     nn.Linear(hidden_dim, self.head.values_per_pixel * IMAGE_SIDE * IMAGE_SIDE))

    def logits(self, x):
        return self.f_theta(x).reshape(-1, self.head.values_per_pixel, IMAGE_SIDE, IMAGE_SIDE)

    def forward(self, x):
        return self.head(self.logits(x))
