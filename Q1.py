import numpy as np
from torch import nn

class BernoulliHead(nn.Module):
    values_per_pixel = 784

    def forward(self, x):
        return nn.Sigmoid(x)


class CatergoricalHead:





class Decoder(nn.Module):

    def __init__(self, input_dim, hidden_dim, head):
        super().__init__()
        self.head = head
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, self.head.values_per_pixel)
        self.relu = nn.ReLU()
        self.f_theta = nn.Sequential(self.linear1, self.relu, self.linear2)


    def logits(self, z):
        return self.f_theta(z).reshape(-1, ___, 28, 28)

    def forward(self, z):
        self.head(self.logits(z))
