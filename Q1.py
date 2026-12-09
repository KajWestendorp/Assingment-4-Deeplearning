from torch import nn


class BernoulliHead(nn.Module):
    values_per_pixel = 784

    def forward(self, x):
        return nn.Sigmoid(x)


class CategoricalHead(nn.Module):
    values_per_pixel = 256

    def forward(self, x):
        return torch.softmax(logits, dim=1)


class Decoder(nn.Module):

    def __init__(self, input_dim, hidden_dim, head):
        super().__init__()
        self.head = head
        self.f_theta = nn.Sequential(nn.Linear(input_dim, hidden_dim),
                                     nn.ReLU(),
                                     nn.Linear(hidden_dim, self.head.values_per_pixel))

    def logits(self, z):
        return self.f_theta(z).reshape(-1, self.head.values_per_pixel, 28, 28)

    def forward(self, z):
        self.head(self.logits(z))
