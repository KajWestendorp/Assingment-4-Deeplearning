import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def binarize(image):
    return (image > 0.5).float()


def mnist_loaders(distribution, batch_size, seed):
    transform = transforms.ToTensor()
    if distribution == "bernoulli":
        transform = transforms.Compose([transforms.ToTensor(), binarize])

    full_train = datasets.MNIST("data", train=True, download=True, transform=transform)
    test = datasets.MNIST("data", train=False, download=True, transform=transform)

    # same validation split for every seed
    train, validation = random_split(full_train, [50_000, 10_000], generator=torch.Generator().manual_seed(0))

    return (DataLoader(train, batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed)),
            DataLoader(validation, batch_size),
            DataLoader(test, batch_size))
