import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from Q4 import kl



def ELBO_loss(x, distribution, mu, logvar):
    """Calculates the negative EBLO loss"""
    #reconstruction loss formula
    log_probability = distribution.log_prob(x)
    log_probability = torch.flatten(log_probability, start_dim=1)
    r_loss = -torch.sum(log_probability, dim=1)
    
    #KL divergence
    kl_loss = kl(mu, logvar)
    
    loss = kl_loss + r_loss
    
    loss = torch.mean(loss)
    
    return loss
    
    