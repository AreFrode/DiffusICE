# Abstract class for a base VAE
from torch import nn
from abc import abstractmethod

class BaseVAE(nn.Module):
    def __init__(self):
        super(BaseVAE, self).__init__()

    def encode(self, x):
        raise NotImplementedError

    def decode(self, x):
        raise NotImplementedError

    @abstractmethod
    def forward(self, x):
        pass

    @abstractmethod
    def loss_function(self, *inputs, **kwargs):
        pass