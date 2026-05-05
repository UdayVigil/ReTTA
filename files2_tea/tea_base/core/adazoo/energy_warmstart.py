from copy import deepcopy
import torch
import torch.nn as nn

from core.param import load_model_and_optimizer, copy_model_and_optimizer
from core.adazoo.energy import EnergyModel


def sample_q_warmstart(f, x_test, n_steps, sgld_lr, sgld_std):
    """SGLD warm-started from x_test instead of replay buffer."""
    f.eval()
    x_k = torch.autograd.Variable(x_test.clone(), requires_grad=True)
    for k in range(n_steps):
        f_prime = torch.autograd.grad(f(x_k)[0].sum(), [x_k], retain_graph=True)[0]
        x_k.data += sgld_lr * f_prime + sgld_std * torch.randn_like(x_k)
    f.train()
    return x_k.detach()


class EnergyWarmstart(nn.Module):
    def __init__(self, model, optimizer, steps=1, episodic=False,
                 sgld_steps=20, sgld_lr=0.1, sgld_std=0.01,
                 n_classes=10, im_sz=32, n_ch=3, logger=None):
        super().__init__()
        self.energy_model = EnergyModel(model)
        self.optimizer = optimizer
        self.steps = steps
        self.episodic = episodic
        self.sgld_steps = sgld_steps
        self.sgld_lr = sgld_lr
        self.sgld_std = sgld_std
        self.model_state, self.optimizer_state = \
            copy_model_and_optimizer(self.energy_model, self.optimizer)
        self.logger = logger

    def forward(self, x, if_adapt=True, **kwargs):
        if self.episodic:
            self.reset()
        if if_adapt:
            for _ in range(self.steps):
                outputs = forward_and_adapt(x, self.energy_model, self.optimizer,
                                            self.sgld_steps, self.sgld_lr, self.sgld_std)
        else:
            self.energy_model.eval()
            with torch.no_grad():
                outputs = self.energy_model.classify(x)
        return outputs

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.energy_model, self.optimizer,
                                 self.model_state, self.optimizer_state)


@torch.enable_grad()
def forward_and_adapt(x, energy_model, optimizer, sgld_steps, sgld_lr, sgld_std):
    # warm-start SGLD from x_test — only line different from TEA
    x_fake = sample_q_warmstart(energy_model, x, sgld_steps, sgld_lr, sgld_std)

    out_real = energy_model(x)
    energy_real = out_real[0].mean()
    energy_fake = energy_model(x_fake)[0].mean()

    loss = -(energy_real - energy_fake)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return energy_model.classify(x)
