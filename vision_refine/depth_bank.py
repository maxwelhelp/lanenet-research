"""A gated DeltaLoop bank over P4 depth slots at each image position."""
from math import sqrt

import torch
from torch import nn

from .refiner import DeltaBlock


class SpatialDepthBank(nn.Module):
    constant_gates = False

    def __init__(self, width, write_back):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.receive = nn.Parameter(torch.empty(3, width))
        nn.init.normal_(self.receive, std=0.02)
        self.read_gate = nn.Linear(width, width)
        nn.init.zeros_(self.read_gate.weight)
        nn.init.constant_(self.read_gate.bias, 2.0)
        self.write_back = write_back
        if write_back:
            self.send = nn.Parameter(torch.zeros(2, width))
            self.project = nn.Linear(width, width, bias=False)
            nn.init.eye_(self.project.weight)
            self.write_gate = nn.Linear(width, width)
            nn.init.zeros_(self.write_gate.weight)
            nn.init.constant_(self.write_gate.bias, 2.0)
            self.gamma = nn.Parameter(torch.full((width,), 0.1))
        self.scale = 1 / sqrt(width)
        self.disable_write = False
        self.uniform_read = False

    def weights(self, slots, query):
        keys = self.norm(slots)
        return (torch.einsum("bstd,d->bst", keys, query) * self.scale).softmax(1)

    def read(self, anchor, slots, role):
        weights = (1 / slots.shape[1] if self.uniform_read else
                   self.weights(slots, self.receive[role]).unsqueeze(-1))
        # Preserve the pretrained anchor when the bank contains no corrections.
        differences = torch.cat((slots[:, :1] - anchor.unsqueeze(1), slots[:, 1:]), dim=1)
        update = (weights * differences).sum(dim=1) * slots.shape[1]
        gate = 1.0 if self.constant_gates else self.read_gate(update).sigmoid() / 0.8807970779778823
        return anchor + gate * update

    def write(self, slots, delta, role):
        if self.write_back and not self.disable_write:
            weights = self.weights(slots, self.send[role])
            gate = 0.8807970779778823 if self.constant_gates else self.write_gate(delta).sigmoid()
            correction = self.gamma * gate * self.project(delta)
            slots = slots + weights.unsqueeze(-1) * correction.unsqueeze(1)
        return torch.cat((slots, delta.unsqueeze(1)), dim=1)


class DepthRefiner(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        self.steps = cfg.steps
        self.cfg = cfg
        self.operator = DeltaBlock(width, cfg)
        self.bank = SpatialDepthBank(width, write_back=cfg.bank == "scatter")

    def forward(self, image):
        if self.steps == 0:
            return image
        anchor = image.flatten(2).transpose(1, 2)
        slots = anchor.unsqueeze(1)
        for step in range(self.steps):
            read = self.bank.read(anchor, slots, step).transpose(1, 2).reshape_as(image)
            delta, _, _ = self.operator(image, read)
            slots = self.bank.write(slots, delta.flatten(2).transpose(1, 2), step)
        return self.bank.read(anchor, slots, 2).transpose(1, 2).reshape_as(image)
