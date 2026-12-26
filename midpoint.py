"""Candidate architecture and scale-aware objective for midpoint experiments."""

import torch
from torch import nn


def mlp(width, hidden=64, depth=2):
    layers = []
    for _ in range(depth):
        layers.extend([nn.Linear(width, hidden), nn.ReLU()])
        width = hidden
    return nn.Sequential(*layers, nn.Linear(width, 4))


def training_scales(residuals):
    """RMS vector error of each baseline, estimated on training rows only."""
    return (
        residuals.square()
        .reshape(-1, 2, 2)
        .sum(-1)
        .mean(0)
        .sqrt()
        .clamp_min(1e-8)
        .repeat_interleave(2)
    )


def objective(prediction, target, scales):
    """Mean normalized squared vector error across samples and the two tasks."""
    return ((prediction - target) / scales).square().sum(-1).mean() / 2


def benchmark(width, epochs=20, batch=256):
    from time import perf_counter

    # Synthetic, GPU-resident data. Both targets are four-dimensional.
    x = torch.randn(12491, width, device="cuda")
    y = torch.randn(12491, 4, device="cuda")
    scales = training_scales(y)
    model = mlp(width).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=0.001, fused=True)

    def epoch():
        for ids in torch.randperm(len(x), device="cuda").split(batch):
            opt.zero_grad(set_to_none=True)
            loss = objective(model(x[ids]), y[ids], scales)
            loss.backward()
            opt.step()

    for _ in range(3):
        epoch()
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(epochs):
        epoch()
    torch.cuda.synchronize()
    return (perf_counter() - start) / epochs


if __name__ == "__main__":
    torch.manual_seed(42)
    print(torch.cuda.get_device_name(), torch.__version__)
    for width in [6, 14]:
        print(width, benchmark(width), "seconds/epoch")
