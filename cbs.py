import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def gaussian_kernel_2d(sigma: float, device):
    """
    Build a 2D Gaussian kernel for given sigma.
    Kernel size = 2 * ceil(3*sigma) + 1 (standard choice).
    """
    if sigma <= 0:
        # Degenerate: delta kernel -> no blur
        k = torch.zeros(1, 1, 1, 1, device=device)
        k[0, 0, 0, 0] = 1.0
        return k

    kernel_size = max(3, int(2 * math.ceil(3 * sigma) + 1))
    coords = torch.arange(kernel_size, device=device) - kernel_size // 2
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    kernel = kernel.view(1, 1, kernel_size, kernel_size)
    return kernel


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """
    Apply depthwise Gaussian blur over channels.
    x: (B, C, H, W)
    """
    if sigma <= 0:
        return x

    b, c, h, w = x.shape
    device = x.device
    kernel = gaussian_kernel_2d(sigma, device=device)  # (1,1,k,k)
    kernel = kernel.repeat(c, 1, 1, 1)                 # (C,1,k,k)
    # Padding to keep size
    padding = kernel.shape[-1] // 2
    return F.conv2d(x, kernel, padding=padding, groups=c)


class CBSSmoother:
    """
    Forward hook object: applies Gaussian blur with current sigma
    on conv feature maps.
    """
    def __init__(self, sigma: float):
        self.sigma = sigma

    def __call__(self, module, inputs, output):
        # output: (B, C, H, W)
        return gaussian_blur(output, self.sigma)


def attach_cbs_hooks(model: nn.Module, initial_sigma: float):
    """
    Attach CBS smoothing hooks to all Conv2d layers in the model.
    Returns:
        smoother: CBSSmoother (shared state with sigma)
        handles: list of hook handles (so you can remove them later)
    """
    smoother = CBSSmoother(initial_sigma)
    handles = []

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            h = m.register_forward_hook(smoother)
            handles.append(h)

    return smoother, handles


class SigmaScheduler:
    """
    Simple sigma(t) = sigma0 * (std_factor ** (epoch // decay_every))
    """
    def __init__(self, initial_sigma: float, std_factor: float, decay_every: int):
        self.initial_sigma = initial_sigma
        self.std_factor = std_factor
        self.decay_every = max(1, decay_every)

    def sigma_at(self, epoch: int) -> float:
        # epoch is 0-based here
        step = epoch // self.decay_every
        return self.initial_sigma * (self.std_factor ** step)
