import torch

# 生成与目标音频具有相同 shape 的 Gaussian noise
def sample_noise(x1):
    return torch.randn_like(x1)


# 为 batch 中每个 sample 生成独立的 flow time
def sample_time(batch_size):
    return torch.rand(batch_size)


def interpolate(x0, x1, t):
    """
    Construct an intermediate state along a linear flow path.

    Parameters
    x0 : torch.Tensor / Initial Gaussian noise of shape (B, C, T).
    x1 : torch.Tensor / Target audio of shape (B, C, T).
    t : torch.Tensor / Flow time of shape (B,).

    Returns
    torch.Tensor / Intermediate state of shape (B, C, T).
    """
    t = t.unsqueeze(-1).unsqueeze(-1)

    xt = (1 - t) * x0 + t * x1

    return xt

def target_velocity(x0, x1):

    return x1 - x0

