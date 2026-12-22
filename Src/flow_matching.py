import torch

def sample_noise(x1):
    return torch.randn_like(x1)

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


def flow_matching_loss(v_pred, v_target):
    """
    Compute the mean squared velocity prediction error.
    """
    error = v_pred - v_target
    squared_error = torch.square(error)
    sample_loss = squared_error.mean(dim=(1, 2))

    return sample_loss.mean()


def l1_velocity_loss(v_pred, v_target):
    """
    Compute the batch-averaged L1 velocity error.

    Inputs: (B, C, T)
    Output: Scalar tensor
    """
    error = v_pred - v_target
    absolute_error = torch.abs(error)
    sample_loss = absolute_error.sum(dim=(1, 2))

    return sample_loss.mean()


