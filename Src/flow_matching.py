import torch

def sample_noise(x1):
    return torch.randn_like(x1)

def sample_time(
    batch_size,
    device=None,
    dtype=torch.float32,
    time_eps=0.0
):
    """
    Sample flow times.

    With time_eps > 0:
        t ~ Uniform(0, 1 - time_eps)
    """

    if not 0.0 <= time_eps < 1.0:
        raise ValueError("Invalid time_eps")

    return torch.rand(
        batch_size,
        device=device,
        dtype=dtype
    ) * (1.0 - time_eps)


def target_velocity(x0, x1):

    return x1 - x0


def flow_matching_loss(v_pred, v_target):

    if v_pred.shape != v_target.shape:
        raise ValueError(
            "Velocity shapes must match"
        )

    return (
        (v_pred - v_target).square().mean()
    )


def l1_velocity_loss(v_pred, v_target):
    """
    Batch mean of per-sample L1 norms.
    """

    if v_pred.shape != v_target.shape:
        raise ValueError(
            "Velocity shapes must match"
        )

    error = (v_pred - v_target).abs()

    sample_loss = error.flatten(
        start_dim=1
    ).sum(dim=1)

    return sample_loss.mean()

def broadcast_time(t, reference):
    """
    Reshape flow time for broadcasting.

    t:         (B,)
    reference: (B, ...)
    """

    if reference.ndim < 2:
        raise ValueError("Expected batched data")

    if t.ndim != 1:
        raise ValueError("Time must have shape (B,)")

    if t.shape[0] != reference.shape[0]:
        raise ValueError("Batch sizes must match")

    return t.reshape(
        t.shape[0],
        *([1] * (reference.ndim - 1))
    )

def interpolate(x0, x1, t):
    """
    Linear flow-matching interpolation.
    """

    if x0.shape != x1.shape:
        raise ValueError(
            "Source and target shapes must match"
        )

    t = broadcast_time(t, x1)

    return (1.0 - t) * x0 + t * x1


