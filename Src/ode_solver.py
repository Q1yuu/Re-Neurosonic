import torch
from .objectives import clean_to_velocity


@torch.no_grad()
def euler_solver(model, x0, num_steps=100):
    """
    Generate data using Euler integration.

    Args:
        model: Trained velocity prediction network.
        x0: Initial state with shape (B, C, T).
        num_steps: Number of integration steps.

    Returns:
        Generated state at t = 1.
    """

    if num_steps < 1:
        raise ValueError("num_steps must be positive")

    x = x0.clone()
    batch_size = x.shape[0]
    dt = 1.0 / num_steps

    for step in range(num_steps):

        t = torch.full(
            (batch_size,),
            step * dt,
            device=x.device,
            dtype=x.dtype
        )

        v = model(x, t)

        x = x + dt * v

    return x

@torch.no_grad()
def heun_solver(model, x0, num_steps=100):
    """
    Generate data using Heun integration.
    v1 = model(x, t)

    x_temp = x + dt * v1

    v2 = model(x_temp, t_next)

    x = x + dt * (v1 + v2) / 2
    """

    if num_steps < 1:
        raise ValueError("num_steps must be positive")

    x = x0.clone()
    batch_size = x.shape[0]
    dt = 1.0 / num_steps

    for step in range(num_steps):

        # 1. Current flow time
        t = torch.full(
            (batch_size,),
            step * dt,
            device=x.device,
            dtype=x.dtype
        )

        # 2. Initial velocity
        v1 = model(x, t)

        # 3. Provisional state
        x_temp = x + dt * v1

        # 4. Next flow time
        t_next = torch.full(
            (batch_size,),
            (step + 1) * dt,
            device=x.device,
            dtype=x.dtype
        )

        # 5. Endpoint velocity
        v2 = model(x_temp, t_next)

        # 6. Corrected state
        x = x + dt * (v1 + v2) / 2

    return x

@torch.no_grad()
def conditional_heun_solver(
    model,
    x0,
    condition,
    num_steps=100
):
    """
    Generate samples conditioned on external information.
    """

    def velocity_fn(x, t):
        return model(x, t, condition)

    return heun_solver(
        velocity_fn,
        x0,
        num_steps=num_steps
    )

@torch.no_grad()
def neurosonic_heun_solver(
    model,
    z0,
    eeg,
    num_steps=100
):
    """
    NeuroSonic fixed-step Heun integration.

    The final interval uses an Euler update,
    implemented directly as clean-state prediction.

    z0:  (B, T2)
    eeg: (B, C, T1)

    Returns:
        Generated clean audio: (B, T2)
    """

    if num_steps < 1:
        raise ValueError(
            "num_steps must be positive"
        )

    if z0.ndim != 2:
        raise ValueError(
            "Expected audio shape (B, T2)"
        )

    if eeg.shape[0] != z0.shape[0]:
        raise ValueError(
            "Batch sizes must match"
        )

    if model.training:
        raise ValueError(
            "Call model.eval() before inference"
        )

    z = z0.clone()
    batch_size = z.shape[0]

    dt = 1.0 / num_steps

    for step in range(num_steps):

        t = torch.full(
            (batch_size,),
            step * dt,
            device=z.device,
            dtype=torch.float32
        )

        # Predict clean audio
        x_pred = model(
            z,
            t,
            eeg
        )

        # Final interval: Euler endpoint update
        if step == num_steps - 1:
            z = x_pred
            break

        # Heun predictor
        v1 = clean_to_velocity(
            x_pred,
            z,
            t
        )

        z_temp = z + dt * v1

        # Endpoint time
        t_next = torch.full(
            (batch_size,),
            (step + 1) * dt,
            device=z.device,
            dtype=torch.float32
        )

        # Heun corrector
        x_pred_next = model(
            z_temp,
            t_next,
            eeg
        )

        v2 = clean_to_velocity(
            x_pred_next,
            z_temp,
            t_next
        )

        z = z + dt * (v1 + v2) / 2.0

    return z