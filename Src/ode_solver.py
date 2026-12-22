import torch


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