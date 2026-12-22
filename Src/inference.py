import torch

from .ode_solver import neurosonic_heun_solver


@torch.no_grad()
def generate_audio(
    model,
    eeg,
    audio_length,
    num_steps=100,
    initial_noise=None
):
    """
    Generate audio conditioned on EEG.

    No ground-truth audio is required.
    """

    if audio_length <= 0:
        raise ValueError(
            "audio_length must be positive"
        )

    parameter = next(model.parameters())

    eeg = eeg.to(
        device=parameter.device,
        dtype=parameter.dtype
    )

    batch_size = eeg.shape[0]

    if initial_noise is None:

        initial_noise = torch.randn(
            batch_size,
            audio_length,
            device=parameter.device,
            dtype=parameter.dtype
        )

    else:

        if initial_noise.shape != (
            batch_size,
            audio_length
        ):
            raise ValueError(
                "Unexpected noise shape"
            )

        initial_noise = initial_noise.to(
            device=parameter.device,
            dtype=parameter.dtype
        )

    was_training = model.training

    model.eval()

    try:

        generated_audio = neurosonic_heun_solver(
            model,
            initial_noise,
            eeg,
            num_steps=num_steps
        )

    finally:

        model.train(was_training)

    return generated_audio