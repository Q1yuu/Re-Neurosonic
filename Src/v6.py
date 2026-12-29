"""Stage 01 inference. Training uses the existing Src.objectives.neurosonic_loss."""
import torch

from .objectives import clean_to_velocity
from .ode_solver import heun_solver, neurosonic_heun_solver

LEARNED_ENDPOINT = "99 Heun intervals + final Euler clean prediction (assumption)"


@torch.no_grad()
def generate(model, eeg, noise, *, steps=100, terminal_velocity=None):
    """Integrate the clean-state field with exact interior denominators.

    For a known finite extension, terminal_velocity(predicted_state, eeg)
    supplies the slope at t=1 to the last Heun corrector. The paper does
    not supply one for the learned model. In that case retain the audited
    base endpoint convention, in which the final Euler update equals X_hat.
    """
    if model.training or noise.ndim != 2 or len(eeg) != len(noise):
        raise ValueError("Expected an eval model and matched EEG and waveform batches")
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("Expected a positive number of intervals")
    z0 = noise.float()
    if terminal_velocity is None:
        result = neurosonic_heun_solver(model, z0, eeg, num_steps=steps)
    else:
        def field(z, t):
            # The fixed grid supplies one common time across the entire batch.
            if t[0].item() == 1.:
                slope = terminal_velocity(z, eeg)
                if slope.shape != z.shape:
                    raise ValueError("Terminal velocity must have the waveform shape")
                return slope
            return clean_to_velocity(model(z, t, eeg), z, t)

        result = heun_solver(field, z0, num_steps=steps)
    if not torch.isfinite(result).all():
        raise FloatingPointError("Nonfinite reconstruction")
    return result
