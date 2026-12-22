import torch

from .flow_matching import (
    broadcast_time,
    interpolate,
    sample_noise,
    sample_time,
    target_velocity,
    l1_velocity_loss
)


def clean_to_velocity(x_pred, zt, t):
    """
    Convert predicted clean audio into velocity.

    Paper reference:
        NeuroSonic, Section 2.2, Equation 11.

    x_pred: (B, T2)
    zt:     (B, T2)
    t:      (B,)

    Returns:
        Predicted velocity: (B, T2)
    """

    if x_pred.shape != zt.shape:
        raise ValueError(
            "Prediction and state shapes must match"
        )

    if not torch.isfinite(t).all():
        raise ValueError("Time must be finite")

    if (t < 0).any() or (t >= 1).any():
        raise ValueError(
            "Velocity conversion requires 0 <= t < 1"
        )

    # Perform sensitive arithmetic in at least FP32
    if x_pred.dtype in (
        torch.float16,
        torch.bfloat16
    ):
        x_pred = x_pred.float()

    if zt.dtype in (
        torch.float16,
        torch.bfloat16
    ):
        zt = zt.float()

    t = broadcast_time(t.float(), zt)

    v_pred = (
        (x_pred - zt) / (1.0 - t)
    )

    return v_pred

def neurosonic_loss(
    model,
    eeg,
    clean_audio,
    noise=None,
    t=None,
    time_eps=1e-3,
    return_details=False
):
    """
    NeuroSonic clean-state velocity objective.

    Paper reference:
        Equations 3 and 11.

    eeg:         (B, C, T1)
    clean_audio: (B, T2)
    """

    if clean_audio.ndim != 2:
        raise ValueError(
            "Audio must have shape (B, T2)"
        )

    batch_size = clean_audio.shape[0]

    # 1. Sample Gaussian noise
    if noise is None:
        noise = sample_noise(clean_audio)

    # 2. Sample flow time
    if t is None:
        t = sample_time(
            batch_size,
            device=clean_audio.device,
            dtype=torch.float32,
            time_eps=time_eps
        )

    # 3. Equation 3: corrupted acoustic state
    zt = interpolate(
        noise,
        clean_audio,
        t
    )

    # 4. Predict clean acoustic state
    x_pred = model(
        zt,
        t,
        eeg
    )

    # 5. Convert clean prediction to velocity
    v_pred = clean_to_velocity(
        x_pred,
        zt,
        t
    )

    # 6. Closed-form target velocity
    v_target = target_velocity(
        noise,
        clean_audio
    )

    # 7. Equation 11: L1 velocity objective
    loss = l1_velocity_loss(
        v_pred,
        v_target
    )

    if return_details:

        return loss, {
            "noise": noise,
            "t": t,
            "zt": zt,
            "x_pred": x_pred,
            "v_pred": v_pred,
            "v_target": v_target
        }

    return loss