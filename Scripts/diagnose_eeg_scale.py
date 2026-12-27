
import torch
from pathlib import Path

from Src.config import ExperimentConfig
from Src.inference import generate_audio
from Src.metrics import (
    log_spectral_distance,
    spectral_convergence
)
from Scripts.run_evaluation import (
    load_model,
    build_test_dataset
)


@torch.no_grad()
def main():

    config = ExperimentConfig.load(
        "Configs/cinebrain_full.json"
    )

    model, epoch = load_model(
        config,
        Path(
            "outputs/cinebrain_full/"
            "checkpoints/best.pt"
        )
    )

    model = model.cuda().eval()

    dataset = build_test_dataset(config)

    samples = [
        dataset[i] for i in range(4)
    ]

    eeg = torch.stack([
        s[0] for s in samples
    ]).cuda()

    audio = torch.stack([
        s[1] for s in samples
    ]).cuda()

    generator = torch.Generator().manual_seed(42)

    noise = torch.randn(
        audio.shape,
        generator=generator
    ).cuda()

    reference_rms = (
        audio.square().mean().sqrt().item()
    )

    print("Checkpoint epoch:", epoch)
    print("Reference RMS:", reference_rms)

    for scale in [
        0.0, 0.1, 0.25, 0.5,
        1.0, 2.0, 4.0
    ]:

        prediction = generate_audio(
            model,
            eeg * scale,
            audio_length=64000,
            num_steps=100,
            initial_noise=noise
        ).float()

        generated_rms = (
            prediction.square()
            .mean()
            .sqrt()
            .item()
        )

        lsd = log_spectral_distance(
            prediction, audio
        ).mean().item()

        sc = spectral_convergence(
            prediction, audio
        ).mean().item()

        print(
            f"EEG scale={scale:.2f} | "
            f"RMS={generated_rms:.6f} | "
            f"RMS ratio="
            f"{generated_rms/reference_rms:.4f} | "
            f"LSD={lsd:.4f} | "
            f"SC={sc:.4f}",
            flush=True
        )


if __name__ == "__main__":
    main()
