
import torch

from pathlib import Path

from Src.config import ExperimentConfig

from Scripts.run_evaluation import (
    load_model,
    build_test_dataset
)


@torch.no_grad()
def main():

    torch.manual_seed(42)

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
        dataset[i]
        for i in range(10)
    ]

    eeg = torch.stack([
        s[0] for s in samples
    ]).cuda()

    audio = torch.stack([
        s[1] for s in samples
    ]).cuda()

    noise = torch.randn_like(audio)

    silence_mae = audio.abs().mean().item()

    reference_rms = (
        audio.square().mean().sqrt().item()
    )

    print("Checkpoint epoch:", epoch)
    print("Reference RMS:", reference_rms)
    print("Silence baseline MAE:", silence_mae)

    times = [
        0.0,
        0.25,
        0.5,
        0.75,
        0.9,
        0.95,
        0.98,
        0.99,
        0.998
    ]

    for time_value in times:

        t = torch.full(
            (len(audio),),
            time_value,
            device="cuda"
        )

        z = (
            t[:, None] * audio
            + (1 - t[:, None]) * noise
        )

        for condition, condition_eeg in [
            ("matched", eeg),
            ("shuffled", eeg.roll(1, dims=0)),
            ("zero", torch.zeros_like(eeg))
        ]:

            pred = model(
                z,
                t,
                condition_eeg
            ).float()

            mae = (
                pred - audio
            ).abs().mean().item()

            rms = (
                pred.square()
                .mean()
                .sqrt()
                .item()
            )

            improvement = (
                1 - mae / silence_mae
            ) * 100

            print(
                f"t={time_value:.3f} | "
                f"{condition:8s} | "
                f"MAE={mae:.6f} | "
                f"RMS={rms:.6f} | "
                f"vs silence={improvement:+.2f}%",
                flush=True
            )


if __name__ == "__main__":

    main()
