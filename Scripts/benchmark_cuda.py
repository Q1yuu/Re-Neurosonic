
import argparse
import time
import statistics

from dataclasses import asdict

import torch

from Src.config import NeuroSonicConfig
from Src.neurosonic import NeuroSonic
from Src.objectives import neurosonic_loss


def report_memory():
    gib = 1024 ** 3

    print(
        "Peak allocated VRAM:",
        f"{torch.cuda.max_memory_allocated() / gib:.3f} GiB"
    )

    print(
        "Peak reserved VRAM:",
        f"{torch.cuda.max_memory_reserved() / gib:.3f} GiB"
    )


def benchmark(
    batch_size=1,
    precision="bf16",
    num_steps=10
):

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    if batch_size <= 0 or num_steps <= 0:
        raise ValueError("Invalid benchmark configuration")

    use_bf16 = precision == "bf16"

    if use_bf16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is unsupported")

    device = torch.device("cuda")

    torch.manual_seed(42)

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("Precision:", precision)
    print("Batch size:", batch_size)

    torch.cuda.reset_peak_memory_stats()

    # 1. Paper-scale model
    config = NeuroSonicConfig(
        eeg_channels=64,
        eeg_patch_size=40,
        audio_patch_size=640,

        hidden_dim=1024,
        num_heads=16,
        num_blocks=16,
        expansion_ratio=4,

        frequency_dim=256,

        max_eeg_tokens=100,
        max_audio_tokens=100,

        dropout_start=4,
        dropout_end=12
    )

    model = NeuroSonic(
        **asdict(config)
    ).to(device)

    model.train()

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    print("Model parameters:", f"{parameter_count:,}")

    # 2. Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-2,
        foreach=False
    )

    # 3. Synthetic pairs with real-data shapes
    eeg_data = torch.randn(
        10, 64, 4000
    )

    audio_data = (
        torch.randn(10, 64000) * 0.05
    )

    step_times = []
    forward_times = []
    backward_times = []
    optimizer_times = []

    # 4. Training benchmark
    for step in range(num_steps):

        indices = (
            torch.arange(batch_size)
            + step * batch_size
        ) % len(eeg_data)

        eeg = eeg_data[indices].to(device)
        audio = audio_data[indices].to(device)

        optimizer.zero_grad(set_to_none=True)

        torch.cuda.synchronize()
        start = time.perf_counter()

        # Forward pass with mixed precision
        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=use_bf16
        ):
            loss = neurosonic_loss(
                model,
                eeg,
                audio,
                time_eps=1e-3
            )

        torch.cuda.synchronize()
        forward_end = time.perf_counter()

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss")

        # Backward pass
        loss.backward()

        torch.cuda.synchronize()
        backward_end = time.perf_counter()

        # Gradient monitoring (no clipping)
        grad_norm = torch.nn.utils.get_total_norm(
            [
                p.grad
                for p in model.parameters()
                if p.grad is not None
            ],
            norm_type=2.0,
            error_if_nonfinite=True
        )

        torch.cuda.synchronize()
        optimizer_start = time.perf_counter()

        # Optimizer update
        optimizer.step()

        torch.cuda.synchronize()
        end = time.perf_counter()

        forward_times.append(
            forward_end - start
        )

        backward_times.append(
            backward_end - forward_end
        )

        optimizer_times.append(
            end - optimizer_start
        )

        step_times.append(end - start)

        print(
            f"Step {step + 1}/{num_steps} | "
            f"Loss/point: {loss.item() / 64000:.6f} | "
            f"Grad norm: {grad_norm.item():.3e} | "
            f"Time: {end - start:.3f}s",
            flush=True
        )

    # 5. Exclude initial warm-up steps
    warmup = min(2, num_steps - 1)

    mean_step = statistics.mean(
        step_times[warmup:]
    )

    print("\n--- Benchmark Results ---")

    print(
        "Mean forward time:",
        f"{statistics.mean(forward_times[warmup:]):.3f}s"
    )

    print(
        "Mean backward time:",
        f"{statistics.mean(backward_times[warmup:]):.3f}s"
    )

    print(
        "Mean optimizer time:",
        f"{statistics.mean(optimizer_times[warmup:]):.3f}s"
    )

    print(
        "Mean step time:",
        f"{mean_step:.3f}s"
    )

    print(
        "Throughput:",
        f"{batch_size / mean_step:.3f} samples/s"
    )

    report_memory()

    print("GPU benchmark completed.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1
    )

    parser.add_argument(
        "--precision",
        choices=["fp32", "bf16"],
        default="bf16"
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=10
    )

    args = parser.parse_args()

    try:
        benchmark(
            batch_size=args.batch_size,
            precision=args.precision,
            num_steps=args.steps
        )

    except torch.cuda.OutOfMemoryError:
        print("CUDA OUT OF MEMORY")
        report_memory()
        raise SystemExit(1)
