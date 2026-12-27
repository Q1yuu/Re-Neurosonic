
import argparse
import csv
import json
import time

from pathlib import Path
from dataclasses import asdict

import numpy as np
import torch

from Src.config import ExperimentConfig
from Src.neurosonic import NeuroSonic

from Src.dataset import CineBrainDataset

from Src.preprocessing import load_eeg_statistics

from Src.runtime import (
    resolve_device,
    seed_everything,
    collect_runtime_info,
    save_json
)

from Src.evaluate import (
    evaluate_model,
    summarize_evaluation,
    summarize_psd
)

from Src.perceptual_metrics import (
    VGGishEvaluator,
    compute_dnsmos,
    summarize_dnsmos
)

from Scripts.run_training import build_datasets


def load_model(config, checkpoint_path):

    state = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    if state["model_config"] != asdict(config.model):

        raise ValueError(
            "Model configuration mismatch"
        )

    model = NeuroSonic(
        **asdict(config.model)
    )

    model.load_state_dict(
        state["ema"]["model"]
    )

    model.eval()

    completed_epochs = state["epoch"]

    return model, completed_epochs


def build_test_dataset(
    config,
    synthetic=False
):

    if synthetic:

        if not config.experiment_name.endswith(
            "_debug"
        ):

            raise ValueError(
                "Synthetic evaluation requires "
                "a debug experiment"
            )

        _, dataset = build_datasets(
            config,
            synthetic=True
        )

        return dataset

    dataset_config = config.dataset

    report_path = (
        config.output_dir
        / "dataset_report_full.json"
    )

    if not report_path.exists():

        raise FileNotFoundError(
            "Dataset preparation report missing"
        )

    with report_path.open("r") as f:

        report = json.load(f)

    if report["dataset_revision"] != (
        dataset_config.revision
    ):

        raise ValueError(
            "Dataset revision mismatch"
        )

    if report["split"]["test"]["subjects"] != sorted(
        dataset_config.test_subjects
    ):

        raise ValueError(
            "Test subject mismatch"
        )

    mean = None
    std = None

    if dataset_config.normalization == "channelwise":

        mean, std = load_eeg_statistics(
            config.output_dir
            / "normalization.npz",

            expected_train_subjects=(
                dataset_config.train_subjects
            ),

            expected_revision=(
                dataset_config.revision
            )
        )

    project_root = (
        Path(__file__).resolve().parent.parent
    )

    return CineBrainDataset(
        data_root=(
            project_root
            / dataset_config.data_root
        ),
        subject_ids=dataset_config.test_subjects,
        eeg_mean=mean,
        eeg_std=std
    )


def save_records(records, path):

    path = Path(path)

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()
        writer.writerows(records)


def run_evaluation(
    config,
    checkpoint_path=None,
    device_name="auto",
    conditions=("matched",),
    max_samples=None,
    num_steps=None,
    batch_size=None,
    synthetic=False,
    use_fad=True,
    use_dnsmos=True,
    save_audio=False,
    evaluation_name="default"
):

    config.validate()

    device = resolve_device(device_name)

    seed_everything(
        config.inference.seed
    )

    if (
        not evaluation_name
        or Path(evaluation_name).name
        != evaluation_name
        or evaluation_name in (".", "..")
    ):

        raise ValueError(
            "Invalid evaluation name"
        )

    if checkpoint_path is None:

        checkpoint_path = (
            config.output_dir
            / "checkpoints"
            / "best.pt"
        )

    checkpoint_path = Path(checkpoint_path)

    model, completed_epochs = load_model(
        config,
        checkpoint_path
    )

    dataset = build_test_dataset(
        config,
        synthetic=synthetic
    )

    steps = (
        config.inference.num_steps
        if num_steps is None
        else num_steps
    )

    eval_batch = (
        config.inference.batch_size
        if batch_size is None
        else batch_size
    )

    output_dir = (
        config.output_dir
        / "evaluation"
        / evaluation_name
    )

    # Prevent accidental overwrite
    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    runtime_info = collect_runtime_info(
        device
    )

    runtime_info.update({
        "checkpoint": str(
            checkpoint_path.resolve()
        ),
        "checkpoint_epoch": completed_epochs,
        "synthetic_data": synthetic,
        "conditions": list(conditions),
        "num_steps": steps,
        "batch_size": eval_batch,
        "max_samples": max_samples,
        "use_fad": use_fad,
        "fad_backbone": (
            "vggish" if use_fad else None
        ),
        "use_dnsmos": use_dnsmos,
        "dnsmos_personalized": False
    })

    save_json(
        runtime_info,
        output_dir / "runtime_info.json"
    )

    config.save(
        output_dir / "experiment_config.json"
    )

    fad_evaluator = (
        VGGishEvaluator()
        if use_fad
        else None
    )

    summaries = []

    reference_embeddings = None

    start_time = time.perf_counter()

    # Evaluate one condition at a time
    for condition in conditions:

        condition_dir = (
            output_dir / condition
        )

        condition_dir.mkdir(
            exist_ok=False
        )

        result = evaluate_model(
            model,
            dataset,
            device=device,
            batch_size=eval_batch,
            num_steps=steps,
            condition=condition,
            seed=config.inference.seed,
            max_samples=max_samples
        )

        summary = summarize_evaluation(
            result
        )

        generated = result[
            "generated_audio"
        ]

        reference = result[
            "reference_audio"
        ]

        if use_fad:

            if reference_embeddings is None:

                reference_embeddings = (
                    fad_evaluator.extract_embeddings(
                        reference
                    )
                )

            generated_embeddings = (
                fad_evaluator.extract_embeddings(
                    generated
                )
            )

            from Src.metrics import frechet_distance

            summary["fad"] = frechet_distance(
                reference_embeddings,
                generated_embeddings
            )

            summary["fad_backbone"] = "vggish"

        if use_dnsmos:

            mos_scores = compute_dnsmos(
                generated,
                sample_rate=(
                    config.dataset.audio_sampling_rate
                )
            )

            summary["dnsmos"] = (
                summarize_dnsmos(mos_scores)
            )

            for i, record in enumerate(
                result["records"]
            ):

                for metric, values in (
                    mos_scores.items()
                ):

                    record[metric] = (
                        values[i].item()
                    )

        psd = summarize_psd(
            result,
            sample_rate=(
                config.dataset.audio_sampling_rate
            )
        )

        np.savez_compressed(
            condition_dir / "psd.npz",
            **psd
        )

        save_records(
            result["records"],
            condition_dir / "sample_metrics.csv"
        )

        save_json(
            summary,
            condition_dir / "summary.json"
        )

        if save_audio:

            torch.save(
                generated,
                condition_dir
                / "generated_audio.pt"
            )

            if not (
                output_dir
                / "reference_audio.pt"
            ).exists():

                torch.save(
                    reference,
                    output_dir
                    / "reference_audio.pt"
                )

        summaries.append(summary)

        print(
            json.dumps(summary, indent=4)
        )

        # Release waveform tensors
        del result
        del generated
        del reference

    report = {
        "experiment": config.experiment_name,
        "checkpoint_epoch": completed_epochs,
        "synthetic_data": synthetic,
        "results": summaries,
        "runtime_seconds": (
            time.perf_counter() - start_time
        )
    }

    save_json(
        report,
        output_dir / "evaluation_report.json"
    )

    print("Evaluation completed.")
    print("Outputs:", output_dir)

    return report


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        required=True
    )

    parser.add_argument(
        "--checkpoint",
        default=None
    )

    parser.add_argument(
        "--device",
        default="auto"
    )

    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=[
            "matched",
            "shuffled",
            "zero"
        ],
        default=["matched"]
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=None
    )

    parser.add_argument(
        "--num-steps",
        type=int,
        default=None
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None
    )

    parser.add_argument(
        "--synthetic",
        action="store_true"
    )

    parser.add_argument(
        "--skip-fad",
        action="store_true"
    )

    parser.add_argument(
        "--skip-dnsmos",
        action="store_true"
    )

    parser.add_argument(
        "--save-audio",
        action="store_true"
    )

    parser.add_argument(
        "--name",
        default="default"
    )

    args = parser.parse_args()

    config = ExperimentConfig.load(
        args.config
    )

    run_evaluation(
        config,

        checkpoint_path=args.checkpoint,

        device_name=args.device,

        conditions=args.conditions,

        max_samples=args.max_samples,

        num_steps=args.num_steps,

        batch_size=args.batch_size,

        synthetic=args.synthetic,

        use_fad=not args.skip_fad,

        use_dnsmos=not args.skip_dnsmos,

        save_audio=args.save_audio,

        evaluation_name=args.name
    )
