"""CineBrain Stage 01. No arguments runs a read-only preflight."""
import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from Scripts.run_training import build_dataloaders, build_datasets
from Src.config import ExperimentConfig
from Src.neurosonic import NeuroSonic
from Src.runtime import collect_runtime_info, resolve_device, save_json, seed_everything
from Src.train import fit
from Src.v6 import LEARNED_ENDPOINT

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Configs/cinebrain_full.json"
CONFIG = ROOT / "Configs/cinebrain_v6.json"


def load_config(path=CONFIG):
    """Use the audited full path. Only experiment and output names may differ."""
    if set(json.loads(Path(path).read_text())) != set(json.loads(SOURCE.read_text())):
        raise ValueError("Unexpected or missing Stage 01 config sections")
    c = ExperimentConfig.load(path)
    base = ExperimentConfig.load(SOURCE)
    if (c.experiment_name != "cinebrain_v6" or c.output_root != "outputs"
            or c.training.checkpoint_dir != "outputs/cinebrain_v6/checkpoints"
            or c.output_dir != ROOT / "outputs/cinebrain_v6"):
        raise ValueError("Expected an isolated V6 output directory")
    if (c.dataset != base.dataset or c.model != base.model or c.inference != base.inference
            or replace(c.training, checkpoint_dir=base.training.checkpoint_dir) != base.training):
        raise ValueError("Stage 01 must preserve the audited full configuration")
    if (c.training.epochs, c.training.batch_size, c.inference.num_steps) != (400, 32, 100):
        raise ValueError("Expected 400 epochs, batch 32 and 100 solver intervals")
    return c


def missing_inputs(source):
    root = ROOT / source.dataset.data_root
    subjects = (source.dataset.train_subjects + source.dataset.val_subjects
                + source.dataset.test_subjects)
    required = [root / "eeg_audio_paired/all_subjects_pairs.npz",
                root / "audio/pcm16k_wav.tar",
                source.output_dir / "normalization.npz",
                source.output_dir / "dataset_report_full.json"]
    required.extend(root / f"eeg/sub-{s:04d}_EEG_merged.tar" for s in subjects)
    return [p for p in required if not p.is_file()]


def train(c, train_data, val_data, device):
    loaders = build_dataloaders(c, train_data, val_data, device)
    c.output_dir.mkdir(parents=True, exist_ok=False)
    c.save(c.output_dir / "experiment_config.json")
    save_json(collect_runtime_info(device), c.output_dir / "runtime_info.json")
    model = NeuroSonic(**asdict(c.model))
    # Shared fit and validate both use Src.objectives.neurosonic_loss (Eqs. 3, 11).
    # FP32 training times lie in [0, 1-time_eps), with no denominator floor.
    training = replace(c.training, checkpoint_dir=str(c.output_dir / "checkpoints"))
    _, _, history = fit(model, *loaders, c.model, training, device=device)
    save_json(history, c.output_dir / "training_history.json")


def evaluate(c, source, device):
    """One validation-selected EMA checkpoint, all matched test pairs, no tuning."""
    from Scripts.run_evaluation import build_test_dataset, load_model
    from Src.evaluate import evaluate_model
    from Src.perceptual_metrics import VGGishEvaluator
    from Src.v6_evaluation import score, save_report

    if ExperimentConfig.load(c.output_dir / "experiment_config.json") != c:
        raise ValueError("Saved V6 configuration differs")
    folder = c.output_dir / "evaluation"
    if folder.exists():
        raise FileExistsError(folder)
    data = build_test_dataset(source)
    if len(data) != 5400 or set(data.pairs[:, 0]) != set(c.dataset.test_subjects):
        raise ValueError("Unexpected held-out sample set")
    checkpoint = c.output_dir / "checkpoints/best.pt"
    model, epoch = load_model(c, checkpoint)
    # Shared evaluate_model uses the same unfloored neurosonic_heun_solver
    # as generate(..., terminal_velocity=None), including the final Euler step.
    result = evaluate_model(model, data, device=device, condition="matched",
                            batch_size=c.inference.batch_size, seed=c.inference.seed,
                            num_steps=c.inference.num_steps)
    report = score(result, data.pairs, VGGishEvaluator())
    report.update(runtime=collect_runtime_info(device), checkpoint=str(checkpoint),
                  epoch=epoch, dataset_revision=c.dataset.revision)
    save_report(report, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--device", default="cpu")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--train", action="store_true")
    actions.add_argument("--evaluate", action="store_true")
    actions.add_argument("--dry-run", action="store_true", help="Read-only preflight (default)")
    args = parser.parse_args()
    c = load_config(args.config)
    source = ExperimentConfig.load(SOURCE)
    print(c.experiment_name, "400 epochs, batch 32, AdamW, cosine, EMA, velocity L1")
    print("Learned endpoint:", LEARNED_ENDPOINT)
    missing = missing_inputs(source)
    for path in missing:
        print("Missing:", path)
    if not (args.train or args.evaluate):
        print("Preflight only. No training or output writes.")
        return
    if missing:
        parser.error("Full CineBrain preparation is unavailable")
    if Path.cwd().resolve() != ROOT:
        parser.error("Run from the repository root")
    seed_everything(c.training.seed)
    device = resolve_device(args.device)
    if args.evaluate:
        evaluate(c, source, device)
    else:
        # Read existing full preparation only. Never write into the source experiment.
        train_data, val_data = build_datasets(source)
        if (len(train_data), len(val_data)) != (21600, 5400):
            raise ValueError("Unexpected CineBrain split sizes")
        train(c, train_data, val_data, device)


if __name__ == "__main__":
    main()
