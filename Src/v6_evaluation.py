"""Stage 01 descriptive reporting. Protocol parity is unresolved, even inside a band."""
import math
from decimal import Decimal
from statistics import fmean, stdev

import numpy as np

from .metrics import frechet_distance
from .perceptual_metrics import compute_dnsmos
from .runtime import save_json
from .v6 import LEARNED_ENDPOINT

# NeuroSonic v1, Cine / Ours, Tables 1 and 2. Timing is separate.
TARGETS = dict(fad=39.06, lsd=14.24, sc=0.64, sig=1.95, bak=1.64, ovrl=1.44)


def compare(metrics):
    """Symmetric numeric diagnostics only. Decimal keeps inclusive boundary values."""
    rows = {}
    for key, target in TARGETS.items():
        value = metrics.get(key)
        error = None
        if value is not None:
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite {key}")
            p = Decimal(str(target))
            error = (Decimal(str(value)) - p) / abs(p)
        rows[key] = dict(target=target, value=value,
                         relative_error=float(error) if error is not None else None,
                         within_5pct_numeric_only=(abs(error) <= Decimal("0.05")
                                                   if error is not None else None))
    return rows


def distribution(values):
    values = list(values)
    if not values or not all(map(math.isfinite, values)):
        raise ValueError("Expected finite, nonempty measurements")
    return dict(n=len(values), mean=fmean(values),
                std=stdev(values) if len(values) > 1 else None)


def summarize_runs(runs):
    """Summarize independent input rows without inferring the paper's SD unit."""
    runs = list(runs)
    quality = {key: distribution(r[key] for r in runs) for key in TARGETS}
    return dict(unit="supplied run estimates", quality=quality,
                comparison=compare({k: row["mean"] for k, row in quality.items()}),
                protocol_status="BLOCKED", accepted=None,
                caveat="Exact folds, preprocessing, metric settings and SD unit unverified.")


def score(result, pairs, evaluator):
    """Augment the shared matched evaluation without pooling clips into fake repeats."""
    ref, pred = result["reference_audio"], result["generated_audio"]
    records = [dict(r) for r in result["records"]]
    if (result["condition"] != "matched" or result["num_steps"] != 100
            or ref.shape != pred.shape or ref.shape != (len(pairs), 64000)
            or len(records) != len(pairs) or not records):
        raise ValueError("Expected aligned four-second CineBrain waveforms and records")
    for i, (r, pair) in enumerate(zip(records, pairs)):
        if r["sample_index"] != i or r["condition"] != "matched":
            raise ValueError("Unexpected sample order or condition")
        r["subject_id"], r["eeg_id"], r["audio_id"] = map(int, pair)

    # Extract in chunks as in finish_v4/v5. Pool features before computing FAD.
    def embeddings(audio):
        return np.concatenate([evaluator.extract_embeddings(batch)
                               for batch in audio.split(16)], axis=0)

    a, b = embeddings(ref), embeddings(pred)
    if a.shape != b.shape:
        raise ValueError("Reference and generated feature counts disagree")
    fad = frechet_distance(a, b)
    for label, audio in (("gt_", ref), ("", pred)):
        for key, scores in compute_dnsmos(audio).items():
            for record, value in zip(records, scores.tolist(), strict=True):
                record[label + key] = value

    dns = ("sig", "bak", "ovrl", "p808")
    gt = {k: distribution(r["gt_" + k] for r in records) for k in dns}
    clip = {k: distribution(r[k] for r in records) for k in ("lsd", "sc", *dns)}
    metrics = {k: row["mean"] for k, row in clip.items()}
    metrics.update(fad=fad, inference_seconds=result["total_generation_seconds"] / len(records))
    return dict(records=records, clip_statistics=clip, metrics=metrics, gt_dnsmos=gt,
                summary=summarize_runs([metrics]), endpoint=LEARNED_ENDPOINT,
                embedding_counts=dict(reference=len(a), generated=len(b)),
                num_steps=result["num_steps"], seed=result["seed"], batch_size=result["batch_size"])


def save_report(report, folder):
    """Save the paired reference control separately, without rerunning DNSMOS."""
    folder.mkdir(parents=True, exist_ok=False)
    keys = ("subject_id", "eeg_id", "audio_id", "gt_sig", "gt_bak", "gt_ovrl", "gt_p808")
    control = dict(gt_dnsmos=report["gt_dnsmos"],
                   records=[{k: r[k] for k in keys} for r in report["records"]])
    save_json(control, folder / "reference_dnsmos.json")
    save_json(report, folder / "report.json")
