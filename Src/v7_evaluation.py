"""Diagnostic generation scores. No test-set selection or paper acceptance here."""

from pathlib import Path

import numpy as np
import torch

from .metrics import frechet_distance, log_spectral_distance, spectral_convergence
from .perceptual_metrics import VGGishEvaluator, compute_dnsmos


def rms(x):
    return x.float().square().mean(dim=-1).sqrt()


def spectral(prediction, reference):
    values = {
        "lsd": log_spectral_distance(prediction, reference),
        "sc": spectral_convergence(prediction, reference),
        "mae": (prediction - reference).abs().mean(-1),
        "rms": rms(prediction),
        "target_rms": rms(reference),
        "peak": prediction.abs().amax(-1),
    }
    if not all(v.isfinite().all() for v in values.values()):
        raise FloatingPointError("Nonfinite generation diagnostic")
    return {k: v.detach().cpu().tolist() for k, v in values.items()}


def perceptual(reference, prediction):
    """Require both real local backends. Do not fetch assets or replace failed metrics."""
    cache = Path(torch.hub.get_dir())
    dns = Path.home() / ".torchmetrics/DNSMOS/DNSMOS"
    required = [
        cache / "harritaylor_torchvggish_master/hubconf.py",
        cache / "checkpoints/vggish-10086976.pth",
        cache / "checkpoints/vggish_pca_params-970ea276.pth",
        dns / "sig_bak_ovr.onnx",
        dns / "model_v8.onnx",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    enc = VGGishEvaluator()
    enc.encoder.model.to("cpu")
    enc.encoder.device = enc.encoder.model.device = torch.device("cpu")
    a, b = (enc.extract_embeddings(x.cpu()) for x in (reference, prediction))
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid feature sets")
    dns_scores = compute_dnsmos(torch.cat((reference, prediction)).cpu())
    return dict(
        features_per_side=list(a.shape),
        fad=frechet_distance(a, b),
        fad_identity=frechet_distance(a, a),
        dnsmos_reference={k: v[: len(reference)].tolist() for k, v in dns_scores.items()},
        dnsmos_prediction={k: v[len(reference) :].tolist() for k, v in dns_scores.items()},
    )


def summarize_generation(values):
    """Keep clip ratios separate from the ratio of means used for overfit_02 recovery."""
    means = {k: float(np.mean(v)) for k, v in values.items()}
    ratios = [
        pred / ref if ref > 0 else None
        for pred, ref in zip(values["rms"], values["target_rms"], strict=True)
    ]
    defined = [value for value in ratios if value is not None]
    means["rms_ratio"] = float(np.mean(defined)) if defined else None
    means["rms_recovery"] = means["rms"] / means["target_rms"] if means["target_rms"] > 0 else None
    return dict(per_clip=dict(values, rms_ratio=ratios), mean=means)


@torch.no_grad()
def compare_generation(net, flow, eeg, target, noise, nodes, micro):
    """Rotate real EEG so every pair is mismatched. Reuse identical initial draws."""
    if len(eeg) < 2 or len(eeg) != len(target) or target.shape != noise.shape:
        raise ValueError("Need at least two matched inputs and equal noise")
    net.eval()
    rows = {}
    for name, inputs in (("matched", eeg), ("shuffled", eeg.roll(1, 0))):
        waves = [
            flow.generate(net, e, n, nodes=nodes)
            for e, n in zip(inputs.split(micro), noise.split(micro), strict=True)
        ]
        rows[name] = summarize_generation(spectral(torch.cat(waves), target))
    return rows
