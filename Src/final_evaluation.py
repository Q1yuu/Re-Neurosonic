"""CineBrain independent scoring. Local metrics remain distinct from verified paper acceptance."""

from contextlib import ExitStack
import hashlib
import math
import os
from importlib.metadata import version
from pathlib import Path
import time

import numpy as np
from scipy.linalg import sqrtm
import torch
from torch.utils.data import DataLoader

from .final import CONFIG_SHA256, FinalFlow, build_model, restore_reference
from .final_route import EXTRA, INCOMPLETE, KIND, grid
from .final_training import load_state
from .metrics import log_spectral_distance, spectral_convergence, power_spectral_density
from .perceptual_metrics import VGGishEvaluator, compute_dnsmos
from .runtime import collect_runtime_info
from .v6_evaluation import TARGETS, compare, distribution
from .v7_data import INDEX_HASH
from .v7_training import write_json

# Recorded local backend weights. No historical Cine scorer selection is asserted.
WEIGHTS = {
    "vggish-10086976.pth": "10086976245803799d9194e9a73d9b6c1549c71d1b80106f5cade5608a561f4b",
    "vggish_pca_params-970ea276.pth": "970ea276ddb99e236d4140292aa5c7ba53128f3ebb0b4bda3efccabf94f5b7b4",
    "model_v8.onnx": "9246480c58567bc6affd4200938e77eef49468c8bc7ed3776d109c07456f6e91",
    "sig_bak_ovr.onnx": "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd",
}


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def backend_info():
    hub = Path(torch.hub.get_dir())
    dns = Path.home() / ".torchmetrics/DNSMOS/DNSMOS"
    code = hub / "harritaylor_torchvggish_master"
    hashes = {}
    for name, digest in WEIGHTS.items():
        path = (dns if name.endswith(".onnx") else hub / "checkpoints") / name
        if not path.is_file():
            raise FileNotFoundError(path)
        hashes[name] = sha256(path)
        if hashes[name] != digest:
            raise ValueError(f"Unexpected scorer weight: {name}")
    files = [code / "hubconf.py", *sorted((code / "torchvggish").glob("*.py"))]
    return dict(
        weights=hashes,
        vggish_code={f.name: sha256(f) for f in files},
        packages={
            p: version(p)
            for p in (
                "frechet-audio-distance",
                "torchmetrics",
                "onnxruntime",
                "scipy",
                "soundfile",
                "librosa",
            )
        },
    )


def cpu_encoder():
    enc = VGGishEvaluator()
    enc.encoder.model.to("cpu").eval()
    enc.encoder.device = enc.encoder.model.device = torch.device("cpu")
    return enc


def fad(x, y):
    """KADtk's ordinary FP32 covariance product and real square-root trace."""
    a, b = (torch.as_tensor(np.asarray(v, dtype=np.float16), dtype=torch.float32) for v in (x, y))
    if (
        a.ndim != 2
        or a.shape != b.shape
        or len(a) < 2
        or not torch.isfinite(a).all()
        or not torch.isfinite(b).all()
    ):
        raise ValueError("Invalid paired VGGish frames")
    ca, cb = (torch.cov(z.T) for z in (a, b))
    delta = a.mean(0) - b.mean(0)
    trace = float(np.trace(sqrtm(ca.numpy().dot(cb.numpy())).real))
    value = float(
        delta @ delta
        + torch.trace(ca)
        + torch.trace(cb)
        - 2 * torch.tensor(trace, dtype=torch.float32)
    )
    if not math.isfinite(value):
        raise FloatingPointError("Invalid FAD")
    return value


def eval_model(folder, c):
    state = load_state(folder, c, complete=True)
    if state["step"] != 270000 or state["steps_per_epoch"] != 675:
        raise ValueError("Formal evaluation requires all 400 epochs")
    with torch.device("meta"):
        net = build_model(c)
    net.load_state_dict(state[c["evaluation"]["branch"]], strict=True, assign=True)
    net.model.audio_pos_idx = torch.arange(net.model.spec.audio_tokens)
    return net.eval(), dict(
        run_id=state["run_id"],
        initialization="fresh",
        step=state["step"],
        epoch=state["epoch"],
        branch=c["evaluation"]["branch"],
        sha256=sha256(folder / "latest.pt"),
    )


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def score(net, data, c, device, encoder, *, warmup=True, samples=None, archive=None, progress=None):
    """One ordered matched pass. Brain signals and unit draws are the only generator inputs."""
    if net.training or list(data.subject_ids) != c["dataset"]["test_subjects"] or len(data) == 0:
        raise ValueError("Expected the held-out evaluation dataset and eval mode")
    ev = c["evaluation"]
    flow = FinalFlow(**c["flow"])
    rng = torch.Generator().manual_seed(ev["seed"])
    records = []
    timings = []
    features = [[], []]
    densities = [None, None]
    net.to(device)
    spectral = dict(
        n_fft=ev["n_fft"],
        hop_length=ev["hop_length"],
        win_length=ev["win_length"],
        eps=ev["epsilon"],
    )

    def sample(eeg, noise):
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            return flow.generate(net, eeg, noise, **grid(c)).float()

    for eeg, ref, gain in DataLoader(
        data, batch_size=ev["batch_size"], shuffle=False, num_workers=0
    ):
        eeg = eeg.to(device)
        noise = torch.randn((len(eeg), c["model"]["audio_length"]), generator=rng).to(device)
        if archive:
            for name, tensor in (("reference", ref), ("unit_noise", noise), ("eeg", eeg)):
                archive[name + ".f32"].write(
                    tensor.cpu().contiguous().numpy().astype("<f4", copy=False).tobytes()
                )
        if warmup and not timings:
            initial = sample(eeg, noise)
            if archive:
                archive["warmup.f32"].write(
                    initial.cpu().contiguous().numpy().astype("<f4", copy=False).tobytes()
                )
            del initial
        synchronize(device)
        start = time.perf_counter()
        wave = sample(eeg, noise)
        synchronize(device)
        elapsed = time.perf_counter() - start
        timings.append(dict(seconds=elapsed, clips=len(eeg)))
        pred = wave.cpu()
        if pred.shape != ref.shape or not pred.isfinite().all():
            raise ValueError("Invalid clean waveform")
        if samples is not None:
            samples.write(pred.contiguous().numpy().astype("<f4", copy=False).tobytes())
        # A target-derived gain can only invert the reference. It never touches the prediction.
        raw = restore_reference(ref, gain)
        values = dict(
            output_rms=pred.square().mean(-1).sqrt(),
            target_rms=ref.square().mean(-1).sqrt(),
            mae=(pred - ref).abs().mean(-1),
            lsd=log_spectral_distance(pred, ref, **spectral),
            sc=spectral_convergence(pred, ref, **spectral),
            source_gain=gain,
            raw_reference_peak=raw.abs().amax(-1),
        )
        for j, audio in enumerate((ref, pred)):
            embeddings = encoder.extract_embeddings(audio)
            if embeddings.shape != (4 * len(audio), 128):
                raise ValueError(
                    f"Expected four 128-D frames per four-second clip: {embeddings.shape}"
                )
            features[j].append(embeddings.astype(np.float16))
            if archive:
                name = ("reference.f16", "generated.f16")[j]
                archive[name].write(features[j][-1].astype("<f2", copy=False).tobytes())
            frequencies, psd = power_spectral_density(audio, nperseg=ev["psd_nperseg"])
            density = psd.sum(axis=0, dtype=np.float64)
            densities[j] = density if densities[j] is None else densities[j] + density
        for k, v in compute_dnsmos(torch.cat((ref, pred))).items():
            values["gt_" + k], values[k] = v.chunk(2)
        for i in range(len(ref)):
            idx = len(records)
            s, e, a = map(int, data.pairs[idx])
            if s not in data.subject_ids:
                raise ValueError("Unexpected subject in held-out records")
            records.append(
                dict(
                    index=idx,
                    subject=s,
                    eeg=e,
                    audio=a,
                    **{k: v[i].item() for k, v in values.items()},
                )
            )
        if progress:
            target = values["target_rms"].mean().item()
            progress(
                "evaluation",
                len(records),
                len(data),
                generated_rms_ratio=values["output_rms"].mean().item() / target if target else None,
                silent_clips=int((values["output_rms"] == 0).sum()),
            )
    if len(records) != len(data):
        raise ValueError("Incomplete evaluation")
    stats = {
        k: distribution(r[k] for r in records)
        for k in ("lsd", "sc", "sig", "bak", "ovrl", "gt_sig", "gt_bak", "gt_ovrl")
    }
    metrics = {k: stats[k]["mean"] for k in TARGETS if k != "fad"}
    metrics["fad"] = fad(*(np.concatenate(side, axis=0) for side in features))
    metrics["inference_seconds"] = sum(row["seconds"] for row in timings) / len(records)
    return dict(
        metrics=metrics,
        clip_statistics=stats,
        records=records,
        timing=timings,
        warmed_up=warmup,
        frames_per_side=sum(len(v) for v in features[0]),
        psd=dict(
            hz=frequencies.tolist(),
            reference=(densities[0] / len(data)).tolist(),
            generated=(densities[1] / len(data)).tolist(),
        ),
    )


def evaluate(folder, out, c, device, *, progress=None):
    from .final import FinalDataset
    from .final_training import archive_checks

    if out.exists():
        raise FileExistsError(out)
    info = backend_info()
    errors = archive_checks(c["dataset"], [6], verify=True)
    if errors:
        raise ValueError(errors)
    net, source = eval_model(folder, c)
    data = FinalDataset(c["dataset"], "test")
    if len(data) != 5400:
        raise ValueError("Incomplete subject 6 data")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", c)
    meta = dict(
        kind=KIND,
        source=source,
        protocol=c["evaluation"],
        config_sha256=CONFIG_SHA256,
        subjects=[6],
        index_sha256=INDEX_HASH,
        runtime=collect_runtime_info(device),
        backends=info,
        accepted=None,
        protocol_status="BLOCKED",
    )
    write_json(out / "metadata.json", meta)
    # Store the exact normalized predictions, in report order. No quantization
    # or target-dependent rescaling is introduced into the scoring path.
    audio_path = out / "generated.f32"
    with ExitStack() as stack:
        audio = stack.enter_context(audio_path.open("xb"))
        archive = {name: stack.enter_context((out / name).open("xb")) for name in EXTRA}
        report = score(
            net, data, c, device, cpu_encoder(), samples=audio, archive=archive, progress=progress
        )
        for stream in (audio, *archive.values()):
            stream.flush()
            os.fsync(stream.fileno())
    if EXTRA:
        report["inputs"] = {
            name: dict(dtype=dtype, shape=shape, sha256=sha256(out / name))
            for name, (dtype, shape) in EXTRA.items()
        }
    report["samples"] = dict(
        file=audio_path.name,
        sha256=sha256(audio_path),
        dtype="<f4",
        shape=[len(data), c["model"]["audio_length"]],
        sample_rate=16000,
        domain="normalized",
    )
    write_json(out / "psd.json", report.pop("psd"))
    write_json(out / "report.json", dict(**meta, **report))
    return report["metrics"]


def acceptance(report, c):
    """Never infer protocol matching from scores or from a supplied status flag."""
    metrics = report["metrics"]
    if not all(type(metrics.get(k)) in (int, float) and math.isfinite(metrics[k]) for k in TARGETS):
        raise ValueError("All six finite quality scores are required")
    comparison = compare(metrics)
    source = report.get("source", {})
    records = report.get("records", [])
    expected = c["evaluation"]
    formal = (
        report.get("kind") == KIND
        and report.get("config_sha256") == CONFIG_SHA256
        and report.get("index_sha256") == INDEX_HASH
        and report.get("subjects") == [6]
        and report.get("protocol") == expected
        and source.get("initialization") == "fresh"
        and source.get("epoch") == 400
        and source.get("step") == 270000
        and source.get("branch") == "model_ema1"
        and report.get("backends", {}).get("weights") == WEIGHTS
        and len(records) == 5400
        and all(r.get("index") == i and r.get("subject") == 6 for i, r in enumerate(records))
    )
    blockers = []
    if not formal:
        blockers.append(INCOMPLETE)
    if not expected["protocol_matched"]:
        blockers.append(
            "Cine folds, preprocessing, normalization, scorers and aggregation lack matched-protocol confirmation"
        )
    numeric = all(row["within_5pct_numeric_only"] for row in comparison.values())
    return dict(
        status="BLOCKED" if blockers else ("PASS" if numeric else "FAIL"),
        accepted=None if blockers else numeric,
        blockers=blockers,
        numeric_only_all_within_5pct=numeric,
        comparison=comparison,
        inference_seconds=metrics.get("inference_seconds"),
    )
