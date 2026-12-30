"""Read-only V7 probes. Flow.loss uses target mixtures. Flow.generate never receives targets."""

from dataclasses import replace
import hashlib
import math

import torch

from .v7_data import CineV7, check_index
from .v7_evaluation import spectral, summarize_generation

TIMES = (0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)


def tensor_hash(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def cohort_ids(index, validation, count, local=False):
    """Pair subjects by stimulus, assigning the least represented eligible training subject."""
    lookup = {(int(s), int(a)): int(e) for s, e, a in index if s in (1, 2, 3, 4)}
    counts = {s: 0 for s in range(1, 5)}
    positions, train = [], []
    if not 2 <= count <= len(validation) or any(row[0] != 5 for row in validation):
        raise ValueError("Expected at least two subject-5 positions")
    for i, (_, _, a) in enumerate(validation):
        eligible = [s for s in counts if (s, a) in lookup and (not local or s == 1)]
        if not eligible and local:
            continue
        if not eligible:
            raise ValueError("Missing shared stimulus")
        s = min(eligible, key=counts.get)
        train.append([s, lookup[s, a], a])
        counts[s] += 1
        positions.append(i)
        if len(train) == count:
            break
    if len(positions) != count or len({r[2] for r in train}) != count:
        raise ValueError("Insufficient distinct shared stimuli")
    if local:
        return positions, {"subject1_control": train}
    return positions, {"train": train, "validation": [validation[i] for i in positions]}


def check_transform(raw, actual, d):
    if (d["normalization"], d["audio_normalization"]) != ("clip_channel", "peak"):
        raise ValueError("Unexpected pilot preprocessing")
    x, y = raw
    eeg, target = actual
    sd = x.std(-1, correction=0, keepdim=True)
    expected = (x - x.mean(-1, keepdim=True)) / sd.clamp_min(d["eeg_eps"])
    gain = min(d["audio_max_gain"], d["audio_target"] / max(y.abs().max().item(), d["audio_eps"]))
    torch.testing.assert_close(eeg, expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(target, y * gain, atol=2e-7, rtol=2e-6)
    return dict(
        raw_eeg_rms=x.square().mean().sqrt().item(),
        normalized_max_abs_channel_mean=eeg.mean(-1).abs().max().item(),
        normalized_min_std=eeg.std(-1, correction=0).min().item(),
        normalized_max_std=eeg.std(-1, correction=0).max().item(),
        channels_at_floor=int((sd < d["eeg_eps"]).sum()),
        raw_peak=y.abs().max().item(),
        raw_rms=y.square().mean().sqrt().item(),
        gain=gain,
        peak=target.abs().max().item(),
        target_rms=target.square().mean().sqrt().item(),
    )


def prepare(c, validation, count, local=False):
    d = c["dataset"]
    positions, groups = cohort_ids(check_index(d), validation, count, local)
    unit = torch.randn(
        (len(validation), c["model"]["audio_length"]),
        generator=torch.Generator().manual_seed(c["training"]["seed"]),
    )[positions]
    batches = {}
    info = dict(
        positions=positions,
        unit_noise_sha256=tensor_hash(unit),
        unit_noise_rms=unit.square().mean().sqrt().item(),
        splits={},
    )
    for split, ids in groups.items():
        ds = CineV7(d, sorted({r[0] for r in ids}))
        lookup = {tuple(r): i for i, r in enumerate(ds.pairs)}
        selected = [lookup[tuple(row)] for row in ids]
        actual = [ds[i] for i in selected]
        stats = [
            check_transform(ds.raw(i), item, d) for i, item in zip(selected, actual, strict=True)
        ]
        eeg, y = (torch.stack(part) for part in zip(*actual, strict=True))
        if split == "validation" and not torch.equal(y, batches["train"][1]):
            raise ValueError("Stimulus mismatch")
        batches[split] = (eeg, y, unit)
        info["splits"][split] = dict(
            ids=ids,
            shuffled_ids=ids[-1:] + ids[:-1],
            eeg_sha256=tensor_hash(eeg),
            target_sha256=tensor_hash(y),
            normalization=stats,
        )
    return batches, info


def generate(net, flow, eeg, unit, nodes):
    """Observe the actual initial state and call count without retaining the trajectory."""
    calls = 0

    def trace(state, time):
        nonlocal calls
        if calls == 0:
            torch.testing.assert_close(state, unit.float() * flow.noise_scale, rtol=0, atol=0)
            if time.any():
                raise ValueError("Nonzero initial time")
        calls += 1

    pred = flow.generate(net, eeg, unit, nodes=nodes, trace=trace)
    if calls != 2 * (nodes - 1) + 1:
        raise ValueError("Unexpected Heun call count")
    return pred


def verify_loss(loss, details, y, unit, flow, t):
    """Independently check the state, target, clamped velocity and mean L1, including t>.98."""
    start = unit * flow.noise_scale
    state = t * y + (1 - t) * start
    target = y - start
    denom = (1 - t).clamp_min(flow.t_eps)
    velocity = (details["prediction"].float() - state) / denom
    for k, expected in (
        ("start", start),
        ("state", state),
        ("target", target),
        ("velocity", velocity),
    ):
        torch.testing.assert_close(details[k], expected, atol=1e-6, rtol=1e-6)
    errors = (velocity - target).abs().mean(-1)
    torch.testing.assert_close(loss, errors.mean(), atol=1e-6, rtol=1e-5)
    return errors, (-state / denom - target).abs().mean(-1)


def probe(net, flow, batch, time, bf16, gradients, micro, nodes):
    """One condition. Reduce gradients over the entire diagnostic batch, never step weights."""
    eeg, y, unit = batch
    device = y.device.type
    weights = dict(net.named_parameters())
    selected = {
        k: v for k, v in weights.items() if k.startswith(("model.eeg_mlp.", "model.final_layer."))
    }
    acc = {}
    waves, errors, nulls = [], [], []
    for i in range(0, len(y), micro):
        e, x, n = (v[i : i + micro] for v in batch)
        with (
            torch.set_grad_enabled(gradients and time is not None),
            torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=bf16),
        ):
            if time is None:
                pred = generate(net, flow, e, n, nodes)
            else:
                t = x.new_full((len(x),), time)
                loss, details = flow.loss(net, e, x, times=t, noise=n, details=True)
                pred = details["prediction"]
        if not torch.isfinite(pred).all() or pred.dtype != (
            torch.bfloat16 if bf16 else torch.float32
        ):
            raise RuntimeError(f"Unexpected output precision or nonfinite prediction: {pred.dtype}")
        waves.append(pred.detach().float())
        if time is not None:
            with torch.no_grad():
                err, null = verify_loss(loss, details, x, n, flow, t[:, None])
                errors.append(err)
                nulls.append(null)
            if gradients:
                grads = torch.autograd.grad(loss, tuple(selected.values()))
                for key, g in zip(selected, grads, strict=True):
                    if key not in acc:
                        acc[key] = torch.zeros_like(g)
                    acc[key].add_(g, alpha=len(x) / len(y))
                del grads
            del loss, details
    wave = torch.cat(waves)
    if time is None:
        values = spectral(wave, y)
    else:
        values = dict(
            velocity_mae=torch.cat(errors).tolist(),
            zero_predictor_velocity_mae=torch.cat(nulls).tolist(),
            clean_mae=(wave - y).abs().mean(-1).tolist(),
            rms=rms(wave).tolist(),
            target_rms=rms(y).tolist(),
            peak=wave.abs().amax(-1).tolist(),
        )
    result = summarize_generation(values)
    result["prediction_dtype"] = str(pred.dtype)
    if acc:
        norms = {k: v.norm().item() for k, v in acc.items()}
        result["gradient_l2"] = dict(
            eeg_first_weight=norms["model.eeg_mlp.0.weight"],
            decoder_weight=norms["model.final_layer.linear.weight"],
            eeg_mlp=math.hypot(*(v for k, v in norms.items() if k.startswith("model.eeg_mlp."))),
            decoder=math.hypot(
                *(v for k, v in norms.items() if k.startswith("model.final_layer."))
            ),
        )
    return result, wave


def rms(x):
    return x.square().mean(-1).sqrt()


def compare(net, native, batch, time, scale, precisions, micro, nodes, bf16_forward_only=False):
    if net.training or any(p.grad is not None for p in net.parameters()):
        raise ValueError("Expected a clean eval-mode model")
    flow = replace(native, noise_scale=scale)
    eeg, y, unit = batch
    row = dict(
        time=time,
        scale=scale,
        native_scale=native.noise_scale,
        start_rms=rms(unit * scale).mean().item(),
        denominator=None if time is None else max(1 - time, flow.t_eps),
        precisions={},
    )
    references = {}
    for precision in precisions:
        bf16 = precision == "bf16"
        conditions = row["precisions"][precision] = {}
        for name, inputs in (
            ("matched", eeg),
            ("shuffled", eeg.roll(1, 0)),
            ("zero", torch.zeros_like(eeg)),
        ):
            stats, pred = probe(
                net,
                flow,
                (inputs, y, unit),
                time,
                bf16,
                not (bf16 and bf16_forward_only),
                micro,
                nodes,
            )
            conditions[name] = stats
            if name == "matched":
                matched = pred
            else:
                stats["rms_change_from_matched"] = rms(pred - matched).tolist()
                stats["minus_matched"] = {
                    k: v - conditions["matched"]["mean"][k]
                    for k, v in stats["mean"].items()
                    if v is not None
                }
            if precision == "fp32":
                references[name] = pred
            elif name in references:
                diff = pred - references[name]
                stats["vs_fp32"] = dict(
                    waveform_rms_delta=rms(diff).tolist(),
                    max_abs=diff.abs().max().item(),
                    mean_deltas={
                        k: v - row["precisions"]["fp32"][name]["mean"][k]
                        for k, v in stats["mean"].items()
                        if v is not None
                    },
                )
    return row
