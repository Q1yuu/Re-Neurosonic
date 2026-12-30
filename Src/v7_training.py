"""Bounded fresh-start experiments. No released checkpoint is accepted as input."""

from contextlib import contextmanager
from copy import deepcopy
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .v7_flow import Flow
from .v7_model import Architecture, NeuroSonicV7
from .v7_evaluation import compare_generation
from .v7_pilot import save_final


def schedule(options, update, total):
    """Per-update equivalent of a fractional-epoch warmup and half cosine."""
    warm, top, floor = (options[k] for k in ("warmup_updates", "learning_rate", "min_lr"))
    if not (0 <= update <= total and 0 <= warm < total and 0 <= floor <= top and top > 0):
        raise ValueError("Invalid schedule")
    if update < warm:
        return top * update / warm
    phase = (update - warm) / (total - warm)
    return floor + (top - floor) * 0.5 * (1.0 + math.cos(math.pi * phase))


def optimizer_for(net, options):
    regular, excluded = [], []
    for name, p in net.named_parameters():
        if p.requires_grad:
            skip = p.ndim == 1 or name.endswith(".bias") or "diffloss" in name
            (excluded if skip else regular).append(p)
    groups = [
        {"params": excluded, "weight_decay": 0.0},
        {"params": regular, "weight_decay": options["weight_decay"]},
    ]
    return torch.optim.AdamW(
        groups,
        lr=options["learning_rate"],
        betas=tuple(options["betas"]),
        eps=options["optimizer_eps"],
    )


class Averages:
    def __init__(self, net, decays):
        if len(decays) != 2 or any(not 0 <= rate < 1 for rate in decays):
            raise ValueError("Expected two EMA decay rates")
        self.decays = decays
        self.states = [{k: p.detach().clone() for k, p in net.named_parameters()} for _ in decays]

    @torch.no_grad()
    def update(self, net):
        for name, p in net.named_parameters():
            for rate, state in zip(self.decays, self.states, strict=True):
                state[name].mul_(rate).add_(p, alpha=1.0 - rate)

    @contextmanager
    def sampling(self, net, branch):
        if branch not in (1, 2):
            raise ValueError("Unknown EMA branch")
        original = {k: p.detach().cpu().clone() for k, p in net.named_parameters()}
        try:
            net.load_state_dict(self.states[branch - 1], strict=True)
            yield
        finally:
            net.load_state_dict(original, strict=True)


def write_json(file, obj):
    with Path(file).open("x") as out:
        json.dump(obj, out, indent=2, allow_nan=False)
        out.write("\n")


def save_state(path, c, net, averages, optimizer, update, budget, sampler):
    record = dict(
        format="v7-fresh",
        config=c,
        step=update,
        updates=budget,
        model=net.state_dict(),
        optimizer=optimizer.state_dict(),
        model_ema1=averages.states[0],
        model_ema2=averages.states[1],
        scheduler=dict(completed=update, total=budget),
        sampler_rng=sampler.get_state(),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state() if next(net.parameters()).is_cuda else None,
    )
    with Path(path).open("xb") as handle:
        torch.save(record, handle)


def load_experiment(path, branch, config):
    record = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (
        record.get("format") not in ("v7-fresh", "v7-pilot-weights")
        or branch not in ("model", "model_ema1", "model_ema2")
        or branch not in record
    ):
        raise ValueError("Expected an available weight branch from a V7 experiment")
    c = record["config"]
    for name in ("dataset", "model", "solver"):
        if c[name] != config[name]:
            raise ValueError(f"Snapshot differs in {name}")
    with torch.device("meta"):
        net = NeuroSonicV7(Architecture(**c["model"]))
    net.load_state_dict(record[branch], strict=True, assign=True)
    net.model.audio_pos_idx = torch.arange(net.model.spec.audio_tokens)
    return net.eval(), Flow(**c["flow"]), record["step"]


def train_update(net, flow, optimizer, averages, batch, options, step, budget, device):
    net.train()
    optimizer.zero_grad(set_to_none=True)
    lr = schedule(options, step, budget)
    for group in optimizer.param_groups:
        group["lr"] = lr
    eeg, audio = (tensor.to(device) for tensor in batch)
    size = options["micro_batch_size"]
    if options["precision"] not in ("bf16", "fp32"):
        raise ValueError("Unknown precision")
    use_amp = options["precision"] == "bf16" and device.type == "cuda"
    accumulated = 0.0
    for e, x in zip(eeg.split(size), audio.split(size), strict=True):
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            loss = flow.loss(net, e, x) * (len(e) / len(eeg))
        if not loss.isfinite():
            raise FloatingPointError("Nonfinite velocity loss")
        loss.backward()
        accumulated += loss.item()
    gradients = [p.grad for p in net.parameters() if p.grad is not None]
    norm = torch.nn.utils.get_total_norm(gradients, error_if_nonfinite=True)
    optimizer.step()
    averages.update(net)
    return dict(
        step=step + 1,
        lr=lr,
        loss=accumulated,
        grad_norm=norm.item(),
        eeg_grad_norm=net.model.eeg_mlp[0].weight.grad.norm().item(),
        decoder_grad_norm=net.model.final_layer.linear.weight.grad.norm().item(),
    )


def select_examples(dataset, n, seed):
    if not 2 <= n <= len(dataset):
        raise ValueError("Not enough distinct examples")
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:n]
    return order.tolist()


def materialize(dataset, indices):
    samples = [dataset[i] for i in indices]
    return tuple(torch.stack(group) for group in zip(*samples, strict=True))


def beats(a, b):
    return all(a[k] < b[k] for k in ("lsd", "sc"))


def separation(history):
    if len(history) < 3:
        return False
    initial = history[0]["matched"]["mean"]
    return all(
        beats(r["matched"]["mean"], initial) and beats(r["matched"]["mean"], r["shuffled"]["mean"])
        for r in history[-2:]
    )


def promotion(runs):
    """Require reproducible joint wins. A tradeoff or tie does not select a winner."""
    if len(runs) < 2:
        return None
    baseline = runs[0]
    for run in runs:
        if (
            run["evaluation_ids"] != baseline["evaluation_ids"]
            or run["updates"] != baseline["updates"]
            or [r["step"] for r in run["history"]] != [r["step"] for r in baseline["history"]]
        ):
            raise ValueError("Noncomparable pilot runs")
    winners = [
        run["candidate"]
        for run in runs
        if separation(run["history"])
        and all(
            beats(run["history"][i]["matched"]["mean"], other["history"][i]["matched"]["mean"])
            for i in (-2, -1)
            for other in runs
            if other is not run
        )
    ]
    return winners[0] if len(winners) == 1 else None


def run_candidate(c, stage, candidate, train, validation, folder, device, *, checkpoint_dir=None):
    """One isolated run. All candidates replay the same sample and RNG sequences."""
    options, plan = c["training"], c[stage]
    seed, micro = options["seed"], options["micro_batch_size"]
    total, interval = plan["updates"], plan["eval_every"]
    torch.manual_seed(seed)
    sampler = torch.Generator().manual_seed(seed)
    flow = Flow(**c["flow"])
    overfit = stage == "overfit"
    n = plan["pairs"] if overfit else plan["validation_pairs"]
    ids = select_examples(validation, n, seed)
    evaluation_ids = validation.pairs[ids].tolist()
    if len({tuple(row) for row in evaluation_ids}) != n:
        raise ValueError("Duplicate evaluation pairs")
    eeg, audio = materialize(validation, ids)
    noise = torch.randn(audio.shape, generator=torch.Generator().manual_seed(seed))
    if overfit:
        if train is not validation:
            raise ValueError("Overfit must use precisely the evaluation examples")
        loader = [(eeg, audio)]
    else:
        if set(train.subject_ids) & set(validation.subject_ids):
            raise ValueError("Pilot train/validation overlap")
        loader = DataLoader(
            train, batch_size=options["batch_size"], shuffle=True, generator=sampler, drop_last=True
        )
        if not len(loader):
            raise ValueError("No complete optimizer batch")
    fixed = [v.to(device) for v in (eeg, audio, noise)]
    net = NeuroSonicV7(Architecture(**c["model"])).to(device)
    optimizer = optimizer_for(net, options)
    averages = Averages(net, options["ema_decays"])
    branch = options["ema_sampling"]
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "config.json", c)
    if not overfit and checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=False)
    history = []
    raw_history = []

    def score(step, *, raw_diagnostic=False):
        # Autocast caches parameter casts. End each context before swapping weights.
        amp = device.type == "cuda" and options["precision"] == "bf16"
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            entry = compare_generation(net, flow, *fixed, c["solver"]["nodes"], micro)
        entry["step"] = step
        entry["weights"] = "model" if overfit or raw_diagnostic else f"model_ema{branch}"
        prefix = "generation_raw" if raw_diagnostic else "generation"
        write_json(folder / f"{prefix}_{step:04}.json", entry)
        (raw_history if raw_diagnostic else history).append(entry)
        print(
            candidate,
            step,
            entry["weights"],
            "matched",
            entry["matched"]["mean"],
            "shuffled",
            entry["shuffled"]["mean"],
            flush=True,
        )

    def evaluate(step):
        if overfit:
            score(step)
        else:
            with averages.sampling(net, branch):
                score(step)
            score(step, raw_diagnostic=True)

    evaluate(0)
    batches = iter(loader)
    with (folder / "updates.jsonl").open("x") as log:
        for step in range(total):
            batch = next(batches, None)
            if batch is None:
                batches = iter(loader)
                batch = next(batches)
            row = train_update(net, flow, optimizer, averages, batch, options, step, total, device)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if (step + 1) % interval == 0 or step + 1 == total:
                evaluate(step + 1)
            if overfit and ((step + 1) % interval == 0 or step + 1 == total):
                save_state(
                    folder / f"step_{step + 1:04}.pt",
                    c,
                    net,
                    averages,
                    optimizer,
                    step + 1,
                    total,
                    sampler,
                )
    result = dict(
        stage=stage,
        candidate=candidate,
        seed=seed,
        updates=total,
        fresh=True,
        weights="model" if overfit else f"model_ema{branch}",
        evaluation_ids=evaluation_ids,
        shuffled_ids=evaluation_ids[-1:] + evaluation_ids[:-1],
        history=history,
        separation=separation(history),
        accepted=None,
    )
    if not overfit:
        result["raw_history"] = raw_history
        result["final_checkpoint"] = None
        if checkpoint_dir is not None:
            result["final_checkpoint"] = save_final(
                checkpoint_dir / f"step_{total:04}.pt", c, net, averages, branch, total
            )
    write_json(folder / "report.json", result)
    return result


def recipes(c, stage):
    if stage not in ("overfit", "pilot"):
        raise ValueError("Unknown pre-training stage")
    plan = c[stage]
    if not 0 < plan["updates"] <= 675 or not 0 < plan["eval_every"] <= plan["updates"] // 2:
        raise ValueError("Require bounded budget and at least two generation evaluations")
    schedule(c["training"], 0, plan["updates"])
    if stage == "overfit":
        if not 4 <= plan["pairs"] <= 16:
            raise ValueError("Overfit requires 4 to 16 real training pairs")
        return [("fresh", c)]
    if (
        plan["candidates"]
        != [
            {"id": "cli", "flow": {}},
            {"id": "unit", "flow": {"noise_scale": 1}},
            {"id": "uniform", "flow": {"time_distribution": "uniform"}},
        ]
        or c["flow"]["noise_scale"] != 0.3
        or c["flow"]["time_distribution"] != "lognormal"
    ):
        raise ValueError("Only the prespecified one-factor pilot is allowed")
    runs = []
    for item in plan["candidates"]:
        run = deepcopy(c)
        run["flow"].update(item["flow"])
        Flow(**run["flow"])
        runs.append((item["id"], run))
    return runs
