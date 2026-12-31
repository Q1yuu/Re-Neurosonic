# Approved V7 formal freeze

This release supersedes the earlier V7 block in the V8 execution guide. The user authorized implementation, testing and publication only. No paid action, stop authority or spending limit is implicit. The approval is for the revised single proposal (local V7_PROPOSAL.md SHA-256 `ff8e2d5a2ce3b88fda86c99772e344298c544a2fc353c5ece63c77dcd6e33f18`). No evidence establishes the training settings of the released CineBrain checkpoint or a cure for the pilot's degeneration.

## Deployment identities

- V7 uses branch `feature/neurosonic-final-reproduction-v7`, [frozen configuration](../Configs/cinebrain_v7_formal.json) SHA-256 `f8cd89cdf69b51f16ef9f7ac68e9607d5b25641bc31a41b5c40396fe331987ec`, formal report `v7-formal-evaluation`, checkpoint format `cinebrain-final-v7`, Controller project `neurosonic_v7`. Use the immutable published revision recorded in the Controller profile. The shell selector `v7` sets the route once for the supervisor and spawned worker. In a standalone Python process set `NEUROSONIC_FORMAL_ROUTE=v7` before importing project code.
- V8 remains at `2cb93fa8e526c2b6d1a08a96dcf5024cb5f31864`, branch `feature/neurosonic-final-reproduction-v8`, config `Configs/cinebrain_final.json` SHA-256 `6bb9ef8864d32d05c8522b16e35a91fba3a2b24dbd37fac5d3616387d5d5a7ab`, Controller project `neurosonic`. Deploy V8 only from that revision.
- Historical V7 pilot configuration and implementation remain intact. No automatic promotion or warm start. Never reuse a run name across routes.

## Effective science

| Frozen difference | V7 | V8 |
|---|---|---|
| Adaptive residual norms | Original learned-scale RMSNorm, ε 1e−6 | Centered LayerNorm |
| Attention, projection and FF dropout | 0 | 0.1 in blocks 4–11 |
| Training and generation start | 0.3 ε | ε |
| Heun grid and velocity | 100 nodes, 99 intervals, 199 calls. max(1−t, 0.02) throughout | 100 intervals, 201 calls. Exact interior, 0.02 at terminal |

Both use unit Gaussian draws and finish with clean readout. V7 uses [the unchanged model](../Src/v7_model.py) and [Flow](../Src/v7_flow.py) directly, including mean velocity L1 against X−0.3 ε. No conditioning dropout, guidance, spectral loss or gradient clipping. See pinned [reference model](https://github.com/Y-Research-SBU/NeuroSonic/blob/f71445d55a9614e24372013ae4f7d165281c5e18/neurosonic/model.py), [defaults](https://github.com/Y-Research-SBU/NeuroSonic/blob/f71445d55a9614e24372013ae4f7d165281c5e18/train.py#L193-L229) and [flow](https://github.com/Y-Research-SBU/NeuroSonic/blob/f71445d55a9614e24372013ae4f7d165281c5e18/neurosonic/flow_matching.py#L55-L172).

The reference's `lognormal` branch draws u ∼ N(−2.5, 1²), σ = exp(u), then t = clamp(σ / (1 + σ), 0, 0.98). σ is log-normal. The uncapped t is logit-normal. Capping creates a point mass at 0.98 without rejection sampling. Retain the FP32 ratio because direct sigmoid can round differently. The pre-existing V7 overflow guard maps infinite σ to the upper cap. Pinned parity tests cover finite inputs, including forced upper-tail draws.

All remaining scientific fields match V8. Train on 1–4, validate subject 5 every 40 epochs with fixed-corruption EMA1 L1, log only. Test subject 6 once in index order at epoch 400 using EMA1. Fresh seed 0, loader workers 0, CPU test noise seed 0 in batches of four, single CUDA device with BF16 autocast and FP32 parameters, loss and dual EMAs. AdamW (0.9, 0.95), ε 1e−8, no decay. Effective 32 = 8 × 4. Peak 5e−5 × 32/256 = 6.25e−6. Linear warmup from update index zero to 3,375 then half cosine to nominal zero at 270,000 (400 × 675). EMA decays 0.9999 and 0.9996.

Use the byte-equivalent evaluation settings `cine-v8-local-v1` with [the same metric implementations](../Src/final_evaluation.py). Historical equivalence remains unresolved. All six of FAD, LSD, SC, SIG, BAK and OVRL must satisfy |measured − target|/|target| ≤ 0.05 under a matched protocol. Numerical proximity alone leaves acceptance BLOCKED. Timing and PSD are separate.

## CPU checks

```bash
# From this checkout with NEUROSONIC_REF pointing at the clean pinned source above
NEUROSONIC_FORMAL_ROUTE=v7 python -B -m unittest -v Tests.formal_v7
python -B -m unittest -v Tests.test_final Tests.test_execution Tests.test_v7
NEUROSONIC_FORMAL_ROUTE=v7 python -B -m Scripts.train_final --run v7_formal_01 --device cpu --verify-archives
```

The final command is a read-only preflight and exits 2 on CPU. Reference tests require a clean pinned public checkout. The synthetic solver uses a shared analytical field. Scoring fixtures require cached real backends.

## Supervised execution after separate authorization

Use one mounted checkout, one writer and one authorized invocation at a time. Verify clean Git HEAD against the immutable Controller pin, config SHA-256, mount, Pod identity, storage and deadline before launching. Use a new name if a fresh destination exists. Never overwrite an earlier permit. On V7 the commands are

```bash
cd /workspace/Re-Neurosonic
CUDA_VISIBLE_DEVICES="" NEUROSONIC_FORMAL_ROUTE=v7 python -B -m Scripts.evaluate_final --check-backends
bash Scripts/runpod_final.sh v7 preflight v7_formal_01
# Only after ready=true and a fresh run-specific budget permit
bash Scripts/runpod_final.sh v7 train v7_formal_01 "${REMOTE_PERMIT:?}"
```

Use V8's original launcher without the v7 selector and with its own name `v8_formal_01` at the V8 pin. Recovery uses `preflight-resume` then `resume`, or `preflight-finish` then `finish` with a complete checkpoint. Each requires new authority and a fresh mode-specific permit. Consult the shared Controller handoff before any recovery. The Controller monitors and stops only. A verified provider cutoff and interactive supervision remain necessary.

## Retention and storage

The approved policy keeps one rolling full snapshot per run, atomically replaced after epoch 1, every 20 epochs and at completion. Retain the final snapshot with raw, two EMAs, AdamW and RNG state, history, all session logs, provenance, permits and evaluation artifacts. Preserve previous experiments, incomplete attempts and the pinned source archives and index for both routes. Never perform cleanup during launch.

V7 exports generated and normalized reference waveforms, unscaled initial draws and normalized EEG as little-endian FP32 in report order. Also retain warm-up output and both FP16 VGGish feature matrices. The manifest binds sizes, hashes, raw per-clip scores, pairing IDs, gains, timings, PSD, evaluation settings, scorer and checkpoint provenance. V8 retains its original generated stream, logs, metrics and reconstruction inputs through the pinned source archives, pair IDs, gains and seeded draw recipe. V8 does not write standalone normalized input tensors. Keep source archives independently of both result copies.

| GiB | V7 | V8 |
|---|---:|---:|
| Minimum free at fresh preflight | 23 | 15 |
| Additional free at resume / finish | 17 / 12 | 9 / 4 |
| Full rolling state, approx. | 5.83 | 5.83 |
| Binary evaluation streams | 9.0235 | 1.2875 |

These reserves include staging on the same persistent filesystem. Allow extra room for dependencies, historical runs, retries, log growth and verified off-Pod copies. At least 32 GiB free for both result copies combined is prudent. The V8 base trainer independently checks 7 GiB when restarting, so require at least 7 GiB for V8 finish. No automatic deletion.
