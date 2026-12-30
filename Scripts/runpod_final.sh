#!/usr/bin/env bash
# V8 formal single-GPU entry point. Preflight is the only default action.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-preflight}
run=${2:-formal_01}
if (( $# > 2 )) || [[ ! "$run" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
    echo "Usage: bash Scripts/runpod_final.sh [preflight|train|resume] [RUN]" >&2
    exit 2
fi
args=(python -B -u -m Scripts.train_final --run "$run" --device cuda)
case "$mode" in
    preflight) args+=(--verify-archives) ;;
    train) args+=(--execute --verify-archives) ;;
    resume) args+=(--execute --resume --verify-archives) ;;
    *) echo "Expected preflight, train or resume" >&2; exit 2 ;;
esac
git rev-parse HEAD
df -h .
if [[ "$mode" == preflight ]]; then
    "${args[@]}"
else
    mkdir -p outputs/cinebrain_final
    log=$(mktemp "outputs/cinebrain_final/$run.console.XXXXXXXX")
    echo "Console log $log"
    "${args[@]}" 2>&1 | tee "$log"
fi
