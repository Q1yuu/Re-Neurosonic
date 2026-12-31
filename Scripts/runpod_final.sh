#!/usr/bin/env bash
# No provider actions. No default execution. One user-approved invocation per permit.
set -euo pipefail
cd "$(dirname "$0")/.."
export NEUROSONIC_FORMAL_ROUTE=v8
if [[ ${1:-} == v7 ]]; then
    export NEUROSONIC_FORMAL_ROUTE=v7
    shift
    if (( $# < 2 )); then echo "Specify V7 action and run" >&2; exit 2; fi
fi
mode=${1:-preflight}
run=${2:-formal_01}
if (( $# > 3 )) || [[ ! "$run" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
    echo "Usage: bash Scripts/runpod_final.sh [v7] MODE RUN [PERMIT]" >&2
    exit 2
fi
args=(python -B -u -m Scripts.train_final --run "$run" --device cuda --verify-archives)
case "$mode" in
    preflight) ;;
    preflight-resume) args+=(--resume) ;;
    preflight-finish) args+=(--finish) ;;
    train|resume|finish)
        if [[ $# != 3 || ! -f "$3" ]]; then
            echo "Missing explicit per-run budget permit" >&2
            exit 2
        fi
        args+=(--execute --permit "$3")
        if [[ $mode != train ]]; then args+=("--$mode"); fi ;;
    *) echo "Unknown action" >&2; exit 2 ;;
esac
git rev-parse HEAD
df -h .
exec "${args[@]}"
