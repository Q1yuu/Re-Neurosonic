#!/usr/bin/env bash
# Run from the RunPod checkout root. Only --execute requests optimizer updates.
set -euo pipefail

if (( $# > 1 )) || [[ $# == 1 && "$1" != --execute ]]; then
    echo "Usage: bash Scripts/runpod_pilot_v7.sh [--execute]" >&2
    exit 2
fi

root=outputs/cinebrain_v7
fresh="$root/overfit_02/fresh"
manifest="$PWD/Results/cinebrain_v7/overfit_02/SHA256SUMS"
pilot=(python -B -u -m Scripts.pilot_v7 --name pilot_01 --device cuda
       --overfit-report "$fresh/report.json" --checkpoint-root /tmp/neurosonic-v7-pilot)

# Use the pod's original records. Match the attachment before both preview and execution.
(cd "$fresh" && sha256sum -c "$manifest")
df -h "$root" /tmp
preview=$("${pilot[@]}")
printf '%s\n' "$preview"
python -c 'import json, sys
if not json.load(sys.stdin)["ready"]:
    sys.exit("Pilot blocked. Check the missing files and storage diagnostics above.")' <<< "$preview"

if (( $# == 0 )); then
    echo "Preflight passed. No training requested."
    exit 0
fi

records=$(mktemp -d "$root/pilot_01_logs.XXXXXXXX")
echo "Persistent pilot logs in $records"
git rev-parse HEAD > "$records/revision.txt"
git status --short > "$records/worktree.txt"
printf '%s\n' "$preview" > "$records/preflight.json"
printf '%q ' "${pilot[@]}" --execute > "$records/command.txt"
printf '\n' >> "$records/command.txt"
"${pilot[@]}" --execute 2>&1 | tee "$records/console.log"
cat "$root/pilot_01/decision.json" "$root/pilot_01/raw_rankings.json"
