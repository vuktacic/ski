#!/usr/bin/env bash
# Run from anywhere in this checkout. Only copies tracked source into worker folders.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
command -v prime-agent >/dev/null
mkdir -p internal-docs/artifacts/turns
out=$(mktemp -d "$PWD/internal-docs/artifacts/turns/prime-XXXXXXXX")
echo "Output: $out"
common='You are one of eight independent ski ML experiment developers. This directory contains public Python reference code only. Stay inside it. No network, installs, secrets, parent directories, git, or external files. Do not change reference code. Use Python 3.12 standard library and synthetic fixtures for local tests. Real recordings, weights and torch will be available only later on the owner machine. Never invent results. Write your work as files in this directory, with a short NOTES.md describing tests actually run, assumptions, limitations and exact command for the owner. No training. GPS reversals are a proxy, never proof of an edge switch. No tuning on test dates. For GPS events use signals.turns.step semantics, signed left positive, strict sign flip at the shared fix, zero and invalid steps break continuity. For phone events use elapsed seconds. Unless reviewing, provide runnable Python, unittest tests, and run the synthetic tests. Keep output machine-readable JSON, no absolute coordinates.'
phone='Phone experiment. Use sensor_audit.recordings on all six exploratory phone runs and the existing baseline.detect phone Z signed slope peaks, baseline.stretches, and baseline.match with 0.75 s tolerance. Use second through penultimate fix inclusive per stretch. Pair times one-to-one before scoring direction, positive phone slope predicts left, report counts per run and pooled. Distinguish timing matches from correct-direction matches. Do not remove gravity by subtracting a constant from Z.'
mask='Masking experiment. Use masking.tracks("validation") only and experiments.probability.infer.Predictor frozen CPU checkpoint, lazy import heavy modules. Use every continuous usable native window for patterns (1,2,1) and (1,3,1) supported by checkpoint. Require observed(four) equals pattern and usable(four). Retain P,A,B,N, hide all fixes inside A to B. Predictor.gaps gets only four retained rows and Counter(). Compare original vs gap left empty, shortest wrapped angle plus linear speed interpolation, and frozen neural fill. No bridging missing steps. Score all reversal sites from A through B inclusive by exact sample slot AND direction against original. At hidden slots score separately. Wrong direction counts as missed and extra. Keep every eligible window in denominator even on abstention. Report TP FP FN precision recall and F1 per day and pattern, null for undefined, plus counts of windows and abstentions. Label overlapping windows and reused validation days exploratory. Never claim physical accuracy.'
declare -a pids=() names=()
worker(){
  local name=$1 job=$2 dir="$out/$1"
  mkdir "$dir"
  git archive HEAD -- '*.py' | tar -x -C "$dir"
  printf '%s\n%s\n' "$common" "$job" > "$dir/TASK.txt"
  names+=("$name")
  (
    cd "$dir"
    echo "Starting $name"
    OLDPWD='' timeout -k 10s 30m prime-agent \
      --provider prime-inference --model PrimeIntellect/INTELLECT-4-free \
      --no-session --no-context-files --no-skills --no-prompt-templates \
      --subagent-effort off --mode json -p -- "$(cat TASK.txt)" \
      </dev/null >"$out/$name.jsonl" 2>"$out/$name.stderr"
    test -s NOTES.md
  ) &
  pids+=("$!")
}
worker phone-score "$phone Implement phone_score.py for timing precision, recall, signed lag, median absolute lag and direction agreement. Also give a row per matched event with time, direction and magnitude of adjacent GPS heading changes."
worker phone-control "$phone Implement phone_control.py. Compare timing hits and direction-correct hits to 1000 circular shifts within each stretch using random seed 42, preserving signs and spacing. Report means, empirical quantiles and per-run results. Discuss boundary effects."
worker phone-robustness "$phone Implement phone_robustness.py. Measure sensitivity to timing tolerance 0.25, 0.5, 0.75, 1.0 seconds and descriptive bins of smaller adjacent swing <5, 5-15, >=15 degrees after pairing. Do not select optimal settings."
worker phone-independent "$phone Implement phone_independent.py. Independently reproduce baseline peak extraction and one-to-one pairing from the specification in baseline.py without calling its detect or match functions. Cross-check on synthetic fixtures including ties, wrap and gaps."
worker mask-primary "$mask Implement mask_primary.py using signals.turns.step and a streaming window loop. Include an injectable fake predictor for testing."
worker mask-independent "$mask Implement mask_independent.py independently using a signed modular angle function and a set of (slot,direction) events. Do not call signals.turns.step or detect. Include synthetic tests for 0/360 crossing and direction flips."
worker mask-audit "$mask Implement mask_audit.py with known-answer synthetic cases and a spy predictor to detect hidden input leakage. Specify expected event sets and TP FP FN for each case. Include endpoint and missing-context cases, invalid bearings, straight segments, and exact 180 degree changes."
worker methodology "$phone $mask Act as a reviewer. Write REVIEW.md and NOTES.md only. Critique both protocols before seeing results. Check leakage, baseline fairness, circular shifts, direction conventions, overlapping windows, uncertainty, and what would justify physical validation. Give a short checklist for reconciling independent implementations."
status=0
for i in "${!pids[@]}"; do
  if wait "${pids[i]}" && test -s "$out/${names[i]}/NOTES.md"; then
    echo "${names[i]} returned notes. Review before running."
  else
    echo "${names[i]} failed or missing notes. See logs." >&2
    status=1
  fi
done
echo "Review files in $out"
exit "$status"
