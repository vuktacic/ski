# INTELLECT-4 (free, non ZDR) · strict JSON failed

The local Prime Inference catalog labels `PrimeIntellect/INTELLECT-4-free` as “INTELLECT-4 (free, non ZDR)”. This is the configured default. Prime Agent 0.10.10 confirmed the same ID in the assistant event.

One isolated run took 11.315 seconds, exited 0 with empty stderr and reported $0 cost and 13,943 tokens including 10,752 cached input tokens. No fallback.

## Raw assistant response

~~~~
```json
[[0,1,4],[1,2,-7],[2,3,0],[7,8,-180],[8,9,-10]]
```
~~~~

The strict parser raised JSONDecodeError at line 1, column 1 because of the Markdown fence. Removing only the fences produced an exact match for all five triples. Both wrap directions, zero preservation, gap exclusion and the −180° convention passed. Strict consumers need bare JSON.

## Equivalent command

Run from the repository root. The trial used a temporary directory that was empty before and after execution, with stdin closed.

```sh
task="$(cat internal-docs/prime-benchmark/task.txt)"
(
  work="$(mktemp -d)" || exit 1
  trap 'rmdir "$work"' EXIT
  cd "$work" || exit 1
  OLDPWD='' timeout -k 5s 90s prime-agent \
    --provider prime-inference --model PrimeIntellect/INTELLECT-4-free \
    --no-session --no-context-files --no-skills --no-prompt-templates \
    --subagent-effort off --mode json -p -- "$task" </dev/null
)
```

## Excluded attempt

I initially selected the standard `PrimeIntellect/INTELLECT-4` by mistake. It returned HTTP 402 for insufficient balance after 1.724 seconds with no answer and $0 reported cost. The local reader then raised AttributeError on a non-object event. Neither issue occurred in the non-ZDR run.
