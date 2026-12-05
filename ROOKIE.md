# Rookie baseline: learn a clean, fast lap

Train one CPU checkpoint with demonstrations from **Spielberg** and **Spa**. The public maps are available to a training-only, map-based teacher. At inference the learned student sees only RGB and measured speed. It uses camera road geometry as features and learns both steering and speed from the demonstrations. It loads one small NumPy checkpoint; it does not import the teacher, open a map, or make network calls.

Use this checkpoint as a baseline to beat. The recommended path is to [build your own model or pipeline](TRAINING.md) using the vision-driver demos or your own teacher and data. The same guide has optional fine-tuning and pixel post-training recipes if you want to start from working weights.

## 1. Generate or obtain demonstrations

Use the organizer's full Grand Prix scoring checkout and its simulator
environment. Follow [public map selection](TRAINING.md#select-maps-for-simulation)
to set `MAPS`. This is a reproducible base build, not a downloadable Rookie
checkpoint.

Run from the organizer checkout:

```sh
PY="$PWD/simulation/f1tenth_gym/.venv/bin/python"
OUT="$HOME/gp-rookie"
mkdir -p "$OUT/weights"
export OPENBLAS_NUM_THREADS=1

"$PY" -m participants.rookie demos --map Spielberg --map-dir "$MAPS" \
  --seed 0 --output "$OUT/Spielberg.npz"
"$PY" -m participants.rookie demos --map Spa --map-dir "$MAPS" \
  --seed 1 --output "$OUT/Spa.npz"
```

Organizers can generate these once and distribute the two demo archives. The planned teacher follows the public centerline with ground-truth pose and looks ahead for corners to set its target speed. Archives pair camera frames and measured speeds with simultaneous teacher actions at sampled ticks of a simulated rollout and at perturbed lateral offsets, headings and speeds around the circuit. JSON output reports the seed, map digest, sample counts and whether the teacher crossed the finish without collision; student laps are validated separately.

## 2. Train and package the student

```sh
"$PY" -m participants.rookie train \
  --demos "$OUT/Spielberg.npz" --demos "$OUT/Spa.npz" \
  --output "$OUT/weights/rookie.weights.npz"
```

Training reports the demo manifests, number of augmented examples and checkpoint SHA-256. Keep those with the commands and source revision. The student stops if it cannot see a road; when it does see one, a low speed floor keeps an extrapolated prediction from stalling the car in a tight corner. To iterate, regenerate perturbed examples on different training seeds or change the teacher's pace in `participants/rookie_demos.py`, then retrain. Inspect rejected laps before optimizing speed. Avoid tuning against your final reliability seeds.

The organizer checkout's built-in `participants.rookie_policy:Driver` is a
local evaluator entry point. The exported template's official `driver:Drive`
loads Rookie weights without any edits.

Stage only `rookie.weights.npz` in the Hugging Face model repository. Do not
commit demo archives or the checkpoint to the GitHub source repository.
See [how to submit both pinned commits](SUBMISSION.md#submit-in-the-team-garage).

### Resume on pinned map-reference demos

After building the base above, set `DATASET` from the
[dataset card](driving-dataset-card.md#download-and-verify). Fine-tune on
public map-reference shards without overwriting the base:

```sh
mkdir -p "$OUT/pinned-finetune/weights"
"$PY" -m participants.rookie train --resume "$OUT/weights/rookie.weights.npz" \
  --demos "$DATASET/shards/Spielberg_map_reference.npz" \
  --demos "$DATASET/shards/Spa_map_reference.npz" \
  --output "$OUT/pinned-finetune/weights/rookie.weights.npz"
```

## 3. Check clean laps before comparing times

```sh
"$PY" -m participants.rookie evaluate --map Spielberg \
  --map-dir "$MAPS" --weights-dir "$OUT/weights" \
  --commit "$(git rev-parse HEAD)" --jobs 2 --output "$OUT/pilot-results"
```

This runs the scoring time-trial evaluator in the official phase with the normal worker ABI, but **trusted-local execution is not the isolated official service**. Use `--policy-cwd /path/to/contestant/source --entry-point driver:Drive` and that tree's commit to check a trusted exported kit. Evaluation requires a clean Git checkout and a `--commit` matching its HEAD; keep the checkout unchanged during the run. Do not point it at untrusted submissions.

The legacy Spielberg benchmark defaults to ten attempts on simulator/camera seeds 100–109, with a fixed start and a 400-second simulated cap. It requires at least 80% of sessions to finish two valid, collision-free laps and compares the median best lap against its historical 80.0 s target. This command writes original evaluator JSON for each attempt and a `results.json` summary; it exits nonzero if the benchmark misses the gate. For a quick smoke check, use `--attempts 1` and a fresh output directory. For Spa or the race-1 Godot view, use [public practice](PRACTICE.md#public-spielberg-practice) with the matching map and simulator revision.

These are solo results, not race points. For Rookie race practice, prioritize finishing three repeatable laps without contact or pits before increasing pace.
