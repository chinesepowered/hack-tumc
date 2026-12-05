# Offline teacher → student

Train a larger policy on your own CUDA GPU (such as an H100), then use
its continuous steering and speed predictions to train a smaller one.
This is an imitation-learning starter, not a pretrained backbone or
an assurance of competitive pace. Only the camera and speed are used
at inference; the reference driver has access to the public map only
while generating offline labels.

## Generate and fit

Follow [TRAINING.md](TRAINING.md#train-for-grand-prix-v1) to set up the
scoring checkout, Godot and a CUDA-enabled PyTorch build. Set `PY`,
`SCORING`, `STARTER`, `GODOT_BIN` and the thread limits as shown there.
All commands below run from the **starter checkout**:

```sh
cd "$STARTER"
export PYTHONPATH="$SCORING"
OUT="$HOME/gp-distillation"

xvfb-run -a "$PY" -m participants.distill.train generate \
  --track Spielberg --track Spa --seed 10 --seed 11 --seed 12 --seed 13 \
  --seed 14 --seed 15 --seed 16 --seed 17 --samples 1536 --output "$OUT/demos"

"$PY" -m participants.distill.train fit --data "$OUT/demos" \
  --output "$OUT/models" --device cuda
```

Generation renders Godot observations at sampled poses, with lateral
and heading perturbations so the model sees corrections, not just
centered driving. Only Spielberg, Spa, Silverstone and Zandvoort are
accepted. The fitter mirrors the camera and steering labels, trains a
three-hidden-layer teacher on the reference actions, and freezes it.
It then fits a two-hidden-layer student on a blend of 80% teacher
predictions and 20% original labels (`--soft-weight` adjusts the blend).
Both use the same pooled RGB crop and measured speed. Adjust
`--batch-size` for your GPU memory. For a CPU wiring check, generate one
small shard and fit with `--device cpu --epochs 2 --student-epochs 2`;
do not use that short fit to judge lap performance.

The output contains `training.json` (device, data seeds, example count,
losses and parameter counts) and separate `teacher/` and `student/`
checkpoint directories. Inference for both uses NumPy so a GPU in
the training or race host is not required by the policy worker.

## Check the worker and compare a public time trial

Stage only `$OUT/models/student/distill.weights.npz` in the weights tree
and use `participants.distill.policy:Driver` as a **local-only override**.
From the **scoring checkout**, run the
[offline worker check](SUBMISSION.md#offline-worker-check) with
`STAGED_SOURCE` pointing to an export of your starter source, not its Git checkout:

```sh
env -i PATH=/usr/local/bin:/usr/bin:/bin HOME="$HOME" CUDA_VISIBLE_DEVICES= \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 unshare -Urn \
  "$PY" -m participants.check_submission --source "$STAGED_SOURCE" \
  --weights "$OUT/models/student" --entry-point participants.distill.policy:Driver --smoke
```

To submit this policy, expose that class in your source repository's
`driver.py` with `from participants.distill.policy import Driver as Drive`.
Export the updated source and repeat the check as `driver:Drive`, then
[submit the pinned GitHub source and Hugging Face model repositories](SUBMISSION.md#submit-in-the-team-garage).

Set `ROOKIE_WEIGHTS` to the directory of your existing
[`rookie.weights.npz`](ROOKIE.md), or build a Spielberg-only Rookie
checkpoint using that recipe with just the Spielberg demo and
`--map-dir "$SCORING/simulation/tracks"`. From the **starter checkout**:

```sh
xvfb-run -a "$PY" -m participants.distill.benchmark --track Spielberg --seed 2026 \
  --models "$OUT/models" --baseline "$ROOKIE_WEIGHTS" --output "$OUT/comparison"
```

This runs the scoring simulator's Grand Prix v1 two-lap trial for each
driver with the same circuit, fresh seed, physics and camera, and also
enforces a 50 ms wall-clock action round-trip cap on all three workers.
It uses trusted local workers, not the isolated submission service.
Read `comparison.json` for classified/DNF status, valid lap count, best
valid lap and p50/p95/max action latency. These timings include inference,
serialization and IPC, but not camera rendering. Read each driver JSON
for both lap attempts and reasons for invalid laps or a DNF. A timeout
is reported separately and is not included in completed-action
percentiles. The command succeeds only if the student classifies,
completes both lap attempts and stays inside the action cap.

Repeat on fresh seeds (new output directory per run) before treating a
single result as a reliability claim. Keep shards, all generated weights
and private results outside the source repository. This recipe does not
use Modal.
