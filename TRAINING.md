# Build your own driver for the public circuits

The main path is to train a model you design on data you choose. Start with
the [pinned private driving dataset](driving-dataset-card.md#download-and-verify),
or write your own teacher and collect student recovery data. Compare against
the [Rookie baseline](ROOKIE.md) on fresh seeds. Fine-tuning and pixel
post-training are optional on-ramps.

Run these commands from the full Grand Prix scoring checkout after following
its `SETUP.md`. The exported starter does not include the scoring simulator.

```sh
PY="$PWD/simulation/f1tenth_gym/.venv/bin/python"
OUT="$HOME/gp-training"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

## Train for Grand Prix v1

Use your team's allocated GPU for training across the series. The fitted
checkpoint runs offline on CPU; neither training nor
local practice needs a cloud training service.

Race 1 uses real circuit widths (roughly 12–15 m) in both the physics and the
320×240 Godot onboard view. Use the scoring revision with that geometry for
local generation, or use the current pinned garage release. Retrain rather
than mixing old-width demos into the new training data.

From the **scoring checkout**, install Godot and a PyTorch build appropriate
for your CUDA driver in the simulator virtual environment. This example
assumes its installer is `uv`:

```sh
SCORING="$PWD"
STARTER="$HOME/gp-starter"   # Your clone of this template
GODOT_VERSION=4.6.3-stable ./simulation/godot/get_godot.sh
export GODOT_BIN="$SCORING/simulation/godot/dl/Godot_v4.6.3-stable_linux.x86_64"
uv pip install --python "$PY" torch
```

Now run the **starter's** trainer, with the scoring checkout available only
for the simulator imports. This example generates data locally, so it works
even if the garage download is unavailable:

```sh
cd "$STARTER"
export PYTHONPATH="$SCORING"
xvfb-run -a "$PY" -m participants.gpu_train generate --track Spielberg \
  --samples-per-shard 512 --shards-per-track 3 --output "$OUT/godot-demos"
"$PY" -m participants.gpu_train fit --data "$OUT/godot-demos" \
  --epochs 20 --output "$OUT/grand-prix-weights"
```

Use `--device cpu` for a small smoke fit; CUDA is the default. Adjust
`--batch-size` to your GPU memory. Do not upload training data with the
weights: stage just `grand-prix.weights.npz`, then follow [public
practice](PRACTICE.md#public-spielberg-practice) and the
[submission checklist](SUBMISSION.md). A short training run checks the
pipeline but does not guarantee a clean lap or competitive pace.

The generator uses the same 320×240 Godot onboard renderer as Grand Prix
practice and racing. Its independent solo poses have no frame history or
radar targets. To learn from motion and traffic, fit on raw Godot shards
from `participants.driving_dataset generate --expanded` (for example,
`--track Spielberg --segment race_overtake --overtake-episodes 2 --race-stride 1`)
or on public practice captures. Use a real display or `xvfb-run` for data
generation and pass a shard, its containing directory, or the dataset root
with `--data` (repeatable). For an expanded dataset, passing either its root
or its `shards/` directory loads only the manifest's training split. Explicit
NPZ paths are used as given. For captured data, keep consecutive chunks of each driver in
the same directory. The trainer reconstructs history only for adjacent
ticks in the same rollout. Local traffic shards and practice captures
include the exact radar and car state; older garage shards do not.
Missing readings are masked; the current frame is duplicated when there
is no valid history.

`--camera-backend numpy` is for legacy reproduction only. Do not mix
legacy renderer data with Godot data by default.

## Fine-tune a pretrained vision encoder

This optional starter uses ImageNet ResNet-18 through its second residual
stage. It downsamples the onboard RGB frame to 96×64, retains a spatial grid
of features and adds measured speed to a small head that predicts steering
and target speed. Start by fitting the head with the encoder frozen, then
fine-tune the second residual stage at a lower learning rate. This is a
camera-and-speed baseline, not a traffic or pit strategy.

Download and verify the [private dataset](driving-dataset-card.md#download-and-verify).
The trainer reads its manifest, respects the training split when present,
and selects Godot map-reference and recovery shards from Spielberg, Spa,
Silverstone and Zandvoort. Use repeatable `--track` and `--segment` flags
to narrow the input further.

From **this starter checkout**, use a separate CUDA training environment.
Choose a matching PyTorch and torchvision build for your NVIDIA driver;
this example uses CUDA 12.8. The first fit downloads ImageNet weights;
export and worker startup use local files only.

```sh
STARTER="$PWD"
SCORING="$HOME/gp-scoring"  # full Grand Prix scoring checkout
OUT="$HOME/gp-pretrained"
DATASET="$HOME/gp-dataset"  # directory with manifest.json and shards/
python3 -m venv "$OUT/venv"
TRAIN_PY="$OUT/venv/bin/python"
"$TRAIN_PY" -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.8.0 torchvision==0.23.0
"$TRAIN_PY" -m pip install -r requirements.txt
export PYTHONPATH="$SCORING" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

"$TRAIN_PY" -m participants.pretrained_train fit --dataset "$DATASET" \
  --output "$OUT/pretrained.pt"
"$TRAIN_PY" -m participants.pretrained_train export --checkpoint "$OUT/pretrained.pt" \
  --output "$OUT/weights"
```

For a CPU smoke fit, add `--device cpu --limit-per-shard 16
--warmup-epochs 1 --finetune-epochs 1` to the fit command. Stage only
`weights/pretrained.weights.npz`, not the intermediate PyTorch checkpoint
or the dataset. The exporter folds batch normalization into the convolution
weights; the worker needs only NumPy and the simulator ABI. Export's
`--speed-cap` sets a target-speed ceiling in m/s (default 3.2).

For local testing only, use `participants.pretrained_policy:drive` instead of `driver:Drive` in the
[offline submission check](SUBMISSION.md#offline-worker-check) and
[Spielberg practice](PRACTICE.md#public-spielberg-practice), with
`WEIGHTS="$OUT/weights"`. Read p50, p95 and max action round-trip latency
in the result's telemetry summary. Test at race load before relying on solo
latency. To submit the pretrained policy, expose its class in `driver.py`
with `from participants.pretrained_policy import Driver as Drive` and
rerun the check as `driver:Drive` before
[submitting the pinned repositories](SUBMISSION.md#submit-in-the-team-garage).

## Distill a GPU-trained teacher into a fast student

Use the [offline distillation recipe](DISTILLATION.md) to train a larger
camera policy on your GPU, then deploy a small NumPy student and compare
its 50 ms action latency and lap times with the teacher and Rookie.

## Train from the downloaded Rookie dataset (legacy)

Set `DATASET` as in the [dataset card](driving-dataset-card.md#download-and-verify).
This fits the Rookie architecture **from scratch**, without loading any base
checkpoint or simulator maps. It learns from the vision, map-reference and
recovery shards.

```sh
"$PY" -m participants.driving_dataset train --dataset-dir "$DATASET" \
  --output "$OUT/dataset-scratch/weights/rookie.weights.npz"
```

### Select maps for simulation

Spielberg, Spa, Silverstone and Zandvoort are bundled with the scoring
checkout; no map download is needed for event practice. For the legacy
recipes below, point `MAPS` to those bundled maps:

```bash
MAPS="$PWD/simulation/tracks"
```

### Generate fresh demos and train from scratch

```sh
mkdir -p "$OUT/vision-scratch/weights"
"$PY" -m participants.rookie demos --vision --map Spielberg --map-dir "$MAPS" \
  --seed 10 --output "$OUT/vision-scratch/Spielberg.npz"
"$PY" -m participants.rookie demos --vision --map Spa --map-dir "$MAPS" \
  --seed 11 --output "$OUT/vision-scratch/Spa.npz"
"$PY" -m participants.rookie train \
  --demos "$OUT/vision-scratch/Spielberg.npz" --demos "$OUT/vision-scratch/Spa.npz" \
  --output "$OUT/vision-scratch/weights/rookie.weights.npz"
```

The generator records the camera-only planner driving a simulated lap per circuit and labeling extra perturbed poses for recovery. A fresh quadratic student learns steering and target speed from RGB road geometry and measured speed. It uses the shared road detector at inference, not the teacher's planner or a map. Each archive pairs the observed frame and speed with that tick's teacher action.

Load the archive with `numpy.load(path, allow_pickle=False)`: `frames` contains legacy NumPy RGB images (`N × 120 × 160 × 3`, uint8), `speeds` is measured m/s, and `actions` contains steering in radians and target speed in m/s, in that order. For the race camera, use the [Godot generator above](#train-for-grand-prix-v1). Keep evaluation seeds separate from training seeds; for generalization, hold out whole circuits rather than nearby frames from the same lap.

**Optional on-ramps:** [fine-tune a Rookie base](ROOKIE.md#resume-on-pinned-map-reference-demos) or train a pooled-RGB pixel starter on the same circuits:

```sh
mkdir -p "$OUT/pixel-base"
"$PY" -m participants.train --map Spielberg --map Spa --map-dir "$MAPS" \
  --seed 42 --samples 4000 --output "$OUT/pixel-base/track.weights.npz"
```

For pixel post-training, supply a compatible `track.weights.npz` and
map-reference demos from the matching geometry. This keeps the base's
normalization, initializes from its weights, and scales teacher speed
labels to 68% before clipping to 1.0–3.35 m/s. With both base and demos,
this step doesn't run map simulation.

```sh
PIXEL_BASE="$OUT/pixel-base/track.weights.npz"
"$PY" -m participants.starter_training train pixel-posttrain \
  --base "$PIXEL_BASE" --output "$OUT/pixel-pinned" \
  --demos "$DATASET/shards/Spielberg_map_reference.npz" \
  --demos "$DATASET/shards/Spa_map_reference.npz"
```

Repeat `--demos` once per version-1 archive.

### Package a custom policy

For example, keep the classical camera planner for steering and fit a speed
cap from the teacher actions in a downloaded vision shard. Set `DATASET` as
above and `WEIGHTS` to a separate, empty staging directory:

```sh
WEIGHTS="$HOME/gp-custom-weights"
mkdir -p "$WEIGHTS"
"$PY" - "$DATASET" "$WEIGHTS" <<'PY'
from pathlib import Path
import sys
import numpy as np

dataset, weights = map(Path, sys.argv[1:])
with np.load(dataset / "shards/Spielberg_vision_lap.npz", allow_pickle=False) as shard:
    speed_labels = shard["actions"][~shard["is_recovery"], 1]
    np.savez(weights / "pace.weights.npz", speed_cap=np.quantile(speed_labels, 0.75))
PY
```

Replace `driver.py` **in your exported starter** with the driver below.
It loads only the custom checkpoint from `weights_dir`; don't route it
through the starter's generic loader, which recognizes different filenames.

```python
import numpy as np
from participants.cv_planner import Driver as Planner
from simulation.grand_prix.policy import Action


class Drive:
    def load(self, weights_dir):
        if weights_dir is None:
            raise FileNotFoundError("Stage pace.weights.npz in the weights directory")
        with np.load(weights_dir / "pace.weights.npz", allow_pickle=False) as checkpoint:
            self.speed_cap = float(checkpoint["speed_cap"])
        self.planner = Planner()

    def drive(self, observation):
        action = self.planner.drive(observation)
        return Action(action.steering_rad, min(action.target_speed_mps, self.speed_cap))


drive = Drive
```

Pass that source and weights directory to the [offline worker check](SUBMISSION.md#offline-worker-check)
and [Spielberg practice](PRACTICE.md#public-spielberg-practice). Keep the
training dataset out of both submission trees.

Check your checkpoint with the [local public-practice command](PRACTICE.md#public-spielberg-practice).
Use fresh seeds for evaluation. These are solo training-track checks, not
held-out-track or race results.

## Historical local CPU benchmarks

| Path | Measured median best lap · Spielberg | Historical target · Spielberg | Clean sessions · Spielberg |
| --- | --- | --- | --- |
| From scratch on vision demos | 75.700 s | 83 s | 10/10 |
| Rookie fine-tune (optional) | 72.910 s | 80 s | 10/10 |
| Pixel post-training (optional) | 97.965 s | 108 s | 10/10 |

These checkpoints ran against the clean worker source at
`410f2775decd30059b1796c4b62226f2d1edaeb4` on the old geometry. These times
do not establish targets on the race-1 geometry.

Before submission, use the [offline worker check](SUBMISSION.md#offline-worker-check)
with the exact source revision and staged weights for `driver:Drive`.
Alternate `--entry-point` values are local only. Stage only the files your
driver needs; keep demo archives out of both repositories. Then
[submit the pinned GitHub source and Hugging Face model repositories](SUBMISSION.md#submit-in-the-team-garage).
