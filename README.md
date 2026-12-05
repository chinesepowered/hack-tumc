# Cognition Grand Prix contestant starter

Train a starter driver on onboard video, speed, car state and opponent radar, then submit an exact private source revision plus an exact weights revision. This lightweight repository is the only tree contestants need to copy; it intentionally omits the simulator, track assets and race operations artifacts.

## Start here

For local development, use Python 3.10 or newer from this repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m participants.selftest
```

The smoke test trains, saves, reloads and drives a checkpoint from scratch. A successful run prints JSON with `"valid": true` and `"reason": "completed"`. It does not use a cloud account or download a model.

With the scoring checkout on `PYTHONPATH` as in [training](TRAINING.md#train-for-grand-prix-v1), run `"$PY" -m unittest` from this starter to test the Grand Prix observation and checkpoint path.

For the public circuits, [train the Grand Prix starter](TRAINING.md#train-for-grand-prix-v1) on your allocated GPU using the same 320×240 Godot onboard view as the competition. Race 1 uses real circuit widths (roughly 12–15 m) in both physics and the onboard view. Retrain with the [current garage dataset](driving-dataset-card.md#download-and-verify) or regenerate examples on the new geometry; don't mix in old-width data. The toy checkpoint below only runs the lightweight starter track.

To start with ImageNet weights instead, [fine-tune the pretrained vision starter](TRAINING.md#fine-tune-a-pretrained-vision-encoder). It learns steering and target speed on your GPU, then exports a standalone NumPy checkpoint that runs on CPU without network access.

Train a toy checkpoint for local smoke tests:

```sh
python -m participants.train --output toy.weights.json
```

## Hardware and runtime

- **GPU:** Each portal practice attempt and each qualifying run gets an isolated sandbox requesting one NVIDIA H100. In the race, all policy processes share the race job's single H100 allocation; there is no dedicated race GPU per team.
- **Official image:** Python 3.12 and PyTorch 2.6.0 with CUDA 12.4 (the PyTorch `cu124` build).
- **Action deadline:** The race allows 50 ms of wall-clock time per action request/reply, including transport, worker-side decoding, policy execution and sending the reply. It is not a model-only inference budget and does not include rendering the frame. Grand Prix practice and qualifying use a 100 ms action deadline.
- **Artifact limits:** The GitHub source tree and the Hugging Face model tree each have a 100 MiB total limit, a 25 MiB per-file limit and a 2,000-file limit.
- **Startup:** The preflight startup handshake has a 10-second timeout; practice, qualifying and race use 15 seconds. The worker must import the entry point, construct the policy if it is a class, and finish any `load(weights_dir)` before it reports ready. Sandbox provisioning is outside the handshake timer.
- **Policy I/O:** At each control tick, the worker receives a 320×240 RGB `uint8` frame, speed in m/s, tick and phase, plus previous-frame history when available, four opponent slots, and optional car state, tyre wear and race situation. Return an `Action` with steering in radians and a nonnegative target speed in m/s, plus optional `pit_request` and `pit_compound` fields. See the [full policy contract](SUBMISSION.md).
- **Practice and submission:** During the [15-minute wall-clock portal practice window](PRACTICE.md#portal-practice), you can replace your [pinned submission](#submission-shape) before the cutoff. The latest entry locks when qualifying starts, and the qualifying grid sets the race start order.

## Submission shape

- The official entry point is `driver:Drive`; `driver:drive` remains available for existing local tools.
- `driver.py` delegates to `participants.worker_policy.Driver`, which loads a single `grand-prix.weights.npz`, `rookie.weights.npz`, `track.weights.npz`, or `toy.weights.json` from the staged weights directory supplied by the official runner.
- In the [team garage](https://cognition-grand-prix.vercel.app/garage), submit the GitHub source repository root URL and its full 40-character hexadecimal commit SHA, plus the Hugging Face model repository root URL and its own full 40-character hexadecimal commit SHA.
- Make both repositories accessible to the organizers. The model repository may be private but must not be gated. The portal verifies the pins after issuing the receipt. Keep trained weights and secrets out of the source repository.

Read the [practice rules](RULES.md), the [practice guide](PRACTICE.md), and the [policy contract and submission checklist](SUBMISSION.md) before replacing the starter model.
If you started from a plain export, follow the [local Git pin and intake rehearsal](SUBMISSION.md#local-intake-rehearsal) before publishing anything.

## What to change

| File | What to change |
| --- | --- |
| [`participants/model.py`](participants/model.py) | Replace the learned model and its factory without changing the practice entry points. |
| [`participants/cpu_safe_loading_example.py`](participants/cpu_safe_loading_example.py) | Reference judged-worker pattern for loading staged weights onto CPU without startup downloads. |
| [`participants/train.py`](participants/train.py) | Replace the training routine; the starter fits a small model to steering demonstrations from the toy simulator. |
| [`participants/config.py`](participants/config.py) | Provisional camera, speed, timestep and lap limit. |
| [`participants/sim_adapter.py`](participants/sim_adapter.py) | Offline simulator boundary: reset, observation and step. The toy teacher is used only during training. |
