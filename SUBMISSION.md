# Prepare a driver for submission

The judged policy worker runs offline with a fixed minimal environment, without organizer or team configuration variables and without secrets. Your driver must work from the pinned source tree and the staged weights tree alone; it cannot download model files, read credentials or depend on environment variables at startup. The included starter policies run on CPU.

## Official worker ABI v1

The official entry point is `driver:Drive`. The portal has no entry-point override; if you use a custom policy, expose it as `Drive` in your pinned `driver.py`. The existing lowercase `driver:drive` and any alternate `--entry-point` examples are for local tools. At worker startup the official runner imports `Drive`; if it is a class, the runner instantiates it with no arguments. If it exposes `load(weights_dir)`, the runner calls that method once with the local staged weights directory (or `None` when no weights were supplied). Each control tick then calls `drive(observation)` — or calls the entry point directly if it is a function — and requires an instance of `simulation.grand_prix.policy.Action`.

- `observation.frame` is a NumPy `uint8` RGB array, normally `(240, 320, 3)` from the Godot onboard camera. Legacy tools and preflight may use other dimensions.
- `observation.previous_frame` is the same driver's RGB image from the preceding control tick, with the same shape and dtype. It is `None` on the first tick, after a gap in observations, or in tools without frame history. Existing drivers and checkpoints can keep using `frame` unchanged.
- `observation.speed_mps` is instantaneous speed in meters per second.
- `observation.tick` is the zero-based control tick. The `observation.phase` is `race` for wheel-to-wheel events, and `practice`, `preflight`, or `official` for standalone runs.
- `observation.opponents` contains four nearest-car readings with relative offsets, gap, closing speeds, heading, and physics chassis dimensions. Use each slot's `valid` mask; solo runs have four zero-filled slots. See the [opponent radar schema](https://github.com/Zakee47/cognition-grand-prix/blob/main/participants/SUBMISSION.md#opponent-radar).
- `observation.car_state` may be absent. When present, it contains `damage_fraction`, `tyre_wear` (both 0–1), `tyre_compound` (`"soft"`, `"medium"`, or `"hard"`), and cumulative `track_limit_strikes`.
- `Action.steering_rad` must be finite and `Action.target_speed_mps` must be finite and nonnegative.
- Optional `load` failures and missing Python packages fail the run. The error should name the missing package or staged file clearly.

### Tyres and pit stops

In Level 3 (Elite) wheel-to-wheel races and public Grand Prix portal practice,
`observation.tyre_wear` ranges from `0.0` (fresh) to `1.0` (fully worn).
Tools without tyre and pit simulation may leave it and `observation.situation`
unset. The available dry compounds are `"soft"` (most peak grip, fastest wear),
`"medium"` (balanced), and `"hard"` (least peak grip, slowest wear).

When present, `situation` includes:

- Timing and grip: `position`, `lap`, `total_laps`, `gap_ahead_m`, `gap_behind_m`, `grip_fraction`.
- Tyres: `tyre_compound`, `tyre_age_laps`, `compounds_used`, `track_degradation`, `track_abrasion`, `two_compound_satisfied`.
- Pit strategy: `pit_window_open`, `pit_status`, `pit_requested`, `pit_compound_requested`, `mandatory_stop_served`.

Optionally implement `choose_starting_tyre(race_info) -> str` on your policy
object to choose a compound before driving (default: `"medium"`).
`race_info` includes `track_length_m`, `total_laps`, `track_degradation`,
`track_abrasion`, `available_compounds`, `compounds`,
`pit_window_start_lap`, `pit_window_end_lap`, `mandatory_pit` and
`mandatory_two_compounds`.
See [`participants/tyre_strategy.py`](participants/tyre_strategy.py).

Return `Action(steering_rad, target_speed_mps, pit_request=True, pit_compound="hard")`
(or choose `"soft"` or `"medium"`) to queue a stop at the next eligible pit
approach and select the next compound. The default ten-lap Elite race has a
pit window on laps 2–9. Mandatory pit races require using at least two
different dry compounds; one or two stops are permitted. Two- and
three-argument `Action` values remain compatible. The [team telemetry download](PRACTICE.md#portal-practice)
has separate `tyre` and `pit` groups; these are not policy observation fields.

### Slipstream and dirty air

[Slipstream and dirty air](https://github.com/Zakee47/cognition-grand-prix/pull/126)
are enabled in Grand Prix wheel-to-wheel racing. Following a moving car
in line can add a tow on straights, subject to the race speed limit and
any damage-related speed cap. There's no tow under yellow or when you
lower your target to brake. The wake extends to a one-second gap
(distance along the leading car's heading divided by the follower's speed).
The tow is zero at gaps of 0.30 s or less; its close-gap multiplier ramps
to 1.0 at 0.60 s, while the wake itself weakens with distance.
Dirty air reduces cornering grip and can still apply at gaps too short
for a tow. Solo practice and qualifying don't exercise these effects.

There are no new observation or action fields. Use valid entries in
`observation.opponents` to estimate whether you're in a wake.
`observation.situation.grip_fraction` reflects overall grip, including
dirty air, not the isolated aero loss. The per-car `slipstream_gain_mps`
and `dirty_air_grip_loss` values are race telemetry, not policy inputs.

Shared local races use a **50 ms wall-clock action deadline** by default. It
covers the request/reply round trip, not just model inference. Load and warm
up the model before the first action where possible, and check latency with
opponents visible and all cars active. Passing solo practice does not
establish race deadline headroom. A local worker timeout closes its process;
a subsequent worker-not-ready error is not evidence of a second slow action.

The official Python worker decodes the JSON-lines request for you. It carries `shape` and base64-encoded current RGB bytes in `frame`, with `opponents` and optional `car_state`, `situation`, and `tyre_wear`. `has_previous_frame: true` tells the worker to reuse the preceding current frame from the same contiguous tick stream; a second image is not sent on the wire.

The included [`participants/worker_policy.py`](participants/worker_policy.py) loads a single `grand-prix.weights.npz`, `rookie.weights.npz`, `track.weights.npz`, or `toy.weights.json` from the supplied local directory. The Grand Prix policy uses NumPy at inference; PyTorch is only needed to fit weights.

## CPU-safe weight loading

Use [`participants/cpu_safe_loading_example.py`](participants/cpu_safe_loading_example.py) as the reference pattern for PyTorch-style checkpoints. The important properties are:

1. read only files already inside `weights_dir`;
2. call `torch.load(..., map_location=torch.device("cpu"), weights_only=True)`;
3. move the model with `.to(torch.device("cpu"))` and use CPU tensors for inference;
4. do not use `torch.hub`, Hugging Face hub download helpers, URLs or network-backed `from_pretrained` calls during worker startup;
5. if a framework supports local loading, pass its explicit local-only option (for example `local_files_only=True`) and point it at a directory inside the pinned weights tree.

Package every required weight or tokenizer file in the pinned weights repository. A missing file should raise a clear `FileNotFoundError` before inference starts.

## Before submitting

1. Record the source revision, dependency versions, training command/seed and checkpoint artifact needed to reproduce your run.
2. Reload the checkpoint from local staged files and complete a local lap with [the practice instructions](PRACTICE.md).
3. Confirm that the exact entry point starts without organizer environment variables, GPU visibility or network access. A successful local practice lap is not official validation.

### Submit in the team garage

Open [Team garage](https://cognition-grand-prix.vercel.app/garage) → **Event rounds** → **Submit**.
Provide both repository pins:

| Artifact | Repository root | Commit |
| --- | --- | --- |
| Policy source | `https://github.com/TEAM/POLICY` | Full 40-character hexadecimal GitHub commit SHA |
| Weights | `https://huggingface.co/TEAM/WEIGHTS` (a model repository) | Full 40-character hexadecimal Hugging Face commit SHA |

Use the root URLs, not file links, branch URLs, tags, or shortened hashes.
Grant the organizers access to both repositories if private; the Hugging Face
model must not be gated. The portal issues a receipt and then checks access
and exact revisions with both providers. Check the receipt for validation
status. For Grand Prix weekends, you can replace the pins during the
scheduled [practice window](PRACTICE.md#portal-practice); the latest entry
locks automatically at the cutoff. Hidden rounds accept and preflight
revisions during this window without a practice preview on the private circuit.

### Offline worker check

Use an up-to-date scoring checkout and the `PY`, `STARTER` and `WEIGHTS` paths in
[public Spielberg practice](PRACTICE.md#public-spielberg-practice). Set
`STARTER` to an exported source tree without a `.git` directory (see the
[local intake rehearsal](#local-intake-rehearsal)) and stage weights separately.
Run the same static content checks as submission intake, without importing your policy:

```sh
"$PY" -m participants.check_submission --source "$STARTER" --weights "$WEIGHTS"
```

The default entry point is `driver:Drive`. Bind `Drive` explicitly in
`driver.py`: define it, assign it, or re-export it by name (e.g.
`from participants.my_policy import Driver as Drive`). A bare type annotation,
wildcard import or dynamic-only export does not declare the binding for the
static check. Passing it does not prove the policy will load.

The command prints a local `sha256:…` weights tree digest. Pass
`--weights-sha` to compare against a previously recorded local digest, or
`--receipt path/to/receipt.json` to validate optional schema-1 portal-format
receipt JSON and check its weights digest if it carries one. These checks
do not verify remote revisions or access; the portal still checks the two
40-character commit SHAs after receipt.

To also execute your **trusted local policy**, use `--smoke` on Linux with
unprivileged user/network namespaces enabled:

```sh
env -i PATH=/usr/local/bin:/usr/bin:/bin HOME="$HOME" CUDA_VISIBLE_DEVICES= \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 unshare -Urn \
  "$PY" -m participants.check_submission --source "$STARTER" --weights "$WEIGHTS" \
  --entry-point driver:Drive --smoke
```

This checks worker startup from your source tree, staged weights and two
synthetic preflight actions without external network access. If `unshare` is unavailable or denied, use a
Linux environment that supports it; running without it is not an offline check.
This is only for your own trusted code: the namespace is not a filesystem
sandbox, and the check does not score driving or verify provider access.

### Local intake rehearsal

A plain starter export has no Git history. Commit the source files in the
starter's own local Git repository before recording a pin; do not add weights
or credentials to it. If you already cloned the starter as a Git repo, skip
initializing it and commit just your reviewed changes. The following is for a
fresh, unchanged export, with your Git author identity already configured:

```sh
git -C "$STARTER" init
git -C "$STARTER" add .gitignore README.md PRACTICE.md ROOKIE.md RULES.md SUBMISSION.md TRAINING.md \
  driver.py driving-dataset-card.md 'participants/*.py' requirements.txt test_grand_prix.py
git -C "$STARTER" commit -m "Pin starter policy for local rehearsal"
git -C "$STARTER" rev-parse HEAD
```

To check the committed tree rather than live edits, export that exact revision
to a fresh temporary directory, set `STARTER` to it, and rerun the offline
worker check with the same external weights directory:

```sh
PINNED="$(mktemp -d)"
git -C "$STARTER" archive HEAD | tar -xf - -C "$PINNED"
STARTER="$PINNED"
```

This does not push or publish anything. It checks local artifact startup, not
portal receipt handling. The [organizer's offline bridge rehearsal](https://github.com/Zakee47/cognition-grand-prix/blob/devin/grand-prix-race-and-time-trial/docs/official-compute.md#offline-portal-filesystem-bridge)
exercises the intake queue with exact fixture pins.
