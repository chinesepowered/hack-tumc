"""CPU-safe weight-loading example for the official Grand Prix policy ABI.

Copy or adapt this file as ``driver.py``. The judged worker is offline and CPU-only:
all checkpoint files must already be inside the pinned weights repository. Do not
call model hubs or download URLs during ``load``.
"""

from pathlib import Path

import numpy as np

from simulation.grand_prix.policy import Action, Observation

CHECKPOINT_FILE = "policy.pt"
CHECKPOINT_FORMAT = "cpu-safe-example-v1"
IMAGE_SIZE = (12, 16)  # height, width after CPU-side downsample
FEATURE_COUNT = IMAGE_SIZE[0] * IMAGE_SIZE[1] + 1


def require_torch():
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name == "torch":
            raise ModuleNotFoundError(
                "this example requires torch in the approved image; add a CPU torch "
                "dependency before submitting"
            ) from error
        raise
    return torch


def load_local_torch_checkpoint(weights_dir: Path | None, torch):
    """Load a staged checkpoint onto CPU memory; never fetch it at startup."""

    if weights_dir is None:
        raise ValueError(f"supply a weights directory containing {CHECKPOINT_FILE}")
    checkpoint_path = Path(weights_dir) / CHECKPOINT_FILE
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"missing staged checkpoint {checkpoint_path}; include {CHECKPOINT_FILE} "
            "in the pinned weights repository"
        )
    return torch.load(
        checkpoint_path,
        map_location=torch.device("cpu"),
        weights_only=True,
    )


def _build_model(torch):
    class TinyVisionPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Linear(FEATURE_COUNT, 64),
                torch.nn.ReLU(),
                torch.nn.Linear(64, 2),
            )

        def forward(self, features):
            return self.net(features)

    return TinyVisionPolicy()


class Driver:
    """Official ABI entry point: load once, then drive once per tick."""

    def load(self, weights_dir: Path | None) -> None:
        torch = require_torch()
        checkpoint = load_local_torch_checkpoint(weights_dir, torch)
        if (
            not isinstance(checkpoint, dict)
            or checkpoint.get("format") != CHECKPOINT_FORMAT
            or not isinstance(checkpoint.get("state_dict"), dict)
        ):
            raise ValueError(f"expected a {CHECKPOINT_FORMAT} checkpoint with a state_dict")

        device = torch.device("cpu")
        self._torch = torch
        self._device = device
        self._model = _build_model(torch)
        self._model.load_state_dict(checkpoint["state_dict"])
        self._model.to(device)
        self._model.eval()

    def drive(self, observation: Observation) -> Action:
        model = getattr(self, "_model", None)
        if model is None:
            raise RuntimeError("load(weights_dir) must complete before drive()")
        torch = self._torch

        gray = np.asarray(observation.frame, dtype=np.float32).mean(axis=2) / 255.0
        with torch.no_grad():
            image = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0).to(self._device)
            image = torch.nn.functional.interpolate(image, size=IMAGE_SIZE, mode="area")
            speed = torch.tensor([[float(observation.speed_mps)]], dtype=torch.float32, device=self._device)
            features = torch.cat((image.reshape(1, -1), speed), dim=1)
            output = model(features)[0]

        steering = float(output[0].item())
        target_speed = float(output[1].item())
        return Action(
            steering_rad=float(np.clip(steering, -0.4189, 0.4189)),
            target_speed_mps=max(0.0, target_speed),
        )
