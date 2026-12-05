"""Pure-PyTorch ResNet-18 (stages 1-3) Grand Prix driving policy.

Zero external hub or torchvision dependencies at inference time.
Runs on CUDA (H100) when available with automatic CPU fallback.
Includes physics-aware radar safety assist and mandatory 2-compound pit strategy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .tyre_strategy import (
    DEFAULT_COMPOUND_SPECS,
    choose_pit_compound,
    choose_starting_tyre as default_starting_tyre,
    recommend_pit_action,
)

CHECKPOINT_FILE = "gp_resnet_v1.pt"
CHECKPOINT_FORMAT = "gp-resnet18-l3-v1"

# Horizon crop on 240x320 Godot frames: drop top 80px of pure sky -> 160x320 ROI -> 96x192 input
CROP_TOP_FRAC = 80 / 240  # 1/3 from top
INPUT_HEIGHT = 96
INPUT_WIDTH = 192

STEER_LIMIT = 0.4189
STEER_SCALE = 0.4
SPEED_SCALE = 8.0

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Context vector: [speed_mps/8.0, tyre_wear, has_tyre_wear, is_race]
NUM_SCALAR_FEATURES = 4


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: nn.Module | None = None) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.relu(out + identity)
        return out


def _make_layer(inplanes: int, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
    downsample = None
    if stride != 1 or inplanes != planes:
        downsample = nn.Sequential(
            nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(planes),
        )
    layers = [BasicBlock(inplanes, planes, stride=stride, downsample=downsample)]
    for _ in range(1, blocks):
        layers.append(BasicBlock(planes, planes))
    return nn.Sequential(*layers)


class GrandPrixResNet(nn.Module):
    """Truncated ResNet-18 (through layer3, 256 ch) with spatial bottleneck + scalar context.

    Layer names (conv1, bn1, layer1, layer2, layer3) match torchvision.models.resnet18
    so ImageNet-1K pretrained weights can be loaded directly during training.
    """

    def __init__(self, dropout: float = 0.15) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = _make_layer(64, 64, blocks=2, stride=1)
        self.layer2 = _make_layer(64, 128, blocks=2, stride=2)
        self.layer3 = _make_layer(128, 256, blocks=2, stride=2)

        # For 96x192 input -> after layer3: (B, 256, 6, 12)
        # Spatial compression preserves left/right and near/far geometry
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(256, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        # 32 * 6 * 12 = 2304 + 256 (global avg pool) + NUM_SCALAR_FEATURES (4) = 2564
        feat_dim = 32 * 6 * 12 + 256 + NUM_SCALAR_FEATURES

        self.head = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 2),  # [steer_norm, speed_norm]
        )

        # Auxiliary training head (curvature, is_recovery, has_traffic) - unused at inference
        self.aux_head = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 3),
        )

        self.register_buffer(
            "mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )

    def forward_features(self, x: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, H, W) float in [0, 1]
        x = (x - self.mean) / self.std
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        spatial = self.spatial_proj(x)
        if spatial.shape[-2:] != (6, 12):
            spatial = F.adaptive_avg_pool2d(spatial, (6, 12))
        gap = x.mean(dim=(2, 3))
        return torch.cat((spatial.flatten(1), gap, scalars), dim=1)

    def forward(self, x: torch.Tensor, scalars: torch.Tensor, return_aux: bool = False):
        feat = self.forward_features(x, scalars)
        action = self.head(feat)
        if return_aux:
            return action, self.aux_head(feat)
        return action


def preprocess_frame_numpy(frame: np.ndarray) -> torch.Tensor:
    """Crop sky ROI (bottom 2/3) and resize to (1, 3, 96, 192) float32 in [0, 1]."""
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB frame, got shape {arr.shape}")
    h = arr.shape[0]
    crop_top = int(round(h * CROP_TOP_FRAC))
    if h - crop_top >= 16:
        arr = arr[crop_top:]
    # HWC uint8 -> NCHW float32 [0, 1]
    tensor = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32)
    tensor.mul_(1.0 / 255.0)
    if tensor.shape[-2:] != (INPUT_HEIGHT, INPUT_WIDTH):
        tensor = F.interpolate(tensor, size=(INPUT_HEIGHT, INPUT_WIDTH), mode="bilinear", align_corners=False)
    return tensor


def _radar_assist(
    steering: float,
    target_speed: float,
    speed_mps: float,
    opponents: Any,
) -> tuple[float, float]:
    """Conservative physics-based collision avoidance & overtaking assist using 4-slot radar.

    No-op in solo practice / qualifying when all opponent slots have valid=False.
    """
    if not opponents:
        return steering, target_speed

    valid_opps = []
    for opp in opponents:
        is_valid = getattr(opp, "valid", False) if not isinstance(opp, dict) else opp.get("valid", False)
        if is_valid:
            valid_opps.append(opp)
    if not valid_opps:
        return steering, target_speed

    def _get(obj: Any, name: str, default: float = 0.0) -> float:
        val = getattr(obj, name, default) if not isinstance(obj, dict) else obj.get(name, default)
        return float(val) if val is not None else default

    # Check if left/right sides are clear of side-by-side cars
    left_blocked = False
    right_blocked = False
    closest_ahead = None
    closest_ahead_long = 999.0

    for opp in valid_opps:
        lon = _get(opp, "longitudinal_m")
        lat = _get(opp, "lateral_m")
        # Side-by-side check (positive lateral_m is left in F1TENTH/vehicle frame)
        if -1.8 <= lon <= 2.2:
            if 0.35 < lat < 2.2:
                left_blocked = True
            elif -2.2 < lat < -0.35:
                right_blocked = True
        # Directly ahead in our lane
        if 0.2 < lon < 4.5 and abs(lat) < 0.75:
            if lon < closest_ahead_long:
                closest_ahead_long = lon
                closest_ahead = opp

    if closest_ahead is not None:
        lon = _get(closest_ahead, "longitudinal_m")
        lat = _get(closest_ahead, "lateral_m")
        closing = _get(closest_ahead, "closing_speed_mps")

        # Gentle lateral pass nudge if we are closing and the open side is clear
        if closing > 0.15 and lon < 3.8 and abs(steering) < 0.22:
            # Move away from the opponent's lateral offset (positive steer = left)
            prefer_left = lat <= 0.0
            if prefer_left and not left_blocked:
                nudge = min(0.08, 0.04 * (3.8 - lon) / 2.5)
                steering = float(np.clip(steering + nudge, -STEER_LIMIT, STEER_LIMIT))
            elif (not prefer_left) and not right_blocked:
                nudge = min(0.08, 0.04 * (3.8 - lon) / 2.5)
                steering = float(np.clip(steering - nudge, -STEER_LIMIT, STEER_LIMIT))

        # Avoid rear-end contact (damage reduces top speed and grip)
        if lon < 1.8 and closing > 0.25:
            safe_speed = max(1.2, speed_mps - 0.6 * closing)
            target_speed = min(target_speed, safe_speed)

    return steering, target_speed


class Driver:
    """Official Cognition Grand Prix policy entry point (driver:Drive)."""

    def __init__(self) -> None:
        self._models: list[GrandPrixResNet] = []
        self._device: torch.device = torch.device("cpu")
        self._speed_scale_boost: float = 1.0
        self._track_length_m: float = 400.0
        self._max_speed_cap: float = 7.4

    def choose_starting_tyre(self, race_info: dict) -> str:
        self._track_length_m = float(race_info.get("track_length_m", 400.0))
        return default_starting_tyre(race_info)

    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise ValueError(f"Supply a weights directory containing {CHECKPOINT_FILE}")
        weights_dir = Path(weights_dir)
        ckpt_path = weights_dir / CHECKPOINT_FILE
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"Missing staged checkpoint {ckpt_path}; stage {CHECKPOINT_FILE} in the weights repository"
            )

        payload = torch.load(ckpt_path, map_location=torch.device("cpu"), weights_only=True)
        if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"Expected {CHECKPOINT_FORMAT} checkpoint in {ckpt_path}")

        self._speed_scale_boost = float(payload.get("speed_boost", 1.0))
        self._max_speed_cap = float(payload.get("max_speed_cap", 7.4))

        state_dicts = payload.get("ensemble_state_dicts")
        if state_dicts is None:
            state_dicts = [payload["state_dict"]]

        # Use H100/CUDA when available in official sandbox; fall back cleanly to CPU offline
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        models: list[GrandPrixResNet] = []
        for raw_state in state_dicts:
            model = GrandPrixResNet(dropout=0.0)
            state = {k: (v.float() if v.is_floating_point() else v) for k, v in raw_state.items()}
            model.load_state_dict(state, strict=False)
            model.eval()
            model.to(device)
            models.append(model)

        self._device = device
        self._models = models

        # Warmup forward pass during load() so first tick has zero JIT/CUDA-init latency
        with torch.inference_mode():
            dummy_img = torch.zeros((1, 3, INPUT_HEIGHT, INPUT_WIDTH), dtype=torch.float32, device=device)
            dummy_sc = torch.zeros((1, NUM_SCALAR_FEATURES), dtype=torch.float32, device=device)
            for m in self._models:
                _ = m(dummy_img, dummy_sc)
            if device.type == "cuda":
                torch.cuda.synchronize()

    def _decide_pit(self, observation: Any) -> tuple[bool, str | None]:
        situation = getattr(observation, "situation", None)
        if situation is None or not getattr(situation, "pit_window_open", False):
            return False, None
        if getattr(situation, "pit_requested", False):
            return False, None

        pit_req, pit_comp = recommend_pit_action(observation, track_length_m=self._track_length_m)
        if pit_req:
            return True, pit_comp

        # Safety net: guarantee we NEVER miss the mandatory stop on the penultimate lap of the window
        mandatory_served = bool(getattr(situation, "mandatory_stop_served", False))
        used = tuple(getattr(situation, "compounds_used", ()))
        two_comp_ok = bool(getattr(situation, "two_compound_satisfied", len(set(used)) >= 2))
        lap = int(getattr(situation, "lap", 1))
        total_laps = int(getattr(situation, "total_laps", 10))
        if (not mandatory_served or not two_comp_ok) and lap >= max(2, total_laps - 2):
            comp = str(getattr(situation, "tyre_compound", "medium"))
            next_comp = choose_pit_compound(
                current_compound=comp,
                compounds_used=used or (comp,),
                remaining_laps=max(1, total_laps - lap),
                track_degradation=float(getattr(situation, "track_degradation", 1.0)),
                total_laps=total_laps,
                track_length_m=self._track_length_m,
                two_compound_satisfied=two_comp_ok,
            )
            return True, next_comp
        return False, None

    def drive(self, observation: Any):
        from simulation.grand_prix.policy import Action

        if not self._models:
            raise RuntimeError("load(weights_dir) must be called before drive()")

        speed_mps = float(getattr(observation, "speed_mps", 0.0))
        if not np.isfinite(speed_mps):
            speed_mps = 0.0
        car_state = getattr(observation, "car_state", None)
        situation = getattr(observation, "situation", None)
        phase = str(getattr(observation, "phase", "practice"))

        wear = getattr(observation, "tyre_wear", None)
        if wear is None and car_state is not None:
            wear = getattr(car_state, "tyre_wear", None)
        has_wear = 1.0 if (wear is not None and np.isfinite(wear)) else 0.0
        wear_val = float(wear) if has_wear > 0.5 else 0.0
        is_race = 1.0 if phase == "race" else 0.0

        img = preprocess_frame_numpy(observation.frame).to(self._device, non_blocking=False)
        scalars = torch.tensor(
            [[speed_mps / SPEED_SCALE, wear_val, has_wear, is_race]],
            dtype=torch.float32,
            device=self._device,
        )

        with torch.inference_mode():
            steer_sum = 0.0
            speed_sum = 0.0
            for m in self._models:
                out = m(img, scalars)[0]
                steer_sum += float(out[0].item())
                speed_sum += float(out[1].item())
            inv_n = 1.0 / len(self._models)
            steer_norm = steer_sum * inv_n
            speed_norm = speed_sum * inv_n

        steering = float(np.clip(steer_norm * STEER_SCALE, -STEER_LIMIT, STEER_LIMIT))
        target_speed = float(np.clip(speed_norm * SPEED_SCALE * self._speed_scale_boost, 0.8, self._max_speed_cap))

        # Grip-aware cornering speed scaling (handles worn tyres & dirty air in corners)
        if situation is not None:
            grip = getattr(situation, "grip_fraction", None)
            if grip is not None and grip < 0.92 and abs(steering) > 0.08:
                corner_weight = min(1.0, (abs(steering) - 0.08) / 0.22)
                grip_scale = 1.0 - corner_weight * (1.0 - float(np.sqrt(max(0.45, float(grip)))))
                target_speed = min(target_speed, max(0.8, target_speed * grip_scale))

        # Conservative radar collision avoidance & overtaking assist (no-op in solo runs)
        opponents = getattr(observation, "opponents", ())
        steering, target_speed = _radar_assist(steering, target_speed, speed_mps, opponents)

        pit_request, pit_compound = self._decide_pit(observation)
        return Action(
            steering_rad=float(np.clip(steering, -STEER_LIMIT, STEER_LIMIT)),
            target_speed_mps=float(max(0.0, target_speed)),
            pit_request=pit_request,
            pit_compound=pit_compound,
        )
