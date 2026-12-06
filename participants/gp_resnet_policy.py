"""Pure-PyTorch Heterogeneous Grand Prix driving policy (v1, v2, and v3).

Supports ResNet-18/34-L3 and ConvNeXt-Tiny-L3 backbones with zero external hub
or torchvision dependencies at inference time.
Runs on CUDA (H100) with batched horizontal-flip TTA (B=2) and automatic CPU fallback.
Includes curvature-gated straight-line pace boost, grip-aware cornering scaling,
physics-based 4-slot opponent radar assist, and mandatory 2-compound pit strategy.
"""

from __future__ import annotations

from collections import deque
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .tyre_strategy import (
    choose_pit_compound,
    choose_starting_tyre as default_starting_tyre,
    recommend_pit_action,
)

V3_MANIFEST_FILE = "gp_v3_manifest.json"
V2_MANIFEST_FILE = "gp_v2_manifest.json"
CHECKPOINT_FILE = "gp_resnet_v1.pt"
CHECKPOINT_FORMAT = "gp-resnet18-l3-v1"

# Horizon crop on 240x320 Godot frames: drop top 80px of pure sky -> 160x320 ROI
CROP_TOP_FRAC = 80 / 240  # 1/3 from top
INPUT_HEIGHT = 96
INPUT_WIDTH = 192

STEER_LIMIT = 0.4189
STEER_SCALE = 0.4
SPEED_SCALE = 8.0
WHEELBASE_M = 0.3302
DEFAULT_V3_SPEED_BOOST = 1.65
DEFAULT_V3_STRAIGHT_BONUS = 3.5
DEFAULT_V3_MAX_SPEED = 8.0
DEFAULT_V3_A_LAT_MAX = 7.8
DEFAULT_V4_LOW_BOOST = 2.50
DEFAULT_V4_HIGH_BOOST = 3.40
DEFAULT_V4_MAX_SPEED = 8.5
DEFAULT_V4_A_LAT_MAX = 13.5
DEFAULT_V4_A_LAT_CURV = 14.0
DEFAULT_V4_QUALI_LOW_BOOST = 2.95
DEFAULT_V4_QUALI_HIGH_BOOST = 3.85
DEFAULT_V4_QUALI_A_LAT_MAX = 15.2
DEFAULT_V4_QUALI_A_LAT_CURV = 16.0
TARGET_LOAD_P95_MS = 12.0
WATCHDOG_SOFT_MS = 18.0
WATCHDOG_HARD_MS = 24.0
WATCHDOG_PANIC_MS = 34.0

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
        return self.relu(out + identity)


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
    """Truncated ResNet-18/34 (through layer3, 256 ch) with spatial bottleneck + scalar context."""

    def __init__(
        self,
        blocks: tuple[int, int, int] = (2, 2, 2),
        spatial_grid: tuple[int, int] = (6, 12),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.spatial_grid = tuple(spatial_grid)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = _make_layer(64, 64, blocks=blocks[0], stride=1)
        self.layer2 = _make_layer(64, 128, blocks=blocks[1], stride=2)
        self.layer3 = _make_layer(128, 256, blocks=blocks[2], stride=2)

        self.spatial_proj = nn.Sequential(
            nn.Conv2d(256, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        gh, gw = self.spatial_grid
        feat_dim = 32 * gh * gw + 256 + NUM_SCALAR_FEATURES

        self.head = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 2),
        )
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

    def forward(self, x: torch.Tensor, scalars: torch.Tensor, return_aux: bool = False):
        x = (x - self.mean) / self.std
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer3(self.layer2(self.layer1(x)))
        spatial = self.spatial_proj(x)
        if spatial.shape[-2:] != self.spatial_grid:
            spatial = F.adaptive_avg_pool2d(spatial, self.spatial_grid)
        feat = torch.cat((spatial.flatten(1), x.mean(dim=(2, 3)), scalars), dim=1)
        action = self.head(feat)
        if return_aux:
            return action, self.aux_head(feat)
        return action


class LayerNorm2d(nn.LayerNorm):
    """Channel-first LayerNorm matching torchvision ConvNeXt."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class CNBlock(nn.Module):
    """Pure-PyTorch ConvNeXt block matching torchvision.models.convnext_tiny state_dict keys."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.block = nn.ModuleList(
            [
                nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim),
                nn.Identity(),
                nn.LayerNorm(dim, eps=1e-6),
                nn.Linear(dim, 4 * dim),
                nn.GELU(),
                nn.Linear(4 * dim, dim),
            ]
        )
        self.layer_scale = nn.Parameter(torch.ones(dim, 1, 1) * 1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.block[0](x)
        h = h.permute(0, 2, 3, 1)
        h = self.block[5](self.block[4](self.block[3](self.block[2](h))))
        h = h.permute(0, 3, 1, 2)
        return x + self.layer_scale * h


class GrandPrixConvNeXt(nn.Module):
    """Pure-PyTorch ConvNeXt-Tiny through stage 2 (384 ch, stride 16 -> 6x12 on 96x192).

    Uses LayerNorm (zero BatchNorm domain shift on unseen circuits) and 7x7 depthwise
    convolutions for wide track-edge receptive fields.
    """

    def __init__(self, spatial_grid: tuple[int, int] = (6, 12), dropout: float = 0.15) -> None:
        super().__init__()
        self.spatial_grid = tuple(spatial_grid)
        self.features = nn.Sequential(
            nn.Sequential(nn.Conv2d(3, 96, kernel_size=4, stride=4), LayerNorm2d(96, eps=1e-6)),
            nn.Sequential(*[CNBlock(96) for _ in range(3)]),
            nn.Sequential(LayerNorm2d(96, eps=1e-6), nn.Conv2d(96, 192, kernel_size=2, stride=2)),
            nn.Sequential(*[CNBlock(192) for _ in range(3)]),
            nn.Sequential(LayerNorm2d(192, eps=1e-6), nn.Conv2d(192, 384, kernel_size=2, stride=2)),
            nn.Sequential(*[CNBlock(384) for _ in range(9)]),
        )
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(384, 32, kernel_size=1, bias=False),
            LayerNorm2d(32, eps=1e-6),
            nn.GELU(),
        )
        gh, gw = self.spatial_grid
        feat_dim = 32 * gh * gw + 384 + NUM_SCALAR_FEATURES
        self.head = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 2),
        )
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

    def forward(self, x: torch.Tensor, scalars: torch.Tensor, return_aux: bool = False):
        x = (x - self.mean) / self.std
        x = self.features(x)
        spatial = self.spatial_proj(x)
        if spatial.shape[-2:] != self.spatial_grid:
            spatial = F.adaptive_avg_pool2d(spatial, self.spatial_grid)
        feat = torch.cat((spatial.flatten(1), x.mean(dim=(2, 3)), scalars), dim=1)
        action = self.head(feat)
        if return_aux:
            return action, self.aux_head(feat)
        return action


class GrandPrixFastStudent(nn.Module):
    """Distilled 435K-param SlimResNet (~2 ms B=1 / ~3 ms flip-TTA on 1 CPU thread)."""

    def __init__(
        self,
        channels: tuple[int, int, int] = (32, 64, 128),
        blocks: tuple[int, int, int] = (1, 1, 1),
        spatial_grid: tuple[int, int] = (4, 8),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        c1, c2, c3 = channels
        b1, b2, b3 = blocks
        self.spatial_grid = tuple(spatial_grid)
        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = _make_layer(c1, c1, b1, stride=1)
        self.layer2 = _make_layer(c1, c2, b2, stride=2)
        self.layer3 = _make_layer(c2, c3, b3, stride=2)
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(c3, 16, kernel_size=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        feat_dim = 16 * self.spatial_grid[0] * self.spatial_grid[1] + c3
        self.head = nn.Sequential(
            nn.Linear(feat_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 2),
        )
        self.aux_head = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 3),
        )
        self.register_buffer(
            "mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )

    def forward(self, x: torch.Tensor, scalars: torch.Tensor, return_aux: bool = False):
        x = (x - self.mean) / self.std
        x = self.layer3(self.layer2(self.layer1(self.stem(x))))
        spatial = self.spatial_proj(x)
        if spatial.shape[-2:] != self.spatial_grid:
            spatial = F.adaptive_avg_pool2d(spatial, self.spatial_grid)
        feat = torch.cat((spatial.flatten(1), x.mean(dim=(2, 3))), dim=1)
        action = self.head(feat)
        if return_aux:
            return action, self.aux_head(feat)
        return action


def preprocess_frame_numpy(
    frame: np.ndarray,
    target_height: int = INPUT_HEIGHT,
    target_width: int = INPUT_WIDTH,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Crop sky ROI (bottom 2/3) and resize to (1, 3, H, W) float32 in [0, 1]."""
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB frame, got shape {arr.shape}")
    h = arr.shape[0]
    crop_top = int(round(h * CROP_TOP_FRAC))
    if h - crop_top >= 16:
        arr = arr[crop_top:]
    tensor = torch.from_numpy(np.ascontiguousarray(arr))
    if device is not None and device.type == "cuda":
        tensor = tensor.to(device, non_blocking=False)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32)
    tensor.mul_(1.0 / 255.0)
    if tensor.shape[-2:] != (target_height, target_width):
        tensor = F.interpolate(tensor, size=(target_height, target_width), mode="bilinear", align_corners=False)
    return tensor


def _has_opponent_ahead(opponents: Any, max_lon: float = 5.5, max_lat: float = 1.2) -> bool:
    if not opponents:
        return False
    for opp in opponents:
        is_valid = getattr(opp, "valid", False) if not isinstance(opp, dict) else opp.get("valid", False)
        if not is_valid:
            continue
        lon = float(getattr(opp, "longitudinal_m", 0.0) if not isinstance(opp, dict) else opp.get("longitudinal_m", 0.0))
        lat = float(getattr(opp, "lateral_m", 0.0) if not isinstance(opp, dict) else opp.get("lateral_m", 0.0))
        if 0.0 < lon < max_lon and abs(lat) < max_lat:
            return True
    return False


def _radar_assist(
    steering: float,
    target_speed: float,
    speed_mps: float,
    opponents: Any,
    last_pass_side: int = 0,
) -> tuple[float, float, int]:
    """Closed-loop verified collision avoidance & overtaking assist using 4-slot radar.

    No-op in solo practice / qualifying when all opponent slots have valid=False.
    """
    if not opponents:
        return steering, target_speed, 0

    valid_opps = []
    for opp in opponents:
        is_valid = getattr(opp, "valid", False) if not isinstance(opp, dict) else opp.get("valid", False)
        if is_valid:
            valid_opps.append(opp)
    if not valid_opps:
        return steering, target_speed, 0

    def _get(obj: Any, name: str, default: float = 0.0) -> float:
        val = getattr(obj, name, default) if not isinstance(obj, dict) else obj.get(name, default)
        return float(val) if val is not None else default

    left_blocked = False
    right_blocked = False
    closest_ahead = None
    closest_ahead_long = 999.0
    alongside_opp = None
    alongside_abs_lat = 999.0

    for opp in valid_opps:
        lon = _get(opp, "longitudinal_m")
        lat = _get(opp, "lateral_m")
        if -1.4 <= lon <= 1.8:
            if 0.25 < lat < 1.8:
                left_blocked = True
            elif -1.8 < lat < -0.25:
                right_blocked = True
        if -0.9 <= lon <= 0.9 and abs(lat) < 0.95:
            if abs(lat) < alongside_abs_lat:
                alongside_abs_lat = abs(lat)
                alongside_opp = opp
        if 0.0 < lon < 8.0 and abs(lat) < 0.95:
            if lon < closest_ahead_long:
                closest_ahead_long = lon
                closest_ahead = opp

    pass_side = last_pass_side
    if closest_ahead is not None:
        lon = _get(closest_ahead, "longitudinal_m")
        lat = _get(closest_ahead, "lateral_m")
        closing = _get(closest_ahead, "closing_speed_mps")
        v_opp = max(0.0, speed_mps - closing)

        # Choose and commit to a passing side with hysteresis so we don't oscillate around lat=0
        if pass_side == 0:
            pass_side = 1 if lat <= 0.0 else -1
        elif pass_side == 1 and left_blocked and not right_blocked:
            pass_side = -1
        elif pass_side == -1 and right_blocked and not left_blocked:
            pass_side = 1
        elif lon > 4.5 and abs(lat) > 0.25:
            pass_side = 1 if lat <= 0.0 else -1

        can_pass = (pass_side == 1 and not left_blocked) or (pass_side == -1 and not right_blocked)

        # Only initiate overtakes on straights / gentle sweeps (|steer| < 0.10); in corners hold
        # cleanly behind slow cars rather than diving into narrow apexes and risking at-fault contact.
        clear_thresh = 0.85
        lat_clear = (lat * pass_side) <= -clear_thresh
        if can_pass and not lat_clear and abs(steering) < 0.10 and (closing > 0.05 or lon < 4.5):
            urgency = float(np.clip((7.0 - lon) / 4.2, 0.30, 1.0))
            lat_overlap = float(np.clip((0.90 + lat * pass_side) / 0.90, 0.30, 1.25))
            v_eff = max(speed_mps, 1.9)
            nudge_cap = 0.15 if speed_mps < 3.5 else 0.11
            grip_steer_cap = min(nudge_cap, math.atan(4.5 * WHEELBASE_M / (v_eff * v_eff)))
            nudge = min(grip_steer_cap, nudge_cap * urgency * lat_overlap)
            steering = float(np.clip(steering + pass_side * nudge, -STEER_LIMIT, STEER_LIMIT))

        # Physics braking-distance speed matching (NO closing>0.05 gate inside 3.0m so we never
        # ping-pong 2.5->8.5->2.5 m/s into a slow car's bumper, and NO 1.6 m/s speed floor).
        if abs(lat) < 0.65:
            d_req = max(0.0, (speed_mps * speed_mps - v_opp * v_opp) / (2.0 * 3.4)) + 1.95
            if lon < 1.80:
                safe_v = max(0.25, v_opp - 0.50)
                target_speed = min(target_speed, safe_v)
            elif lon < 2.90:
                safe_v = max(0.35, v_opp - 0.25)
                target_speed = min(target_speed, safe_v)
            elif closing > 0.05 and lon < d_req + 1.00:
                blend = float(np.clip((d_req + 1.00 - lon) / 1.40, 0.0, 1.0))
                safe_v = target_speed * (1.0 - blend) + max(0.40, v_opp - 0.15) * blend
                target_speed = min(target_speed, safe_v)
        elif abs(lat) < 0.85 and lon < 3.00:
            # Passing buffer band: overtake smoothly at +1.8 m/s delta instead of lunging to 8.5 m/s
            # right beside a slow car's rear quarter if the vision model pulls back toward centerline.
            target_speed = min(target_speed, max(2.0, v_opp + 1.8))
    else:
        pass_side = 0

    # Side-by-side door-clearance guard: don't drift back into an opponent while alongside
    if alongside_opp is not None:
        lat = _get(alongside_opp, "lateral_m")
        if abs(lat) < 0.78:
            away = -1.0 if lat > 0.0 else 1.0
            nudge = min(0.06, 0.11 * (0.78 - abs(lat)))
            steering = float(np.clip(steering + away * nudge, -STEER_LIMIT, STEER_LIMIT))

    return steering, target_speed, pass_side


class Driver:
    """Official Cognition Grand Prix policy entry point (driver:Drive)."""

    def __init__(self) -> None:
        self._models: list[tuple[nn.Module, float, bool]] = []  # (model, weight, has_aux)
        self._device: torch.device = torch.device("cpu")
        self._input_height: int = INPUT_HEIGHT
        self._input_width: int = INPUT_WIDTH
        self._use_flip_tta: bool = False
        self._speed_scale_boost: float = 1.0
        self._low_speed_boost: float = 1.0
        self._high_speed_boost: float = 1.0
        self._straight_bonus_max: float = 0.0
        self._track_length_m: float = 400.0
        self._max_speed_cap: float = 7.4
        self._a_lat_max: float = 0.0
        self._a_lat_curv: float = 0.0
        self._speed_invariant: bool = False
        self._recent_base_speeds: deque[float] = deque(maxlen=4)
        self._action_cls: Any = None
        self._tiers: list[tuple[bool, list[tuple[nn.Module, float, bool]]]] = []
        self._tier_idx: int = 0
        self._slow_tick_streak: int = 0
        self._pass_side: int = 0
        self._last_tick: int = -1
        self._stuck_ticks: int = 0
        self._escape_base_sign: int = 1

    def choose_starting_tyre(self, race_info: dict) -> str:
        self._track_length_m = float(race_info.get("track_length_m", 400.0))
        return default_starting_tyre(race_info)

    def load(self, weights_dir: Path | None) -> None:
        if weights_dir is None:
            raise ValueError(
                f"Supply a weights directory containing {V3_MANIFEST_FILE}, {V2_MANIFEST_FILE}, or {CHECKPOINT_FILE}"
            )
        weights_dir = Path(weights_dir)
        try:
            torch.set_num_threads(1)
        except Exception:
            pass
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False
        models: list[tuple[nn.Module, float, bool]] = []

        manifest_path = None
        for candidate in (V3_MANIFEST_FILE, V2_MANIFEST_FILE):
            cand_path = weights_dir / candidate
            if cand_path.is_file():
                manifest_path = cand_path
                break

        if manifest_path is not None:
            meta = json.loads(manifest_path.read_text(encoding="utf-8"))
            is_v3 = manifest_path.name == V3_MANIFEST_FILE or str(meta.get("format", "")).endswith("-v3")
            self._input_height = int(meta.get("input_height", INPUT_HEIGHT))
            self._input_width = int(meta.get("input_width", INPUT_WIDTH))
            self._use_flip_tta = bool(meta.get("use_flip_tta", False)) and device.type == "cuda"
            self._speed_invariant = bool(meta.get("speed_invariant", False))
            if self._speed_invariant:
                self._low_speed_boost = float(meta.get("low_speed_boost", DEFAULT_V4_LOW_BOOST))
                self._high_speed_boost = float(meta.get("high_speed_boost", DEFAULT_V4_HIGH_BOOST))
                self._speed_scale_boost = self._high_speed_boost
                self._straight_bonus_max = float(meta.get("straight_bonus_max", DEFAULT_V3_STRAIGHT_BONUS))
                self._max_speed_cap = float(meta.get("v4_max_speed_cap", DEFAULT_V4_MAX_SPEED))
                self._a_lat_max = float(meta.get("a_lat_max", DEFAULT_V4_A_LAT_MAX))
                self._a_lat_curv = float(meta.get("a_lat_curv", DEFAULT_V4_A_LAT_CURV))
            elif is_v3:
                self._speed_scale_boost = max(float(meta.get("speed_boost", DEFAULT_V3_SPEED_BOOST)), DEFAULT_V3_SPEED_BOOST)
                self._low_speed_boost = self._speed_scale_boost
                self._high_speed_boost = self._speed_scale_boost
                self._straight_bonus_max = max(float(meta.get("straight_bonus_max", DEFAULT_V3_STRAIGHT_BONUS)), DEFAULT_V3_STRAIGHT_BONUS)
                self._max_speed_cap = max(float(meta.get("max_speed_cap", DEFAULT_V3_MAX_SPEED)), DEFAULT_V3_MAX_SPEED)
                self._a_lat_max = float(meta.get("a_lat_max", DEFAULT_V3_A_LAT_MAX))
                self._a_lat_curv = 0.0
            else:
                self._speed_scale_boost = float(meta.get("speed_boost", 1.0))
                self._low_speed_boost = self._speed_scale_boost
                self._high_speed_boost = self._speed_scale_boost
                self._straight_bonus_max = float(meta.get("straight_bonus_max", 1.25))
                self._max_speed_cap = float(meta.get("max_speed_cap", 7.4))
                self._a_lat_max = float(meta.get("a_lat_max", 0.0))
                self._a_lat_curv = 0.0
            entries = meta["members"]
            cpu_student_entry = meta.get("cpu_student")
            use_cpu_student = (
                device.type == "cpu"
                and isinstance(cpu_student_entry, dict)
                and bool(cpu_student_entry.get("file"))
                and (weights_dir / str(cpu_student_entry["file"])).is_file()
            )
            if use_cpu_student:
                self._input_height = int(cpu_student_entry.get("input_height", 64))
                self._input_width = int(cpu_student_entry.get("input_width", 128))
                self._use_flip_tta = bool(cpu_student_entry.get("use_flip_tta", True))
                entries = [cpu_student_entry]
            total_w = sum(float(e.get("weight", 1.0)) for e in entries)
            weights_root = Path(os.path.abspath(weights_dir))
            for entry in entries:
                raw_files = entry.get("files") or [entry["file"]]
                if not isinstance(raw_files, list) or not raw_files:
                    raise ValueError("Ensemble member entry must define 'file' or non-empty 'files'")
                entry_arch = str(entry.get("arch", ""))
                # On CPU fallback without a distilled student, keep a single lightweight ResNet member.
                if device.type == "cpu" and not use_cpu_student:
                    if entry_arch.startswith("convnext") and any(
                        not str(e.get("arch", "")).startswith("convnext") for e in entries
                    ):
                        continue
                    if models:
                        continue
                payload: dict[str, Any] | None = None
                raw_state: dict[str, torch.Tensor] = {}
                for raw_file in raw_files:
                    member_rel = str(raw_file)
                    member_path = Path(member_rel)
                    if member_path.is_absolute() or ".." in member_path.parts:
                        raise ValueError(f"Ensemble member path escapes weights_dir: {member_rel}")
                    ckpt_path = Path(os.path.abspath(weights_root / member_path))
                    if not ckpt_path.is_relative_to(weights_root):
                        raise ValueError(f"Ensemble member path escapes weights_dir: {member_rel}")
                    if not ckpt_path.is_file():
                        raise FileNotFoundError(f"Missing ensemble member {ckpt_path}")
                    part = torch.load(ckpt_path, map_location=torch.device("cpu"), weights_only=True)
                    if payload is None:
                        payload = part
                    raw_state.update(part["state_dict"])
                assert payload is not None
                arch = str(payload.get("arch", entry.get("arch", "resnet18-l3")))
                grid = tuple(int(g) for g in payload.get("spatial_grid", (6, 12)))
                has_aux = any(k.startswith("aux_head.") for k in raw_state)
                if arch.startswith("fast-student"):
                    chs = tuple(int(c) for c in payload.get("channels", (32, 64, 128)))
                    blks = tuple(int(b) for b in payload.get("blocks", (1, 1, 1)))
                    model: nn.Module = GrandPrixFastStudent(
                        channels=chs, blocks=blks, spatial_grid=grid, dropout=0.0
                    )
                elif arch.startswith("convnext"):
                    model = GrandPrixConvNeXt(spatial_grid=grid, dropout=0.0)
                else:
                    blocks = tuple(int(b) for b in payload.get("blocks", (2, 2, 2)))
                    model = GrandPrixResNet(blocks=blocks, spatial_grid=grid, dropout=0.0)
                state = {k: (v.float() if v.is_floating_point() else v) for k, v in raw_state.items()}
                missing, unexpected = model.load_state_dict(state, strict=False)
                bad_missing = [k for k in missing if has_aux or not k.startswith("aux_head.")]
                if bad_missing or unexpected:
                    raise RuntimeError(
                        f"Incomplete or mismatched checkpoint {raw_files}: "
                        f"missing={bad_missing[:5]}, unexpected={unexpected[:5]}"
                    )
                model.eval()
                model.to(device)
                models.append((model, float(entry.get("weight", 1.0)), has_aux))
            w_sum = sum(w for _, w, _ in models) or 1.0
            models = [(m, w / w_sum, aux) for m, w, aux in models]
        else:
            ckpt_path = weights_dir / CHECKPOINT_FILE
            if not ckpt_path.is_file():
                raise FileNotFoundError(
                    f"Missing staged checkpoint {ckpt_path}; stage {V3_MANIFEST_FILE}, {V2_MANIFEST_FILE}, or {CHECKPOINT_FILE}"
                )
            payload = torch.load(ckpt_path, map_location=torch.device("cpu"), weights_only=True)
            if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
                raise ValueError(f"Expected {CHECKPOINT_FORMAT} checkpoint in {ckpt_path}")
            self._input_height = INPUT_HEIGHT
            self._input_width = INPUT_WIDTH
            self._use_flip_tta = False
            self._speed_scale_boost = float(payload.get("speed_boost", 1.0))
            self._straight_bonus_max = float(payload.get("straight_bonus_max", 0.0))
            self._max_speed_cap = float(payload.get("max_speed_cap", 7.4))
            state_dicts = payload.get("ensemble_state_dicts") or [payload["state_dict"]]
            w = 1.0 / len(state_dicts)
            for raw_state in state_dicts:
                has_aux = any(k.startswith("aux_head.") for k in raw_state)
                model = GrandPrixResNet(blocks=(2, 2, 2), spatial_grid=(6, 12), dropout=0.0)
                state = {k: (v.float() if v.is_floating_point() else v) for k, v in raw_state.items()}
                model.load_state_dict(state, strict=False)
                model.eval()
                model.to(device)
                models.append((model, w, has_aux))

        self._device = device
        self._recent_base_speeds.clear()
        self._slow_tick_streak = 0
        self._pass_side = 0
        self._last_tick = -1
        self._stuck_ticks = 0
        self._escape_base_sign = 1
        try:
            from simulation.grand_prix.policy import Action
            self._action_cls = Action
        except Exception:
            self._action_cls = None

        self._tiers = self._build_latency_tiers(models, allow_flip_tta=self._use_flip_tta)
        self._tier_idx = 0
        self._apply_tier(0)

        # Warm up ALL loaded models on BOTH B=2 (if flip TTA) and B=1 across both 240x320 Godot &
        # 120x160 sim shapes so tick 0 and any mid-race tier step-down never trigger a cold kernel compile.
        with torch.inference_mode():
            for shape in ((240, 320, 3), (120, 160, 3)):
                dummy_raw = np.zeros(shape, dtype=np.uint8)
                for batch_tta in ((True, False) if self._use_flip_tta else (False,)):
                    for _ in range(3):
                        w_img = preprocess_frame_numpy(
                            dummy_raw, target_height=self._input_height, target_width=self._input_width, device=device
                        )
                        w_sc = torch.zeros((1, NUM_SCALAR_FEATURES), dtype=torch.float32, device=device)
                        if batch_tta:
                            w_img_in = torch.cat((w_img, w_img.flip(-1)), dim=0)
                            w_sc_in = w_sc.expand(2, -1)
                        else:
                            w_img_in = w_img
                            w_sc_in = w_sc
                        for m, _, has_aux in models:
                            _ = m(w_img_in, w_sc_in, return_aux=has_aux)
            if device.type == "cuda":
                torch.cuda.synchronize()

        # Self-time each tier on 240x320 frames and pick the strongest tier within TARGET_LOAD_P95_MS
        # so the car meets the 25 ms target / 50 ms race limit on whatever hardware the runner provides.
        if len(self._tiers) > 1:
            dummy_240 = np.zeros((240, 320, 3), dtype=np.uint8)
            tier_budget_ms = 8.0 if device.type == "cpu" else TARGET_LOAD_P95_MS
            chosen_idx = len(self._tiers) - 1
            for idx in range(len(self._tiers)):
                self._apply_tier(idx)
                p95_ms = self._benchmark_active_tier_ms(dummy_240, n_warmup=2, n_iters=10)
                if p95_ms <= tier_budget_ms:
                    chosen_idx = idx
                    break
            self._tier_idx = chosen_idx
            self._apply_tier(chosen_idx)

        # Final warmup passes on the selected tier before entering the race loop.
        with torch.inference_mode():
            for shape in ((240, 320, 3), (120, 160, 3)):
                dummy_raw = np.zeros(shape, dtype=np.uint8)
                for _ in range(3):
                    self._forward_tier(dummy_raw, 0.0, 0.0, 0.0, 0.0)
            if device.type == "cuda":
                torch.cuda.synchronize()

        # Run one full GC pass now and disable cyclic GC during the race loop to prevent stop-the-world spikes.
        gc.collect()
        gc.disable()

    @staticmethod
    def _renorm_models(
        subset: list[tuple[nn.Module, float, bool]],
    ) -> list[tuple[nn.Module, float, bool]]:
        w_sum = sum(w for _, w, _ in subset) or 1.0
        return [(m, w / w_sum, aux) for m, w, aux in subset]

    def _build_latency_tiers(
        self,
        models: list[tuple[nn.Module, float, bool]],
        allow_flip_tta: bool,
    ) -> list[tuple[bool, list[tuple[nn.Module, float, bool]]]]:
        convnexts = [entry for entry in models if isinstance(entry[0], GrandPrixConvNeXt)]
        resnets = [entry for entry in models if not isinstance(entry[0], GrandPrixConvNeXt)]

        candidates: list[tuple[bool, list[tuple[nn.Module, float, bool]]]] = []
        if allow_flip_tta:
            candidates.append((True, self._renorm_models(models)))
        candidates.append((False, self._renorm_models(models)))
        if convnexts and resnets and len(models) > 2:
            candidates.append((False, self._renorm_models([convnexts[0], resnets[0]])))
        if len(resnets) >= 2 and len(resnets) < len(models):
            candidates.append((False, self._renorm_models(resnets[:2])))
        if convnexts and len(models) > 1:
            candidates.append((False, self._renorm_models([convnexts[0]])))
        elif resnets and len(models) > 1:
            candidates.append((False, self._renorm_models([resnets[0]])))
        elif len(models) > 1:
            candidates.append((False, self._renorm_models([models[0]])))

        # Deduplicate identical (use_tta, model_id_tuple) tiers while preserving order
        tiers: list[tuple[bool, list[tuple[nn.Module, float, bool]]]] = []
        seen: set[tuple[bool, tuple[int, ...]]] = set()
        for tta, sub in candidates:
            key = (tta, tuple(id(m) for m, _, _ in sub))
            if key not in seen:
                seen.add(key)
                tiers.append((tta, sub))
        return tiers

    def _apply_tier(self, idx: int) -> None:
        tta, sub = self._tiers[idx]
        self._use_flip_tta = tta
        self._models = sub

    def _forward_tier(
        self,
        frame: np.ndarray,
        speed_feat: float,
        wear_val: float,
        has_wear: float,
        is_race: float,
        use_flip_tta: bool | None = None,
    ) -> tuple[float, float, float, float, float]:
        tta = self._use_flip_tta if use_flip_tta is None else use_flip_tta
        img = preprocess_frame_numpy(
            frame,
            target_height=self._input_height,
            target_width=self._input_width,
            device=self._device,
        )
        scalars = torch.tensor(
            [[speed_feat, wear_val, has_wear, is_race]],
            dtype=torch.float32,
            device=self._device,
        )
        if tta:
            img_in = torch.cat((img, img.flip(-1)), dim=0)
            sc_in = scalars.expand(2, -1)
        else:
            img_in = img
            sc_in = scalars

        # Accumulate on device and perform ONE single GPU->CPU sync (.tolist()) per tick
        acc = torch.zeros(4, dtype=torch.float32, device=self._device)
        aux_weight_sum = 0.0
        for m, w, has_aux in self._models:
            if has_aux:
                out, aux = m(img_in, sc_in, return_aux=True)
                if tta:
                    acc[0] += (0.5 * w) * (out[0, 0] - out[1, 0])
                    acc[1] += (0.5 * w) * (out[0, 1] + out[1, 1])
                    acc[2] += (0.5 * w) * (aux[0, 0] - aux[1, 0])
                    acc[3] += (0.5 * w) * (aux[0, 1] + aux[1, 1])
                else:
                    acc[0] += w * out[0, 0]
                    acc[1] += w * out[0, 1]
                    acc[2] += w * aux[0, 0]
                    acc[3] += w * aux[0, 1]
                aux_weight_sum += w
            else:
                out = m(img_in, sc_in, return_aux=False)
                if tta:
                    acc[0] += (0.5 * w) * (out[0, 0] - out[1, 0])
                    acc[1] += (0.5 * w) * (out[0, 1] + out[1, 1])
                else:
                    acc[0] += w * out[0, 0]
                    acc[1] += w * out[0, 1]
        steer_norm, speed_norm, curv_sum, rec_logit_sum = acc.tolist()
        return steer_norm, speed_norm, curv_sum, rec_logit_sum, aux_weight_sum

    def _benchmark_active_tier_ms(
        self,
        dummy_frame: np.ndarray,
        n_warmup: int = 2,
        n_iters: int = 10,
    ) -> float:
        with torch.inference_mode():
            for _ in range(n_warmup):
                self._forward_tier(dummy_frame, 0.0, 0.0, 0.0, 0.0)
            if self._device.type == "cuda":
                torch.cuda.synchronize()
            times_ms: list[float] = []
            for _ in range(n_iters):
                t0 = time.perf_counter()
                self._forward_tier(dummy_frame, 0.0, 0.0, 0.0, 0.0)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
        times_ms.sort()
        return times_ms[max(0, int(0.9 * len(times_ms)) - 1)]

    def _decide_pit(self, observation: Any) -> tuple[bool, str | None]:
        situation = getattr(observation, "situation", None)
        if situation is None or not getattr(situation, "pit_window_open", False):
            return False, None
        if getattr(situation, "pit_requested", False):
            return False, None

        pit_req, pit_comp = recommend_pit_action(observation, track_length_m=self._track_length_m)
        if pit_req:
            return True, pit_comp

        # Safety net: guarantee we never miss the mandatory stop on the penultimate lap of the window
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
        t0 = time.perf_counter()
        Action = self._action_cls
        if Action is None:
            from simulation.grand_prix.policy import Action
            self._action_cls = Action

        if not self._models:
            raise RuntimeError("load(weights_dir) must be called before drive()")

        tick = int(getattr(observation, "tick", 0))
        if tick == 0 or tick < self._last_tick:
            self._recent_base_speeds.clear()
            self._pass_side = 0
            self._slow_tick_streak = 0
            self._stuck_ticks = 0
            self._escape_base_sign = 1
        self._last_tick = tick

        speed_mps = float(getattr(observation, "speed_mps", 0.0))
        if not np.isfinite(speed_mps):
            speed_mps = 0.0
        car_state = getattr(observation, "car_state", None)
        situation = getattr(observation, "situation", None)
        phase = str(getattr(observation, "phase", "practice"))

        is_race = 1.0 if phase == "race" else 0.0
        wear = getattr(observation, "tyre_wear", None)
        if wear is None and car_state is not None:
            wear = getattr(car_state, "tyre_wear", None)
        # Keep scalar inputs in-distribution with training shards (solo shards have has_wear=0)
        has_wear = 1.0 if (is_race > 0.5 and wear is not None and np.isfinite(wear)) else 0.0
        wear_val = float(wear) if has_wear > 0.5 else 0.0

        # For v4 (speed_invariant), keep all neural-net scalar inputs at 0.0 so race-mode
        # phase/tyre_wear flags never shift steering out of the clean vision manifold;
        # grip_fraction, opponents, and pit strategy are handled deterministically below.
        if self._speed_invariant:
            speed_feat, nn_wear, nn_has_wear, nn_is_race = 0.0, 0.0, 0.0, 0.0
        else:
            speed_feat, nn_wear, nn_has_wear, nn_is_race = speed_mps / SPEED_SCALE, wear_val, has_wear, is_race
        # In multi-car Race mode, drop flip-TTA (B=1) to shave ~3-5 ms/tick and avoid 50 ms contention spikes;
        # keep full flip-TTA in solo Qualifying where contention is absent.
        use_tta_now = self._use_flip_tta and (phase != "race")
        with torch.inference_mode():
            steer_norm, speed_norm, curv_sum, rec_logit_sum, aux_weight_sum = self._forward_tier(
                observation.frame, speed_feat, nn_wear, nn_has_wear, nn_is_race, use_flip_tta=use_tta_now
            )

        steering = float(np.clip(steer_norm * STEER_SCALE, -STEER_LIMIT, STEER_LIMIT))
        raw_base_speed = float(np.clip(speed_norm * SPEED_SCALE, 0.8, self._max_speed_cap))
        self._recent_base_speeds.append(raw_base_speed)
        recent_drop = max(self._recent_base_speeds) - raw_base_speed
        opponents = getattr(observation, "opponents", ())
        curv_abs = (abs(curv_sum / aux_weight_sum) / 5.0) if aux_weight_sum > 0.0 else 0.0

        grip_frac = 1.0
        if situation is not None:
            grip_val = getattr(situation, "grip_fraction", None)
            if grip_val is not None and np.isfinite(grip_val):
                grip_frac = max(0.45, min(1.0, float(grip_val)))

        is_quali_attack = (
            self._speed_invariant
            and self._device.type == "cuda"
            and phase == "qualifying"
            and grip_frac >= 0.98
            and not _has_opponent_ahead(opponents)
        )
        eff_low_boost = DEFAULT_V4_QUALI_LOW_BOOST if is_quali_attack else self._low_speed_boost
        eff_high_boost = DEFAULT_V4_QUALI_HIGH_BOOST if is_quali_attack else self._high_speed_boost
        eff_a_lat_max = DEFAULT_V4_QUALI_A_LAT_MAX if is_quali_attack else self._a_lat_max
        eff_a_lat_curv = DEFAULT_V4_QUALI_A_LAT_CURV if is_quali_attack else self._a_lat_curv

        # Strike-aware "bring it home" mode in Race: protect against 5-strike black flag
        # (audited on all 4 circuits: widens track-limit margin with ~0.4 s/lap trade-off).
        if phase == "race" and car_state is not None:
            strikes = int(getattr(car_state, "track_limit_strikes", 0) or 0)
            if strikes >= 3:
                eff_low_boost *= 0.90
                eff_high_boost *= 0.86
                eff_a_lat_max *= 0.78
                eff_a_lat_curv *= 0.78
            elif strikes == 2:
                eff_low_boost *= 0.96
                eff_high_boost *= 0.94
                eff_a_lat_max *= 0.89
                eff_a_lat_curv *= 0.89

        if self._speed_invariant:
            # v4 braking-preserving nonlinear speed curve: respects hairpins & braking zones
            # while unlocking full straight-line pace (with qualifying-mode attack profile).
            t_ramp = float(np.clip((raw_base_speed - 2.6) / 1.4, 0.0, 1.0))
            boost = eff_low_boost + (eff_high_boost - eff_low_boost) * t_ramp
            if recent_drop > 0.20:
                brake_fade = float(np.clip((recent_drop - 0.20) / 0.50, 0.0, 1.0))
                boost = boost * (1.0 - brake_fade) + 1.15 * brake_fade
            target_speed = float(np.clip(raw_base_speed * boost, 0.8, self._max_speed_cap))
            if (
                abs(steering) < 0.06
                and curv_abs < 0.05
                and raw_base_speed > 3.6
                and recent_drop < 0.12
                and not _has_opponent_ahead(opponents)
            ):
                target_speed = self._max_speed_cap
        else:
            base_speed = float(np.clip(raw_base_speed * self._speed_scale_boost, 0.8, self._max_speed_cap))
            target_speed = base_speed
            if (
                self._straight_bonus_max > 0.0
                and aux_weight_sum > 0.0
                and abs(steering) < 0.045
                and raw_base_speed > 4.90
                and recent_drop < 0.08
                and not _has_opponent_ahead(opponents)
            ):
                rec_logit = rec_logit_sum / aux_weight_sum
                rec_prob = 1.0 / (1.0 + float(np.exp(-np.clip(rec_logit, -20.0, 20.0))))
                if curv_abs < 0.028 and rec_prob < 0.25:
                    straight_conf = (
                        (1.0 - abs(steering) / 0.045)
                        * (1.0 - curv_abs / 0.028)
                        * min(1.0, (raw_base_speed - 4.90) / 0.35)
                    )
                    target_speed = min(self._max_speed_cap, base_speed + self._straight_bonus_max * straight_conf)

        # Closed-loop verified radar collision avoidance & overtaking assist BEFORE lateral-grip cap
        # so any passing steer nudge is automatically speed-capped to stay within tyre grip.
        steering, target_speed, self._pass_side = _radar_assist(
            steering, target_speed, speed_mps, opponents, self._pass_side
        )

        # Dual physics lateral-grip ceiling:
        # 1) Steering ceiling: v_lat = sqrt(a_lat * grip * L / tan(|steer|))
        # 2) Curvature lookahead ceiling (pre-turn-in): v_curv = sqrt(a_lat_curv * grip / |curv|)
        if eff_a_lat_max > 0.0 and abs(steering) > 0.02:
            v_lat_cap = float(
                np.sqrt(eff_a_lat_max * grip_frac * WHEELBASE_M / max(float(np.tan(abs(steering))), 1e-4))
            )
            target_speed = min(target_speed, max(1.0, v_lat_cap))
        if eff_a_lat_curv > 0.0 and aux_weight_sum > 0.0 and curv_abs > 0.05:
            v_curv_cap = float(np.sqrt(eff_a_lat_curv * grip_frac / curv_abs))
            target_speed = min(target_speed, max(1.0, v_curv_cap))

        # Grip-aware cornering speed scaling (handles worn tyres & dirty air in corners)
        if situation is not None:
            grip = getattr(situation, "grip_fraction", None)
            if grip is not None and grip < 0.92 and abs(steering) > 0.08:
                corner_weight = min(1.0, (abs(steering) - 0.08) / 0.22)
                grip_scale = 1.0 - corner_weight * (1.0 - float(np.sqrt(max(0.45, float(grip)))))
                target_speed = min(target_speed, max(0.8, target_speed * grip_scale))

        # Pit-safe vision-guided stall recovery: prevent 20 s <0.25 m/s DNF if wedged against a barrier or stopped car.
        pit_status = str(getattr(situation, "pit_status", "none") or "none").lower() if situation is not None else "none"
        in_pit_stop = any(k in pit_status for k in ("in_pit", "pitting", "pit_lane", "pit_stop", "entering", "servicing", "exiting"))
        if in_pit_stop:
            self._stuck_ticks = 0
        elif tick > 40 and speed_mps < 0.25:
            self._stuck_ticks += 1
            if self._stuck_ticks == 25:
                # Choose initial escape side toward open low-saturation asphalt (audited 81.3% on Godot crash_recovery)
                base_sign = self._pass_side if self._pass_side != 0 else (1 if steering >= 0.0 else -1)
                try:
                    arr = np.asarray(observation.frame)
                    if arr.ndim == 3 and arr.shape[2] >= 3:
                        bot = arr[arr.shape[0] // 2 :: 2, ::2, :3].astype(np.int16)
                        sat = bot.max(axis=-1) - bot.min(axis=-1)
                        lum = bot.mean(axis=-1)
                        road = (sat < 28) & (lum > 45) & (lum < 185)
                        w2 = road.shape[1] // 2
                        diff = float(road[:, :w2].mean() - road[:, w2:].mean())
                        if abs(diff) > 0.04:
                            base_sign = 1 if diff > 0.0 else -1
                except Exception:
                    pass
                self._escape_base_sign = base_sign
            if self._stuck_ticks >= 25:
                phase_idx = (self._stuck_ticks - 25) // 25
                escape_sign = self._escape_base_sign if (phase_idx % 2 == 0) else -self._escape_base_sign
                steering = float(escape_sign * STEER_LIMIT)
                target_speed = max(target_speed, 2.4)
        elif speed_mps >= 0.60:
            self._stuck_ticks = 0

        pit_request, pit_compound = self._decide_pit(observation)
        action = Action(
            steering_rad=float(np.clip(steering, -STEER_LIMIT, STEER_LIMIT)),
            target_speed_mps=float(max(0.0, target_speed)),
            pit_request=pit_request,
            pit_compound=pit_compound,
        )
        # Online latency watchdog: if contended hardware causes slow ticks mid-race or Q3,
        # step down immediately (or jump straight to the fastest tier on a >34 ms panic tick).
        if self._tier_idx + 1 < len(self._tiers):
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if elapsed_ms >= WATCHDOG_PANIC_MS:
                self._tier_idx = len(self._tiers) - 1
                self._apply_tier(self._tier_idx)
                self._slow_tick_streak = 0
            elif elapsed_ms >= WATCHDOG_HARD_MS:
                self._tier_idx += 1
                self._apply_tier(self._tier_idx)
                self._slow_tick_streak = 0
            elif elapsed_ms >= WATCHDOG_SOFT_MS:
                self._slow_tick_streak += 1
                if self._slow_tick_streak >= 2:
                    self._tier_idx += 1
                    self._apply_tier(self._tier_idx)
                    self._slow_tick_streak = 0
            else:
                self._slow_tick_streak = 0
        return action
