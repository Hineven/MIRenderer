#!/usr/bin/env python3
"""Long-range motion stress test for macromc.

Drives one instance over ZMQ through a seeded sequence of teleports and
navigations (default 60 s), records frame times and streaming statistics, and
probes for flickering or missing pixels along the way.

A probe suspends the instance, exports consecutive TAA jitter phases of the
color buffer (and depth / normal), and reports pixels that flip while their
neighbours stay put, plus empty and over-bright pixels inside surfaces.
`--audit-fill` additionally A/B tests r.gigavoxel.fix_visibility_holes on one
still frame.

The run prints one JSON summary line on stdout; diagnostics go to stderr.

usage: macromc_motion_stress.py --out-dir DIR [--profile underground]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

try:
    import numpy as np
except ImportError:  # plans and --dry-run work without it
    np = None

try:
    from PIL import Image
except ImportError:
    Image = None


DEFAULT_ENDPOINT = (
    os.environ.get("MACROMC_ZMQ_ENDPOINT")
    or os.environ.get("PYMI_ENDPOINT")
    or "tcp://127.0.0.1:25958"
)
UINT64_MAX = 0xFFFFFFFFFFFFFFFF
DOMAIN_HALF_M = 240_000.0
START_HEIGHT_M = 40.0
FILL_CVAR = "r.gigavoxel.fix_visibility_holes"

# metres; a teleport category picks a distance log-uniformly in its range
TELEPORT_RANGES = {
    "tp_near": (32.0, 256.0),
    "tp_mid": (1024.0, 8192.0),
    "tp_far": (16_384.0, 65_536.0),
    "tp_extreme": (131_072.0, 400_000.0),
}

# speed in m/s, height above the terrain in m
TRAVEL_SPEEDS = {
    "nav_walk": {"speed": (3.0, 6.0), "height": (1.8, 4.0)},
    "nav_sprint": {"speed": (8.0, 12.0), "height": (1.8, 6.0)},
    "nav_fly": {"speed": (30.0, 60.0), "height": (10.0, 80.0)},
    "nav_cruise": {"speed": (150.0, 400.0), "height": (30.0, 200.0)},
    "nav_aerial": {"speed": (150.0, 400.0), "height": (300.0, 800.0)},
}

PROFILE_ACTIONS = {
    "mixed": {"teleport": 3, "travel": 5, "look": 2, "underground": 1},
    "teleport": {"teleport": 8, "travel": 1, "look": 1, "underground": 0},
    "navigation": {"teleport": 1, "travel": 8, "look": 1, "underground": 0},
    "underground": {"teleport": 1, "travel": 2, "look": 0, "underground": 7},
    "aerial": {"teleport": 2, "travel": 3, "look": 1, "underground": 0},
}

PROFILE_TRAVELS = {
    "mixed": ["nav_walk", "nav_sprint", "nav_fly", "nav_cruise", "nav_aerial"],
    "teleport": ["nav_fly", "nav_cruise"],
    "navigation": ["nav_walk", "nav_sprint", "nav_fly", "nav_cruise"],
    "underground": ["nav_walk", "nav_sprint"],
    "aerial": ["nav_aerial", "nav_cruise", "nav_fly"],
}

ERROR_LOG_PATTERN = re.compile(
    r"validation error|\[error\]|\[fatal\]|device\s*lost|assert|"
    r"unhandled exception|corrupt|out of memory|gpu hang|vk::",
    re.IGNORECASE,
)
WARNING_LOG_PATTERN = re.compile(r"\[warning\]|validation warning", re.IGNORECASE)
VUID_PATTERN = re.compile(r"VUID-[A-Za-z0-9_-]+")

FRAME_FIELDS = [
    "frame_ms", "work_ms", "rhi_wait_ms", "gpu_wait_ms", "gpu_ms",
    "command_drain_ms", "render_callback_ms",
]
RENDERER_FIELDS = [
    "renderer_total_ms", "renderable_update_ms", "giga_voxel_chunk_streaming_ms",
    "giga_voxel_lfc_streaming_ms", "giga_voxel_blas_build_ms", "ptlas_write_ms",
    "draw_registry_sync_ms",
]


# --------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------

@dataclass
class Tick:
    t: float            # seconds from the start of the run
    x: float
    z: float
    height: str         # "surface" | "ground" | "absolute"
    offset: float       # metres above the sampled height, or Y when absolute
    yaw: float          # degrees, 0 looks towards -Z
    pitch: float        # degrees, positive looks up


@dataclass
class Segment:
    kind: str           # "tp" | "travel" | "look"
    category: str
    t0: float
    duration: float
    ticks: list = field(default_factory=list)
    probe_at: list = field(default_factory=list)   # local seconds
    below_ground: bool = False
    distance_m: float = 0.0


def fold(value, half=DOMAIN_HALF_M):
    period = 2.0 * half
    v = (value + half) % (2.0 * period)
    if v > period:
        v = 2.0 * period - v
    return v - half


def weighted_choice(rng, weights):
    names = [name for name, weight in weights.items() if weight > 0]
    if not names:
        return None
    return rng.choices(names, weights=[weights[name] for name in names], k=1)[0]


def angles_of_travel(yaw_deg):
    yaw = math.radians(yaw_deg)
    return math.sin(yaw), -math.cos(yaw)


def make_tp(rng, t, x, z, category, duration):
    lo, hi = TELEPORT_RANGES[category]
    distance = math.exp(rng.uniform(math.log(lo), math.log(hi)))
    heading = rng.uniform(0.0, 2.0 * math.pi)
    nx = fold(x + distance * math.cos(heading))
    nz = fold(z + distance * math.sin(heading))
    yaw = rng.uniform(-180.0, 180.0)
    tick = Tick(t, nx, nz, "surface", rng.uniform(2.0, 48.0),
                yaw, rng.uniform(-20.0, 5.0))
    segment = Segment("tp", category, t, duration, ticks=[tick],
                      probe_at=[duration], distance_m=distance)
    return segment, nx, nz, yaw, tick.pitch


def make_travel(rng, t, x, z, yaw, name, duration, control_hz, probe_every):
    spec = TRAVEL_SPEEDS[name]
    speed = rng.uniform(*spec["speed"])
    height = rng.uniform(*spec["height"])
    turn = rng.uniform(-35.0, 35.0)
    pitch_base = rng.uniform(-12.0, 6.0)
    pitch_amp = rng.uniform(0.0, 8.0)
    cycles = rng.uniform(0.5, 2.0)
    bob_amp = rng.uniform(0.0, 3.0)
    count = max(2, int(round(duration * control_hz)) + 1)
    path_len = speed * duration

    ticks = []
    for i in range(count):
        u = i / (count - 1)
        local_yaw = yaw + turn * u
        fx, fz = angles_of_travel(local_yaw)
        ticks.append(Tick(
            t + duration * u,
            fold(x + fx * path_len * u), fold(z + fz * path_len * u),
            "surface",
            height + bob_amp * math.sin(2.0 * math.pi * cycles * u),
            local_yaw,
            pitch_base + pitch_amp * math.sin(2.0 * math.pi * cycles * u),
        ))

    probe_at = []
    if probe_every > 0.0:
        local = probe_every * 0.5
        while local < duration - 0.5:
            probe_at.append(local)
            local += probe_every
    if not probe_at or duration - probe_at[-1] > probe_every * 0.5:
        probe_at.append(duration)

    segment = Segment("travel", name, t, duration, ticks=ticks,
                      probe_at=probe_at, distance_m=path_len)
    last = ticks[-1]
    return segment, last.x, last.z, last.yaw, last.pitch


def make_look(rng, t, x, z, yaw, pitch, duration, control_hz, height, offset):
    count = max(2, int(round(duration * control_hz)) + 1)
    sweep = rng.choice([-1.0, 1.0]) * rng.uniform(60.0, 180.0)
    pitch_sweep = rng.uniform(-15.0, 15.0)
    ticks = []
    for i in range(count):
        u = i / (count - 1)
        ticks.append(Tick(t + duration * u, x, z, height, offset,
                          yaw + sweep * (u - 0.5) * 2.0,
                          pitch + pitch_sweep * math.sin(math.pi * u)))
    segment = Segment("look", "look", t, duration, ticks=ticks, probe_at=[duration])
    last = ticks[-1]
    return segment, last.yaw, last.pitch


def make_underground(rng, t, x, z, yaw, duration, control_hz, below, dive_hold, probe_every):
    deep = rng.uniform(-60.0, -20.0)
    out = rng.uniform(8.0, 20.0)
    speed = rng.uniform(3.0, 12.0)
    if below:
        depth_from = deep
        depth_to = rng.choice([deep, deep, out])
    else:
        depth_from, depth_to = rng.choice([(deep, deep), (deep, out), (out, deep)])

    segments = []
    if not below and depth_from < 0.0:
        dive = Tick(t, x, z, "ground", depth_from, yaw, rng.uniform(-15.0, 5.0))
        segments.append(Segment("tp", "tp_dive", t, dive_hold, ticks=[dive],
                                probe_at=[dive_hold], below_ground=True))
        t += dive_hold

    count = max(2, int(round(duration * control_hz)) + 1)
    turn = rng.uniform(-20.0, 20.0)
    amp = rng.uniform(0.0, 6.0)
    period = rng.uniform(1.5, 3.5)
    path_len = speed * duration
    ticks = []
    for i in range(count):
        u = i / (count - 1)
        local_yaw = yaw + turn * u
        fx, fz = angles_of_travel(local_yaw)
        smooth = u * u * (3.0 - 2.0 * u)
        depth = depth_from + (depth_to - depth_from) * smooth
        depth += amp * math.sin(2.0 * math.pi * (duration * u) / period)
        ticks.append(Tick(t + duration * u,
                          fold(x + fx * path_len * u), fold(z + fz * path_len * u),
                          "ground", depth, local_yaw, rng.uniform(-12.0, 4.0)))
    probe_at = []
    if probe_every > 0.0:
        local = probe_every * 0.5
        while local < duration - 0.5:
            probe_at.append(local)
            local += probe_every
    if not probe_at or duration - probe_at[-1] > probe_every * 0.5:
        probe_at.append(duration)
    segments.append(Segment("travel", "nav_underground", t, duration, ticks=ticks,
                            probe_at=probe_at, below_ground=True,
                            distance_m=path_len))
    last = ticks[-1]
    return segments, last.x, last.z, last.yaw, depth_to < 0.0


def generate(args):
    rng = random.Random(args.seed)
    actions = PROFILE_ACTIONS[args.profile]
    segments = []
    t = 0.0
    x, z = 0.0, 0.0
    yaw = rng.uniform(-180.0, 180.0)
    pitch = 0.0
    height, offset = "surface", START_HEIGHT_M
    below = False
    tp_cycle = []

    def next_tp_category():
        if not tp_cycle:
            tp_cycle.extend(["tp_near", "tp_mid", "tp_far", "tp_extreme"])
            rng.shuffle(tp_cycle)
        return tp_cycle.pop()

    while t < args.duration - 1.0:
        remaining = args.duration - t
        action = weighted_choice(rng, actions)
        if action == "teleport":
            duration = min(rng.uniform(2.0, 4.0), remaining)
            category = next_tp_category()
            segment, x, z, yaw, pitch = make_tp(rng, t, x, z, category, duration)
            height, offset, below = "surface", START_HEIGHT_M, False
        elif action == "travel":
            name = rng.choice(PROFILE_TRAVELS[args.profile])
            duration = min(rng.uniform(4.0, 8.0), remaining)
            segment, x, z, yaw, pitch = make_travel(
                rng, t, x, z, yaw, name, duration, args.control_hz, args.probe_every)
            height, offset, below = "surface", START_HEIGHT_M, False
        elif action == "underground":
            duration = min(rng.uniform(4.0, 8.0), remaining)
            new_segments, x, z, yaw, below = make_underground(
                rng, t, x, z, yaw, duration, args.control_hz, below,
                rng.uniform(1.0, 1.6), args.probe_every)
            segments.extend(new_segments)
            t += sum(seg.duration for seg in new_segments)
            height, offset = "ground", -40.0
            pitch = new_segments[-1].ticks[-1].pitch
            continue
        else:
            duration = min(rng.uniform(3.0, 6.0), remaining)
            segment, yaw, pitch = make_look(
                rng, t, x, z, yaw, pitch, duration, args.control_hz, height, offset)
        segments.append(segment)
        t += segment.duration

    return {
        "version": 1,
        "seed": args.seed,
        "profile": args.profile,
        "duration": t,
        "segments": segments,
    }


def plan_to_json(plan):
    return {
        "version": plan["version"],
        "seed": plan["seed"],
        "profile": plan["profile"],
        "duration": plan["duration"],
        "segments": [{
            "kind": seg.kind,
            "category": seg.category,
            "t0": seg.t0,
            "duration": seg.duration,
            "probe_at": seg.probe_at,
            "below_ground": seg.below_ground,
            "distance_m": seg.distance_m,
            "ticks": [[tk.t, tk.x, tk.z, tk.height, tk.offset, tk.yaw, tk.pitch]
                      for tk in seg.ticks],
        } for seg in plan["segments"]],
    }


def plan_from_json(data):
    segments = []
    for raw in data["segments"]:
        segments.append(Segment(
            kind=raw["kind"],
            category=raw["category"],
            t0=raw["t0"],
            duration=raw["duration"],
            ticks=[Tick(*row) for row in raw["ticks"]],
            probe_at=list(raw.get("probe_at", [])),
            below_ground=bool(raw.get("below_ground", False)),
            distance_m=float(raw.get("distance_m", 0.0)),
        ))
    return {
        "version": data.get("version", 1),
        "seed": data.get("seed", 0),
        "profile": data.get("profile", "custom"),
        "duration": data["duration"],
        "segments": segments,
    }


def plan_summary(plan):
    by_kind, by_category = {}, {}
    probes = 0
    distance = 0.0
    for seg in plan["segments"]:
        by_kind[seg.kind] = by_kind.get(seg.kind, 0) + 1
        by_category[seg.category] = by_category.get(seg.category, 0) + 1
        probes += len(seg.probe_at)
        distance += seg.distance_m
    return {
        "seed": plan["seed"],
        "profile": plan["profile"],
        "duration_s": round(plan["duration"], 2),
        "segments": len(plan["segments"]),
        "by_kind": by_kind,
        "by_category": by_category,
        "probes": probes,
        "distance_km": round(distance / 1000.0, 1),
    }


# --------------------------------------------------------------------------
# measurement helpers
# --------------------------------------------------------------------------

def distribution(values):
    if not values:
        return {"count": 0}
    ordered = sorted(values)

    def pct(p):
        index = int(round(p / 100.0 * (len(ordered) - 1)))
        return ordered[min(max(index, 0), len(ordered) - 1)]

    worst = ordered[max(0, len(ordered) - max(1, len(ordered) // 100)):]
    return {
        "count": len(ordered),
        "mean": round(sum(ordered) / len(ordered), 3),
        "p50": round(pct(50), 3),
        "p95": round(pct(95), 3),
        "p99": round(pct(99), 3),
        "p999": round(pct(99.9), 3),
        "max": round(ordered[-1], 3),
        "low1": round(sum(worst) / len(worst), 3),
        "over_33_4": sum(1 for v in ordered if v > 33.4),
        "over_100": sum(1 for v in ordered if v > 100.0),
    }


def luma_of(color):
    rgb = color[..., [2, 1, 0]].astype(np.float32) / 255.0
    return rgb @ np.asarray([0.2126, 0.7152, 0.0722], dtype=np.float32)


def erode(mask):
    out = mask.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out &= np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
    return out


def depth_differs(a, b, rel=1e-3):
    a_empty = a == 0.0
    b_empty = b == 0.0
    scale = np.maximum(np.abs(a), np.abs(b))
    return (a_empty != b_empty) | (np.abs(a - b) > rel * np.maximum(scale, 1e-6))


def neighbor_count(mask):
    total = np.zeros(mask.shape, dtype=np.int32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            total += np.roll(np.roll(mask, dy, axis=0), dx, axis=1).astype(np.int32)
    return total


def nan_neighbor_median(values, valid):
    import warnings
    stack = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            shifted = np.roll(np.roll(values, dy, axis=0), dx, axis=1)
            shifted_valid = np.roll(np.roll(valid, dy, axis=0), dx, axis=1)
            stack.append(np.where(shifted_valid, shifted, np.nan))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(np.stack(stack), axis=0)


def probe_metrics(frames, delta, depth_enabled, depth_delta=0.05):
    lumas = [luma_of(f["color"]) for f in frames]
    count = len(lumas)
    changed, isolated, isolated_raw = [], [], []
    depth_iso, depth_iso_raw = [], []
    holes, bright, valid_frac = [], [], []

    for index in range(1, count - 1):
        prev, cur, nxt = lumas[index - 1], lumas[index], lumas[index + 1]
        changed.append(float(np.mean(np.abs(cur - prev) > delta)))
        raw = (np.abs(cur - prev) > delta) & (np.abs(cur - nxt) > delta) \
            & (np.abs(prev - nxt) <= delta * 0.5)
        isolated_raw.append(int(np.count_nonzero(raw)))
        isolated.append(int(np.count_nonzero(erode(raw))))

        if depth_enabled:
            d0 = frames[index - 1]["depth"][..., 0]
            d1 = frames[index]["depth"][..., 0]
            d2 = frames[index + 1]["depth"][..., 0]
            raw_d = (depth_differs(d1, d0, depth_delta)
                     | depth_differs(d1, d2, depth_delta)) \
                & ~depth_differs(d0, d2, depth_delta * 0.5)
            depth_iso_raw.append(int(np.count_nonzero(raw_d)))
            depth_iso.append(int(np.count_nonzero(erode(raw_d))))

    for frame in frames:
        if depth_enabled:
            depth = frame["depth"][..., 0]
            valid = depth > 0.0
            valid_frac.append(float(np.mean(valid)))
            holes.append(int(np.count_nonzero((~valid) & (neighbor_count(valid) >= 8))))

            # over-bright pixels on a surface, at half resolution
            small_luma = luma_of(frame["color"][::2, ::2])
            small_depth = depth[::2, ::2]
            small_valid = small_depth > 0.0
            med_luma = nan_neighbor_median(small_luma, small_valid)
            med_depth = nan_neighbor_median(small_depth, small_valid)
            with np.errstate(invalid="ignore"):
                surface = small_valid & np.isfinite(med_luma) & np.isfinite(med_depth) \
                    & (np.abs(small_depth - med_depth) <= 0.02 * np.maximum(med_depth, 1e-6))
                mask = surface & (small_luma > med_luma * 1.5 + 0.05)
            bright.append(int(np.count_nonzero(erode(mask))) * 4)
        else:
            bright.append(0)

    pixels = int(lumas[0].size)
    return {
        "frames": count,
        "changed_frac": round(float(np.mean(changed)) if changed else 0.0, 6),
        "isolated_px": max(isolated) if isolated else 0,
        "isolated_raw_px": max(isolated_raw) if isolated_raw else 0,
        "isolated_frac": round((max(isolated) if isolated else 0) / pixels, 8),
        "depth_isolated_px": max(depth_iso) if depth_iso else 0,
        "depth_isolated_raw_px": max(depth_iso_raw) if depth_iso_raw else 0,
        "depth_isolated_frac": round((max(depth_iso) if depth_iso else 0) / pixels, 8),
        "iso_series": isolated,
        "depth_iso_series": depth_iso,
        "holes_px": max(holes) if holes else 0,
        "bright_px": max(bright) if bright else 0,
        "valid_frac": [round(v, 5) for v in valid_frac],
        "valid_span": round(max(valid_frac) - min(valid_frac), 5) if valid_frac else 0.0,
        "pixels": pixels,
    }


def compare_fill(off, on):
    """Filled pixels and filled pixels whose depth disagrees with their neighbours."""
    off_empty = off == 0.0
    valid = on > 0.0
    filled = off_empty & valid
    median = nan_neighbor_median(on, valid)
    with np.errstate(invalid="ignore"):
        consistent = np.isfinite(median) & (median > 0.0) \
            & (np.abs(on - median) <= 0.02 * median)
    return {
        "filled_px": int(np.count_nonzero(filled)),
        "far_px": int(np.count_nonzero(filled & ~consistent)),
    }


def direction_of(yaw_deg, pitch_deg):
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cos_pitch = math.cos(pitch)
    return math.sin(yaw) * cos_pitch, math.sin(pitch), -math.cos(yaw) * cos_pitch


def queue_total(gameplay):
    """Outstanding streaming work around the camera (not cleanup counters)."""
    if not isinstance(gameplay, dict):
        return None
    keys = ("lfc_queue", "lfc_pending_commands", "lfc_deferred",
            "mesh_requests", "meshes_in_flight", "pending_uploads")
    total = 0
    found = False
    for key in keys:
        value = gameplay.get(key)
        if isinstance(value, (int, float)):
            total += value
            found = True
    return total if found else None


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------

class StressError(RuntimeError):
    pass


class Stress:
    def __init__(self, args, plan, out_dir, log_path):
        self.args = args
        self.plan = plan
        self.out_dir = out_dir
        self.log_path = log_path
        self.client = None
        self.proc = None
        self.log_handle = None
        self.start_y = 0.0
        self.schedule = plan["segments"]
        self.current_segment = 0
        self.started_at = time.time()

        self.samples = []
        self.poses = []
        self.stream_polls = []
        self.log_entries = []
        self.log_seen = set()
        self.log_primed = False
        self.notes = []
        self.probes = []
        self.pose_errors = []
        self.fill_audit = None
        self.ground_cache = {}

        self.last_history_index = -1
        self.offset = None
        self.history_gaps = 0
        self.rpc_failures = 0
        self.pose_queue_full = 0
        self.last_pose = None
        self.pending_pose_check = None
        self.probe_enabled = bool(args.probe)
        self.probe_failures = 0
        self.clock_shift = 0.0
        self.run_started_at = None
        self.log_baseline_bytes = 0

        now = time.perf_counter()
        self.next_frames_poll = now + 0.6
        self.next_stream_poll = now + 0.6
        self.next_log_poll = now + 1.0
        self.started_utc = datetime.now(timezone.utc)

    # -- plumbing ---------------------------------------------------------

    def note(self, message):
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        self.notes.append(line)
        print(line, file=sys.stderr, flush=True)

    def rpc(self, fn, *args, retries=1, **kwargs):
        last = None
        for _ in range(retries + 1):
            try:
                return fn(*args, **kwargs)
            except TimeoutError as exc:
                last = exc
                continue
        self.rpc_failures += 1
        raise StressError(f"rpc timed out: {last}")

    def console(self, line, timeout=20.0):
        return self.client.console_execute(line)

    def console_text(self, line):
        meta = self.console(line)
        for key in ("message", "payload_json"):
            value = meta.get(key)
            if isinstance(value, str) and value:
                return value
        return ""

    def status(self):
        meta = self.client.get_status()
        return meta.get("status", meta)

    # -- startup ----------------------------------------------------------

    def endpoint_busy(self):
        zmq_client = import_pymi()
        probe = zmq_client.ViewerClient(self.args.endpoint)
        probe.recv_timeout_ms = 500
        try:
            probe.get_status()
            return True
        except Exception:
            return False
        finally:
            try:
                probe.close()
            except Exception:
                pass

    def launch(self):
        exe = Path(self.args.exe)
        if not exe.exists():
            raise StressError(f"executable not found: {exe}")
        work_dir = Path(self.args.work_dir) if self.args.work_dir else exe.parent
        env = os.environ.copy()
        env["MACROMC_ZMQ_ENDPOINT"] = self.args.endpoint
        if self.args.validation:
            settings = self.out_dir / "vk_layer_settings.txt"
            settings.write_text(json.dumps({
                "file_format_version": "1.0.0",
                "layer_settings": {
                    "khronos_validation.debug_action": "VK_DBG_LAYER_ACTION_LOG_OUTPUT",
                    "khronos_validation.log_filename": "stderr",
                    "khronos_validation.report_flags": "error,warn",
                    "khronos_validation.verbose": True,
                    "khronos_validation.enable_message_limit": False,
                },
            }, indent=2), encoding="utf-8")
            env["VK_INSTANCE_LAYERS"] = "VK_LAYER_KHRONOS_validation"
            env["VK_LAYER_SETTINGS_PATH"] = str(settings)

        command = [str(exe), "--no-shader-popup"]
        if self.args.scale:
            command += ["--scale", str(self.args.scale)]
        command += list(self.args.app_arg or [])

        self.note(f"launching {exe} (cwd {work_dir})")
        self.log_handle = open(self.log_path, "wb")
        self.proc = subprocess.Popen(command, cwd=str(work_dir), env=env,
                                     stdout=self.log_handle, stderr=subprocess.STDOUT)

    def wait_reachable(self, timeout):
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            if self.proc is not None and self.proc.poll() is not None:
                raise StressError(
                    f"application exited during startup: code {self.proc.returncode}")
            try:
                self.status()
                return
            except Exception as exc:
                last = exc
                time.sleep(0.5)
        raise StressError(f"application not reachable in {timeout:.0f} s: {last}")

    def wait_world(self, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                stats = self.client.call("get_streaming_stats")
            except Exception:
                time.sleep(0.5)
                continue
            gameplay = (stats or {}).get("gameplay") or {}
            if gameplay and gameplay.get("stream_age_ms") not in (None, UINT64_MAX):
                return
            time.sleep(0.5)
        raise StressError("world did not become ready")

    def setup(self):
        self.client = make_client(self.args.endpoint, self.args.rpc_timeout_ms)
        if not self.args.attach:
            if self.endpoint_busy():
                raise StressError(
                    f"endpoint {self.args.endpoint} already has a responder; "
                    "use --attach or a free --endpoint")
            self.launch()
        reachable_at = time.time()
        self.wait_reachable(self.args.startup_timeout)
        reachable_after = time.time() - reachable_at
        self.wait_world(self.args.startup_timeout)
        try:
            self.client.set_suspended(False)
        except Exception as exc:
            self.note(f"resume failed: {exc}")
        initial = self.status()
        camera = initial.get("camera") or {}
        position = camera.get("position") or [0.0, 0.0, 0.0]
        self.start_y = float(position[1])
        for line in ("mc menu off",):
            try:
                self.console(line)
            except Exception as exc:
                self.note(f"{line} failed: {exc}")
        if not self.args.keep_time and self.args.time_cycle is not None:
            try:
                self.console("mc time auto off")
                self.console(f"mc time set {self.args.time_cycle:g}")
            except Exception as exc:
                self.note(f"time setup failed: {exc}")
        self.prime_logs()
        self.log_baseline_bytes = self.log_size()
        return {"reachable_after_s": round(reachable_after, 2),
                "initial_camera": camera}

    def prime_logs(self):
        try:
            logs = self.client.get_recent_logs(self.args.log_count)
        except Exception:
            logs = []
        for entry in logs:
            self.log_seen.add(self.log_key(entry))
        self.log_primed = True

    def log_size(self):
        try:
            return self.log_path.stat().st_size
        except OSError:
            return 0

    # -- world queries ----------------------------------------------------

    def ground(self, x, z):
        key = (round(x / 32.0), round(z / 32.0))
        if key in self.ground_cache:
            return self.ground_cache[key]
        sx = max(-DOMAIN_HALF_M + 1000.0, min(DOMAIN_HALF_M - 1000.0, x))
        sz = max(-DOMAIN_HALF_M + 1000.0, min(DOMAIN_HALF_M - 1000.0, z))
        elevation = None
        water = None
        outside = False
        try:
            text = self.console_text(f"mc map sample {sx:.1f} {sz:.1f}")
        except Exception as exc:
            self.ground_cache[key] = (None, None, False)
            self.note(f"map sample at {sx:.0f},{sz:.0f} failed: {exc}")
            return self.ground_cache[key]
        match = re.search(r"elevation:\s*(-?[0-9.]+)\s*m", text)
        if match:
            elevation = float(match.group(1))
        match = re.search(r"water:\s*surface\s*(-?[0-9.]+)\s*m", text)
        if match:
            water = float(match.group(1))
        outside = "outside the domain" in text
        if elevation is None and not outside:
            self.note(f"map sample unparsed at {sx:.0f},{sz:.0f}: {text[:80]!r}")
        value = (elevation, water, outside)
        self.ground_cache[key] = value
        return value

    def resolve(self, tick):
        if tick.height == "absolute":
            y = tick.offset
        else:
            elevation, water, _outside = self.ground(tick.x, tick.z)
            base = elevation if elevation is not None else self.start_y
            if tick.height == "surface" and water is not None:
                base = max(base, water)
            y = base + tick.offset
        return tick.x, y, tick.z, tick.yaw, tick.pitch

    # -- pose -------------------------------------------------------------

    def send_pose(self, tick, force=False):
        x, y, z, yaw, pitch = self.resolve(tick)
        key = (round(x, 4), round(y, 4), round(z, 4), round(yaw, 4), round(pitch, 4))
        if not force and self.last_pose == key:
            return None
        direction = direction_of(yaw, pitch)
        began = time.perf_counter()
        try:
            meta = self.client.set_camera(position=[x, y, z], direction=list(direction))
            queued = meta.get("queued", True)
        except Exception as exc:
            error = getattr(exc, "meta", {}) or {}
            code = str(error.get("err_code", ""))
            if "queue" in code.lower() or "queue" in str(exc).lower():
                self.pose_queue_full += 1
                return None
            raise
        if not queued:
            self.pose_queue_full += 1
            return None
        elapsed = (time.perf_counter() - began) * 1000.0
        self.last_pose = key
        self.pending_pose_check = (key, time.perf_counter())
        self.poses.append({
            "t": round(tick.t, 3), "segment": self.current_segment,
            "x": round(x, 2), "y": round(y, 2), "z": round(z, 2),
            "yaw": round(yaw, 2), "pitch": round(pitch, 2),
            "rpc_ms": round(elapsed, 2),
        })
        return elapsed

    # -- polling ----------------------------------------------------------

    @staticmethod
    def unwrap(item, key):
        if not isinstance(item, dict) or not item.get("ok"):
            return None
        result = item.get("result")
        if isinstance(result, dict):
            return result.get(key, result)
        return result

    def poll_frames(self):
        results = self.client.batch(
            [("get_frame_history", {}), ("get_status", {})], timeout_sec=10.0)
        if not results or len(results) < 2:
            return
        status = self.unwrap(results[1], "status")
        if isinstance(status, dict):
            self.check_pose(status)
        history = self.unwrap(results[0], "samples")
        if not isinstance(history, list) or not history:
            return
        indexes = [sample.get("index", -1) for sample in history]
        status_frame = status.get("frame_index") if isinstance(status, dict) else None
        if status_frame is not None:
            self.offset = status_frame - max(indexes)
        if self.last_history_index >= 0 and indexes[0] > self.last_history_index + 1:
            self.history_gaps += 1
        segment = self.current_segment
        now = time.perf_counter() - (self.run_started_at or time.perf_counter())
        for sample in history:
            if sample.get("index", -1) <= self.last_history_index:
                continue
            row = dict(sample)
            row["frame"] = sample.get("index", -1) + (self.offset or 0)
            row["segment"] = segment
            row["category"] = self.schedule[segment].category \
                if segment < len(self.schedule) else ""
            row["t"] = round(now, 3)
            self.samples.append(row)
        self.last_history_index = max(self.last_history_index, max(indexes))

    def check_pose(self, status):
        if self.pending_pose_check is None:
            return
        key, sent_at = self.pending_pose_check
        if time.perf_counter() - sent_at < 0.35:
            return
        position = (status.get("camera") or {}).get("position")
        if not isinstance(position, list) or len(position) != 3:
            return
        error = math.sqrt(sum((position[i] - key[i]) ** 2 for i in range(3)))
        self.pose_errors.append(round(error, 3))
        self.pending_pose_check = None

    def poll_stream(self):
        try:
            stats = self.client.call("get_streaming_stats")
        except Exception as exc:
            self.note(f"streaming stats failed: {exc}")
            return
        gameplay = (stats or {}).get("gameplay") or {}
        render = (stats or {}).get("render") or {}
        self.stream_polls.append({
            "t": round(time.perf_counter() - (self.run_started_at
                                              or time.perf_counter()), 3),
            "segment": self.current_segment,
            "queue": queue_total(gameplay),
            "stream_age_ms": gameplay.get("stream_age_ms"),
            "gameplay": gameplay,
            "render": render,
        })

    @staticmethod
    def log_key(entry):
        return (entry.get("timestamp_ms"), entry.get("text"), entry.get("location"))

    def poll_logs(self):
        try:
            logs = self.client.get_recent_logs(self.args.log_count)
        except Exception:
            return
        for entry in logs:
            key = self.log_key(entry)
            if key in self.log_seen:
                continue
            self.log_seen.add(key)
            if not self.log_primed:
                continue
            text = str(entry.get("text", ""))
            kind = str(entry.get("type", ""))
            classified = "info"
            if kind == "error" or ERROR_LOG_PATTERN.search(text):
                classified = "error"
            elif kind == "warning" or WARNING_LOG_PATTERN.search(text):
                classified = "warning"
            if classified != "info":
                self.log_entries.append({
                    "kind": classified, "text": text,
                    "location": entry.get("location", ""),
                    "count": entry.get("count", 1),
                    "segment": self.current_segment,
                    "t": round(time.perf_counter() - (self.run_started_at
                                                     or time.perf_counter()), 2),
                })
        self.log_primed = True

    def poll_all(self, force=False):
        now = time.perf_counter()
        if force or now >= self.next_frames_poll:
            try:
                self.poll_frames()
            except Exception as exc:
                self.rpc_failures += 1
                self.note(f"frame poll failed: {exc}")
            self.next_frames_poll = time.perf_counter() + 0.5
        if force or now >= self.next_stream_poll:
            self.poll_stream()
            self.next_stream_poll = time.perf_counter() + 0.5
        if force or now >= self.next_log_poll:
            self.poll_logs()
            self.next_log_poll = time.perf_counter() + 1.0

    # -- probes -----------------------------------------------------------

    def probe(self, tag, local_t):
        if not self.probe_enabled or self.probe_failures >= 3:
            return None
        if np is None:
            self.note("probes disabled: numpy is not installed")
            self.probe_enabled = False
            return None

        segment = self.current_segment
        result = {
            "tag": tag,
            "segment": segment,
            "category": self.schedule[segment].category,
            "local_t": round(local_t, 2),
            "frame": self.frame_now(),
        }
        queue, age = self.stream_state()
        result["queue"] = queue
        result["stream_age_ms"] = age
        # hold the pose so the chunks around it can finish streaming in
        deadline = time.time() + self.args.probe_settle
        while queue is not None and queue > self.args.probe_max_queue \
                and time.time() < deadline:
            time.sleep(0.5)
            queue, age = self.stream_state()
        result["queue"] = queue
        result["stream_age_ms"] = age
        types = ["color"] + (["depth", "normal"] if self.args.probe_depth else [])
        frames = []
        began = time.perf_counter()
        try:
            self.client.set_suspended(True)
            time.sleep(0.25)
            self.poll_all(force=True)
            self.client.step_frames(2, timeout_sec=60.0)
            self.poll_all(force=True)
            for _ in range(max(3, self.args.probe_frames)):
                response = self.client.render_and_export_current_frame(
                    types=types, pre_frames=1, timeout_sec=180.0)
                by_name = {e["name"]: e["data"] for e in response["exports"]}
                missing = [name for name in types if name not in by_name]
                if missing:
                    raise StressError(f"export missing channels {missing}")
                frames.append(by_name)
                self.poll_all(force=True)
            if self.args.audit_probes and self.args.probe_depth:
                result["fill"] = self.fill_probe()
        except Exception as exc:
            self.probe_failures += 1
            result["error"] = str(exc)
            result["wall_s"] = round(time.perf_counter() - began, 2)
            self.note(f"probe {tag} failed: {exc}")
            return result
        finally:
            try:
                self.client.set_suspended(False)
            except Exception:
                pass
        result["wall_s"] = round(time.perf_counter() - began, 2)

        metrics = probe_metrics(frames, self.args.probe_delta, self.args.probe_depth,
                                self.args.depth_delta)
        result.update(metrics)
        # churn between static frames means streaming, not flicker
        result["noisy"] = metrics["changed_frac"] > self.args.probe_max_change \
            or metrics["valid_span"] > self.args.valid_delta
        threshold = self.args.flicker_frac * metrics["pixels"]
        result["flagged"] = not result["noisy"] and max(
            metrics["isolated_px"], metrics["depth_isolated_px"]) > threshold
        result["ok"] = True
        index = len(self.probes)
        self.probes.append(result)
        if result["flagged"] or self.args.save_probes:
            self.save_probe(index, result, frames)
        fill = result.get("fill") or {}
        print(f"probe {index:02d} seg={segment} {self.schedule[segment].category} "
              f"frame={result['frame']} iso={metrics['isolated_px']} "
              f"depth_iso={metrics['depth_isolated_px']} holes={metrics['holes_px']} "
              f"bright={metrics['bright_px']} change={metrics['changed_frac']:.4f} "
              f"valid_span={metrics['valid_span']:.4f} "
              f"fill={fill.get('filled_px')}/{fill.get('far_px')} "
              f"flag={result['flagged']} noisy={result['noisy']}",
              file=sys.stderr, flush=True)
        return result

    def frame_now(self):
        try:
            return int(self.status().get("frame_index", -1))
        except Exception:
            return -1

    def save_probe(self, index, result, frames):
        if Image is None or np is None or self.args.no_images:
            return
        name = f"probe{index:03d}"
        directory = self.out_dir / "probes"
        directory.mkdir(parents=True, exist_ok=True)
        for frame_index, frame in enumerate(frames):
            rgb = frame["color"][..., [2, 1, 0]]
            Image.fromarray(np.ascontiguousarray(rgb)).save(
                directory / f"{name}_{frame_index}.png")

        if len(frames) >= 3:
            lumas = [luma_of(f["color"]) for f in frames]
            masks = []
            for index in range(1, len(frames) - 1):
                raw = (np.abs(lumas[index] - lumas[index - 1]) > self.args.probe_delta) \
                    & (np.abs(lumas[index] - lumas[index + 1]) > self.args.probe_delta) \
                    & (np.abs(lumas[index - 1] - lumas[index + 1])
                       <= self.args.probe_delta * 0.5)
                iso = erode(raw)
                depth_iso = np.zeros_like(iso)
                holes = np.zeros_like(iso)
                if "depth" in frames[index]:
                    d0 = frames[index - 1]["depth"][..., 0]
                    d1 = frames[index]["depth"][..., 0]
                    d2 = frames[index + 1]["depth"][..., 0]
                    depth_iso = erode(
                        (depth_differs(d1, d0, self.args.depth_delta)
                         | depth_differs(d1, d2, self.args.depth_delta))
                        & ~depth_differs(d0, d2, self.args.depth_delta * 0.5))
                    valid = d1 > 0.0
                    holes = (~valid) & (neighbor_count(valid) >= 8)
                masks.append((index, iso, depth_iso, holes))
            index, mask, depth_iso, holes = max(
                masks, key=lambda m: int(m[1].sum() + m[2].sum()))
            view = self.overlay(frames[index]["color"], mask, depth_iso, holes)
            Image.fromarray(np.ascontiguousarray(view)).save(
                directory / f"{name}_flicker.png")
            self.save_sheet(directory, name, frames, index, mask)
        (directory / f"{name}.json").write_text(
            json.dumps(result, indent=1), encoding="utf-8")

    @staticmethod
    def overlay(color, mask, depth_iso, holes):
        view = np.array(color[..., [2, 1, 0]], dtype=np.uint8)
        view[holes] = [0, 255, 255]
        view[depth_iso] = [255, 0, 255]
        view[mask] = [255, 0, 0]
        return view

    @staticmethod
    def save_sheet(directory, name, frames, mid, mask):
        if Image is None:
            return
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            return
        picks = np.linspace(0, len(ys) - 1, min(3, len(ys)), dtype=int)
        tiles = []
        for pick in picks:
            y, x = int(ys[pick]), int(xs[pick])
            crops = []
            for index in (max(0, mid - 1), mid, min(len(frames) - 1, mid + 1)):
                rgb = frames[index]["color"][..., [2, 1, 0]]
                y0, y1 = max(0, y - 48), min(rgb.shape[0], y + 48)
                x0, x1 = max(0, x - 48), min(rgb.shape[1], x + 48)
                patch = rgb[y0:y1, x0:x1]
                crops.append(np.repeat(np.repeat(patch, 3, axis=0), 3, axis=1))
            rows = min(c.shape[0] for c in crops)
            tiles.append(np.concatenate([c[:rows] for c in crops], axis=1))
        width = min(t.shape[1] for t in tiles)
        sheet = np.concatenate([t[:, :width] for t in tiles], axis=0)
        Image.fromarray(np.ascontiguousarray(sheet)).save(
            directory / f"{name}_sheet.png")

    # -- fill audit -------------------------------------------------------

    def fill_probe(self):
        """A/B the visibility hole repair at the current (suspended) pose."""
        previous = True
        try:
            meta = self.client.get_cvar(FILL_CVAR)
            payload = meta.get("cvar") if isinstance(meta.get("cvar"), dict) else meta
            value = payload.get("value")
            if isinstance(value, (bool, int)):
                previous = bool(value)
        except Exception:
            pass
        frames = {}
        try:
            for setting in (False, True):
                self.client.set_cvar(FILL_CVAR, setting)
                self.client.step_frames(1, timeout_sec=60.0)
                response = self.client.render_and_export_current_frame(
                    types=["depth"], pre_frames=1, timeout_sec=180.0)
                frames[setting] = response["exports"][0]["data"][..., 0].copy()
        finally:
            try:
                self.client.set_cvar(FILL_CVAR, previous)
            except Exception:
                pass
        return compare_fill(frames[False], frames[True])

    def audit_fill(self):
        if np is None:
            self.note("fill audit skipped: numpy is not installed")
            return None
        result = {"ok": False}
        previous = True
        try:
            try:
                meta = self.client.get_cvar(FILL_CVAR)
                payload = meta.get("cvar") if isinstance(meta.get("cvar"), dict) else meta
                value = payload.get("value")
                if isinstance(value, (bool, int)):
                    previous = bool(value)
            except Exception as exc:
                self.note(f"read {FILL_CVAR} failed: {exc}")

            self.client.set_suspended(True)
            time.sleep(0.3)
            phases = {}
            for setting in (False, True):
                self.client.set_cvar(FILL_CVAR, setting)
                self.client.step_frames(2, timeout_sec=60.0)
                captured = []
                for _ in range(16):
                    response = self.client.render_and_export_current_frame(
                        types=["depth"], pre_frames=1, timeout_sec=180.0)
                    captured.append(response["exports"][0]["data"][..., 0].copy())
                phases[setting] = captured

            off, on = phases[False], phases[True]
            # exports advance one frame each, so the jitter cycle repeats here
            step = 4
            locked_off = all(np.array_equal(off[i], off[i + step])
                             for i in range(len(off) - step))
            locked_on = all(np.array_equal(on[i], on[i + step])
                            for i in range(len(on) - step))
            a, b = off[step], on[step]

            a_empty = a == 0.0
            b_empty = b == 0.0
            filled = a_empty & ~b_empty
            lost = ~a_empty & b_empty
            overwritten = ~a_empty & ~b_empty & depth_differs(a, b)

            valid_a = ~a_empty
            neighbor_max = np.zeros_like(a)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    shifted = np.roll(
                        np.roll(np.where(valid_a, a, -np.inf), dy, axis=0), dx, axis=1)
                    neighbor_max = np.maximum(neighbor_max, shifted)
            with np.errstate(invalid="ignore"):
                consistent = np.isfinite(neighbor_max) & (neighbor_max > 0.0) \
                    & (np.abs(b - neighbor_max) <= 0.02 * neighbor_max)
            far = filled & ~consistent

            result = {
                "ok": True,
                "phase_locked_off": bool(locked_off),
                "phase_locked_on": bool(locked_on),
                "filled_px": int(np.count_nonzero(filled)),
                "overwritten_px": int(np.count_nonzero(overwritten)),
                "lost_px": int(np.count_nonzero(lost)),
                "far_px": int(np.count_nonzero(far)),
                "holes_off_px": int(np.count_nonzero(
                    a_empty & (neighbor_count(valid_a) >= 6))),
                "holes_on_px": int(np.count_nonzero(
                    b_empty & (neighbor_count(~b_empty) >= 6))),
                "previous_value": previous,
            }
        except Exception as exc:
            result["error"] = str(exc)
            self.note(f"fill audit failed: {exc}")
        finally:
            try:
                self.client.set_cvar(FILL_CVAR, previous)
            except Exception:
                pass
            try:
                self.client.set_suspended(False)
            except Exception:
                pass
        self.fill_audit = result
        return result

    # -- main loop --------------------------------------------------------

    def wait_until(self, target):
        while True:
            now = time.perf_counter()
            if now >= target:
                return
            if now >= self.next_frames_poll:
                self.poll_frames_guarded()
            left = target - now
            if left > 0.05:
                time.sleep(min(left - 0.001, 0.02))
            elif left > 0.0015:
                time.sleep(left - 0.001)
            else:
                time.sleep(0.0002)

    def poll_frames_guarded(self):
        try:
            self.poll_frames()
        except Exception as exc:
            self.rpc_failures += 1
            self.note(f"frame poll failed: {exc}")
            if self.rpc_failures > 15:
                raise StressError("too many RPC failures")
        self.next_frames_poll = time.perf_counter() + 0.5
        if time.perf_counter() >= self.next_stream_poll:
            self.poll_stream()
            self.next_stream_poll = time.perf_counter() + 0.5
        if time.perf_counter() >= self.next_log_poll:
            self.poll_logs()
            self.next_log_poll = time.perf_counter() + 1.0

    def run(self):
        self.current_segment = 0
        self.send_pose(self.schedule[0].ticks[0], force=True)
        time.sleep(1.0)

        began = time.perf_counter()
        self.run_started_at = began
        self.next_frames_poll = began
        self.next_stream_poll = began
        self.next_log_poll = began
        self.poll_all(force=True)

        if self.args.warmup > 0.0:
            deadline = began + self.args.warmup
            while time.perf_counter() < deadline:
                self.wait_until(min(deadline, time.perf_counter() + 0.25))
            began = time.perf_counter()
            self.run_started_at = began
            self.next_frames_poll = began
            self.next_stream_poll = began
            self.next_log_poll = began
            self.poll_all(force=True)

        for index, segment in enumerate(self.schedule):
            self.current_segment = index
            probes = sorted(segment.probe_at)
            probe_index = 0

            if segment.kind == "tp":
                self.wait_until(began + segment.t0 + self.clock_shift)
                self.send_pose(segment.ticks[0], force=True)
                for local in probes:
                    self.wait_until(began + segment.t0 + local + self.clock_shift)
                    before = time.perf_counter()
                    self.probe(f"seg{index:02d}_{segment.category}_hold", local)
                    self.clock_shift += time.perf_counter() - before
            else:
                for tick in segment.ticks:
                    self.wait_until(began + tick.t + self.clock_shift)
                    self.send_pose(tick)
                    local = tick.t - segment.t0
                    while probe_index < len(probes) \
                            and local >= probes[probe_index] - 1e-6:
                        probe_index += 1
                        before = time.perf_counter()
                        self.probe(f"seg{index:02d}_{segment.category}_t{local:.1f}", local)
                        self.clock_shift += time.perf_counter() - before

            self.poll_all(force=True)

        self.poll_all(force=True)
        self.finished_utc = datetime.now(timezone.utc)
        return time.perf_counter() - began

    # -- shutdown ---------------------------------------------------------

    def stream_state(self):
        try:
            stats = self.client.call("get_streaming_stats")
        except Exception:
            return None, None
        gameplay = (stats or {}).get("gameplay") or {}
        return queue_total(gameplay), gameplay.get("stream_age_ms")

    def settle(self):
        """Wait for the streaming queues to drain before an orderly shutdown."""
        deadline = time.time() + self.args.settle_timeout
        last = None
        while time.time() < deadline:
            queue, _age = self.stream_state()
            if queue is None:
                return last
            last = queue
            if queue <= self.args.settle_queue:
                return queue
            time.sleep(0.5)
        self.note(f"streaming queues still at {last} after {self.args.settle_timeout:.0f} s")
        return last

    def shutdown(self):
        if self.args.attach:
            if self.args.quit and self.client is not None:
                try:
                    self.console("mc quit")
                except Exception as exc:
                    self.note(f"mc quit failed: {exc}")
                return "quit requested (attach)"
            return "left running (attach)"
        if self.proc is None:
            return "not owned"
        queue = self.settle()
        if queue is not None:
            self.note(f"streaming queues at {queue} before quit")
        try:
            meta = self.console("mc quit", timeout=10.0)
            self.note(f"mc quit reply: {meta}")
        except Exception as exc:
            self.note(f"mc quit failed: {exc}")
        deadline = time.time() + self.args.quit_wait
        while time.time() < deadline and self.proc.poll() is None:
            time.sleep(0.5)
        if self.proc.poll() is None:
            try:
                status = self.status()
                self.note(f"still alive after mc quit: frame {status.get('frame_index')} "
                          f"suspended {status.get('is_suspended')}")
            except Exception as exc:
                self.note(f"still alive but unresponsive: {exc}")
        if self.proc.poll() is None:
            self.note("application did not exit, terminating")
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15.0)
            except Exception:
                self.proc.kill()
        code = self.proc.returncode
        if self.log_handle is not None:
            try:
                self.log_handle.close()
            except Exception:
                pass
        return f"exit {code}"

    def close(self):
        try:
            if self.client is not None:
                self.client.close()
        except Exception:
            pass


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

def import_pymi():
    root = Path(__file__).resolve().parents[3]
    pymi = root / "applications" / "3d_viewer" / "pymi"
    if str(pymi) not in sys.path:
        sys.path.insert(0, str(pymi))
    import zmq_client  # noqa: PLC0415
    return zmq_client


def make_client(endpoint, timeout_ms):
    zmq_client = import_pymi()
    client = zmq_client.ViewerClient(endpoint)
    client.recv_timeout_ms = timeout_ms
    return client


def build_report(stress, plan, elapsed, exit_code):
    samples = stress.samples
    frame_times = [s["frame_ms"] for s in samples
                   if isinstance(s.get("frame_ms"), (int, float)) and s["frame_ms"] > 0.0]
    gpu_times = [s["gpu_ms"] for s in samples
                 if isinstance(s.get("gpu_ms"), (int, float)) and s["gpu_ms"] >= 0.0]

    by_category, by_segment = {}, {}
    for sample in samples:
        value = sample.get("frame_ms", 0.0)
        if not isinstance(value, (int, float)) or value <= 0.0:
            continue
        by_category.setdefault(sample.get("category", ""), []).append(value)
        by_segment.setdefault(str(sample.get("segment", -1)), []).append(value)

    slowest = sorted((s for s in samples if isinstance(s.get("frame_ms"), (int, float))),
                     key=lambda s: -s["frame_ms"])[:20]

    teleports = [{
        "segment": index,
        "category": segment.category,
        "distance_km": round(segment.distance_m / 1000.0, 2),
        "hold_s": round(segment.duration, 2),
        "below_ground": segment.below_ground,
    } for index, segment in enumerate(plan["segments"]) if segment.kind == "tp"]

    peaks = {}
    for poll in stress.stream_polls:
        for group in ("gameplay", "render"):
            for key, value in (poll.get(group) or {}).items():
                if isinstance(value, (int, float)) and value != UINT64_MAX:
                    peaks[key] = max(peaks.get(key, value), value)

    settle = []
    for index, segment in enumerate(plan["segments"]):
        if segment.kind != "tp":
            continue
        window = [p for p in stress.stream_polls if p["segment"] == index]
        queue = [p["queue"] for p in window if p["queue"] is not None]
        settle.append({
            "segment": index,
            "category": segment.category,
            "queue_peak": max(queue) if queue else None,
            "queue_end": queue[-1] if queue else None,
            "polls": len(window),
        })

    errors = [e for e in stress.log_entries if e["kind"] == "error"]
    warnings = [e for e in stress.log_entries if e["kind"] == "warning"]
    flagged = [p for p in stress.probes if p.get("flagged")]

    log_tail = ""
    try:
        log_tail = stress.log_path.read_bytes()[stress.log_baseline_bytes:] \
            .decode("utf-8", "replace")
    except OSError:
        pass
    vuids = {}
    for vuid in VUID_PATTERN.findall(log_tail):
        vuids[vuid] = vuids.get(vuid, 0) + 1

    return {
        "meta": {
            "started_utc": stress.started_utc.isoformat(),
            "finished_utc": (stress.finished_utc if hasattr(stress, "finished_utc")
                             else datetime.now(timezone.utc)).isoformat(),
            "elapsed_s": round(elapsed, 2),
            "planned_s": round(plan["duration"], 2),
            "seed": plan["seed"],
            "profile": plan["profile"],
            "endpoint": stress.args.endpoint,
            "attach": stress.args.attach,
            "validation": stress.args.validation,
            "exit_code": exit_code,
            "argv": sys.argv[1:],
        },
        "performance": {
            "all": distribution(frame_times),
            "gpu": distribution(gpu_times),
            "by_category": {k: distribution(v) for k, v in by_category.items()},
            "by_segment": {k: distribution(v) for k, v in by_segment.items()},
            "slowest": [{
                "frame": s.get("frame"),
                "segment": s.get("segment"),
                "category": s.get("category"),
                "frame_ms": s.get("frame_ms"),
                "gpu_ms": s.get("gpu_ms"),
                "chunk_streaming_ms": (s.get("renderer_cpu") or {}).get(
                    "giga_voxel_chunk_streaming_ms"),
                "blas_build_ms": (s.get("renderer_cpu") or {}).get(
                    "giga_voxel_blas_build_ms"),
            } for s in slowest],
            "frames_seen": len(samples),
            "history_gaps": stress.history_gaps,
        },
        "teleports": teleports,
        "streaming": {"polls": len(stress.stream_polls), "peaks": peaks, "settle": settle},
        "poses": {
            "sent": len(stress.poses),
            "queue_full": stress.pose_queue_full,
            "position_error_m": distribution(stress.pose_errors),
        },
        "probes": {
            "total": len(stress.probes),
            "ok": len([p for p in stress.probes if p.get("ok")]),
            "flagged": len(flagged),
            "flagged_detail": flagged,
            "all": stress.probes,
        },
        "fill_audit": stress.fill_audit,
        "errors": {
            "errors": errors,
            "warnings": warnings,
            "rpc_failures": stress.rpc_failures,
            "vuids": vuids,
        },
        "notes": stress.notes,
        "verdict": {},
    }


def write_csv(path, rows, fields):
    if not rows:
        path.write_text(",".join(fields) + "\n", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_outputs(stress, plan, report):
    write_csv(stress.out_dir / "poses.csv", stress.poses,
              ["t", "segment", "x", "y", "z", "yaw", "pitch", "rpc_ms"])

    frame_rows = []
    for sample in stress.samples:
        row = {key: sample.get(key) for key in ("frame", "t", "segment", "category")}
        for key in FRAME_FIELDS:
            row[key] = sample.get(key)
        cpu = sample.get("renderer_cpu") or {}
        for key in RENDERER_FIELDS:
            row[key] = cpu.get(key)
        frame_rows.append(row)
    write_csv(stress.out_dir / "frames.csv", frame_rows,
              ["frame", "t", "segment", "category"] + FRAME_FIELDS + RENDERER_FIELDS)

    stream_rows = []
    for poll in stress.stream_polls:
        row = {"t": poll["t"], "segment": poll["segment"],
               "queue": poll["queue"], "stream_age_ms": poll["stream_age_ms"]}
        for key, value in (poll.get("gameplay") or {}).items():
            if isinstance(value, (int, float)):
                row[f"gameplay_{key}"] = value
        stream_rows.append(row)
    if stream_rows:
        write_csv(stress.out_dir / "samples.csv", stream_rows,
                  list(stream_rows[0].keys()))

    (stress.out_dir / "report.json").write_text(
        json.dumps(report, indent=1, default=str), encoding="utf-8")


def evaluate(args, report):
    checks = {}
    if "errors" in args.fail_on:
        checks["errors"] = not report["errors"]["errors"]
    if "flicker" in args.fail_on:
        checks["flicker"] = report["probes"]["flagged"] == 0
    if "holes" in args.fail_on:
        holes = [p.get("holes_px", 0) for p in report["probes"]["all"] if p.get("ok")]
        checks["holes"] = (max(holes) if holes else 0) <= args.max_holes
    if "fill" in args.fail_on:
        audit = report.get("fill_audit") or {}
        checks["fill"] = bool(audit.get("ok")) \
            and audit.get("far_px", 0) == 0 \
            and audit.get("lost_px", 0) == 0 \
            and audit.get("overwritten_px", 0) == 0
    if "slow" in args.fail_on:
        checks["slow"] = report["performance"]["all"].get("p99", 0.0) <= args.p99_frame_ms
    failed = [name for name, ok in checks.items() if not ok]
    return {"ok": not failed, "checks": checks, "failed": failed}


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------

def parse_args(argv=None):
    root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description="Long-range teleport / navigation stress test for macromc.")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--exe", default=str(
        root / "cmake-build-relwithdebinfo/applications/macromc/src/macromc_app.exe"))
    parser.add_argument("--attach", action="store_true",
                        help="drive an already running instance")
    parser.add_argument("--work-dir", default=None,
                        help="working directory of a launched instance (default: exe dir)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--profile", choices=sorted(PROFILE_ACTIONS), default="mixed")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--plan", default=None, help="replay a saved plan.json")
    parser.add_argument("--time-cycle", type=float, default=12.0,
                        help="hour of day to pin")
    parser.add_argument("--keep-time", action="store_true")
    parser.add_argument("--control-hz", type=float, default=20.0)
    parser.add_argument("--warmup", type=float, default=5.0)
    parser.add_argument("--probe", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--probe-depth", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--probe-every", type=float, default=8.0,
                        help="probe interval inside travel segments, 0 disables")
    parser.add_argument("--probe-frames", type=int, default=6)
    parser.add_argument("--probe-delta", type=float, default=0.08)
    parser.add_argument("--depth-delta", type=float, default=0.05,
                        help="relative depth change that counts as a flicker")
    parser.add_argument("--flicker-frac", type=float, default=0.0005)
    parser.add_argument("--save-probes", action="store_true")
    parser.add_argument("--no-images", action="store_true")
    parser.add_argument("--audit-fill", action="store_true")
    parser.add_argument("--audit-probes", action="store_true",
                        help="A/B the fill pass at every probe")
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--scale", type=float, default=None)
    parser.add_argument("--app-arg", action="append", default=[])
    parser.add_argument("--fail-on", default="errors,flicker")
    parser.add_argument("--max-holes", type=int, default=0)
    parser.add_argument("--p99-frame-ms", type=float, default=33.4)
    parser.add_argument("--startup-timeout", type=float, default=300.0)
    parser.add_argument("--rpc-timeout-ms", type=int, default=20000)
    parser.add_argument("--log-count", type=int, default=256)
    parser.add_argument("--probe-max-queue", type=int, default=1024,
                        help="wait for the streaming queues to fall to this")
    parser.add_argument("--probe-settle", type=float, default=6.0,
                        help="seconds a probe holds still for streaming before capture")
    parser.add_argument("--probe-max-change", type=float, default=0.01,
                        help="pixel change fraction above which a probe is noisy")
    parser.add_argument("--valid-delta", type=float, default=0.002,
                        help="covered-pixel fraction span above which a probe is noisy")
    parser.add_argument("--settle-timeout", type=float, default=15.0)
    parser.add_argument("--settle-queue", type=int, default=512)
    parser.add_argument("--quit-wait", type=float, default=30.0,
                        help="seconds to wait for an orderly exit before terminating")
    parser.add_argument("--quit", action="store_true",
                        help="quit the instance even in --attach mode")
    parser.add_argument("--no-quit", action="store_true",
                        help="leave a launched instance running")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.fail_on = {item.strip() for item in args.fail_on.split(",") if item.strip()}
    unknown = args.fail_on - {"errors", "flicker", "holes", "fill", "slow"}
    if unknown:
        parser.error(f"unknown --fail-on checks: {sorted(unknown)}")
    if args.no_quit:
        args.quit = False
    return args


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.plan:
        plan = plan_from_json(json.loads(Path(args.plan).read_text(encoding="utf-8")))
    else:
        plan = generate(args)
    (out_dir / "plan.json").write_text(
        json.dumps(plan_to_json(plan), indent=1), encoding="utf-8")

    if args.dry_run:
        print(json.dumps({"dry_run": True, "plan": plan_summary(plan),
                          "out_dir": str(out_dir)}), flush=True)
        return 0

    stress = Stress(args, plan, out_dir, out_dir / "app.log")
    elapsed = 0.0
    exit_code = 0
    try:
        startup = stress.setup()
        elapsed = stress.run()
        if args.audit_fill:
            stress.audit_fill()
        report = build_report(stress, plan, elapsed, exit_code)
        verdict = evaluate(args, report)
        report["verdict"] = verdict
        report["startup"] = startup
        exit_code = 0 if verdict["ok"] else 1
        report["meta"]["exit_code"] = exit_code
        write_outputs(stress, plan, report)
        print(json.dumps({
            "ok": verdict["ok"],
            "exit": exit_code,
            "planned_s": round(plan["duration"], 1),
            "elapsed_s": round(elapsed, 1),
            "frames": report["performance"]["frames_seen"],
            "p50_ms": report["performance"]["all"].get("p50"),
            "p99_ms": report["performance"]["all"].get("p99"),
            "max_ms": report["performance"]["all"].get("max"),
            "probes": report["probes"]["total"],
            "flagged": report["probes"]["flagged"],
            "errors": len(report["errors"]["errors"]),
            "warnings": len(report["errors"]["warnings"]),
            "failed": verdict["failed"],
            "out_dir": str(out_dir),
        }), flush=True)
    except KeyboardInterrupt:
        exit_code = 130
        print(json.dumps({"ok": False, "exit": 130, "error": "interrupted",
                          "out_dir": str(out_dir)}), flush=True)
    except Exception as exc:
        exit_code = 3 if isinstance(exc, StressError) else 4
        print(f"stress failed: {exc}", file=sys.stderr, flush=True)
        try:
            report = build_report(stress, plan, elapsed, exit_code)
            report["error"] = str(exc)
            write_outputs(stress, plan, report)
        except Exception as report_exc:
            print(f"report failed: {report_exc}", file=sys.stderr, flush=True)
        print(json.dumps({"ok": False, "exit": exit_code, "error": str(exc),
                          "out_dir": str(out_dir)}), flush=True)
    finally:
        try:
            stopped = stress.shutdown()
            if stopped:
                print(f"instance: {stopped}", file=sys.stderr, flush=True)
        except Exception as exc:
            print(f"shutdown failed: {exc}", file=sys.stderr, flush=True)
        stress.close()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
