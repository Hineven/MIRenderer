"""
MacroMC 64 km streaming stress campaign driver (pymi client, no raw sockets).

Drives an already-running MacroMC instance over its ZMQ RPC surface: suspends
rendering, advances frames explicitly with step_frames(), teleports the player
camera, and polls get_gigavoxel_lfc_stats / get_status / get_recent_logs into
CSV + JSON metrics under a caller-provided output directory.

Stages (--stages, comma separated, or "all"; run in this order):
  static_convergence  Hold the origin until the LFC selection settles.
  teleport_matrix     Teleport to +/-2/16/32/64 km offsets on X/Z and the
                      diagonals (distances configurable via --matrix-km);
                      settle-gate after every teleport.
  tour                Closed 64-waypoint loop at --tour-radius-km, settling
                      every --tour-check-every waypoints plus the final return.
  border_jitter       Rapid +/-amplitude hops around a far border point with
                      no settle in between, then one settle gate.
  near_far            Repeated instant trips between origin and a far point
                      (--far-km), then one settle gate.
  soak                Timed hold with periodic sampling and "mc debug dump"
                      log capture, then one settle gate.
  image_sanity        Export color/backbuffer PNGs with brightness stats.

Modes:
  --mode cold  Fresh world / cold caches. Initial convergence gets the
               generous --cold-converge-frames budget (no fixed frame gate);
               per-waypoint gates stay non-fatal and are only recorded. The
               run still ends with a strict final settle.
  --mode warm  Warm caches. After --settle-frames every gate must report at
               least one active LFC asset and zero raster/rt unresolved and
               fallback nodes, pending_requests, uploading_nodes and
               stale_uploading_nodes. Any violation fails the run.

Budgets: --host-budget-mb / --device-budget-mb (optional) are enforced
client-side against summed host_bytes / resident_bytes from
get_gigavoxel_lfc_stats; MacroMC exposes no set_gigavoxel_lfc_budgets RPC
(that RPC is 3d_viewer only).

Outputs (inside --out-dir): campaign_metrics.csv (one row per poll),
campaign_report.json (per-stage results, errors, summary), sanity_*.png.

Usage:
  python macromc_64km_campaign.py --dry-run                # plan only, no renderer
  python macromc_64km_campaign.py --out-dir runs/warm1 --mode warm
  python macromc_64km_campaign.py --out-dir runs/cold1 --mode cold --soak-seconds 300
  python macromc_64km_campaign.py --out-dir runs/matrix --stages teleport_matrix \
      --matrix-km 2,16,32,64 --host-budget-mb 6144 --device-budget-mb 3072

Notes: suspended rendering is paced near display refresh (~60 fps), so N
stepped frames cost roughly N/60 seconds wall time; a full default cold run
takes on the order of tens of minutes. Error logs (type "error" or matching
known fatal patterns) that appear after connect fail the run. Exit codes:
0 pass, 1 campaign failure, 2 usage, 3 connection failure, 130 interrupted.
Requires pyzmq + numpy (pymi dependencies) and Pillow for PNG output.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_ENDPOINT = os.environ.get("PYMI_ENDPOINT", "tcp://127.0.0.1:25958")
STAGE_NAMES = ["static_convergence", "teleport_matrix", "tour", "border_jitter",
               "near_far", "soak", "image_sanity"]
SUM_KEYS = ["registered_nodes", "host_nodes", "uploading_nodes", "resident_nodes", "empty_nodes",
            "ready_uploading_nodes", "stale_uploading_nodes", "required_uploading_nodes",
            "raster_nodes", "rt_nodes", "raster_unresolved_nodes", "rt_unresolved_nodes",
            "pending_requests", "host_bytes", "resident_bytes", "pending_bytes"]
ERROR_LOG_PATTERN = re.compile(
    r"device\s*lost|validation error|vk::|assert|exception|corrupt|out of memory|fatal|gpu hang",
    re.IGNORECASE)


def import_pymi():
    """Import pymi from the repo copy at applications/3d_viewer when not installed."""
    try:
        import pymi
        return pymi
    except ImportError:
        pass
    parent = Path(os.environ.get(
        "PYMI_PARENT_DIR", Path(__file__).resolve().parents[2] / "3d_viewer"))
    sys.path.insert(0, str(parent))
    import pymi
    return pymi


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="MacroMC 64 km GigaVoxel LFC streaming stress campaign (pymi client).")
    p.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="MacroMC ZMQ endpoint")
    p.add_argument("--out-dir", type=Path,
                   help="metrics/report output directory (required unless --dry-run)")
    p.add_argument("--stages", default="all",
                   help=f"comma list from {','.join(STAGE_NAMES)} or 'all'")
    p.add_argument("--mode", choices=["cold", "warm"], default="cold")
    p.add_argument("--origin", nargs=3, type=float, default=[0.0, 600.0, 0.0],
                   metavar=("X", "Y", "Z"), help="campaign origin (teleport base position)")
    p.add_argument("--direction", nargs=3, type=float,
                   default=[0.0, -0.4472135954999579, -0.8944271909999159],
                   metavar=("DX", "DY", "DZ"), help="fixed camera direction")
    p.add_argument("--matrix-km", default="2,16,32,64",
                   help="teleport matrix distances in km (axes + diagonals)")
    p.add_argument("--tour-radius-km", type=float, default=32.0)
    p.add_argument("--tour-waypoints", type=int, default=64)
    p.add_argument("--tour-check-every", type=int, default=8)
    p.add_argument("--border-km", type=float, default=32.0)
    p.add_argument("--jitter-count", type=int, default=128)
    p.add_argument("--jitter-amplitude", type=float, default=16.0)
    p.add_argument("--far-km", type=float, default=64.0)
    p.add_argument("--trip-count", type=int, default=8)
    p.add_argument("--soak-seconds", type=float, default=60.0)
    p.add_argument("--poll-frames", type=int, default=30, help="frames stepped per stats poll")
    p.add_argument("--hop-frames", type=int, default=4, help="frames per tour / near-far hop")
    p.add_argument("--jitter-frames", type=int, default=1, help="frames per jitter hop")
    p.add_argument("--settle-frames", type=int, default=900,
                   help="warm-mode settle budget per gate")
    p.add_argument("--cold-converge-frames", type=int, default=2400,
                   help="cold-mode convergence budget (initial and final settle)")
    p.add_argument("--image-pre-frames", type=int, default=30)
    p.add_argument("--image-channels", default="color,backbuffer")
    p.add_argument("--strict-images", action="store_true",
                   help="fail image sanity when a frame is (nearly) all black")
    p.add_argument("--host-budget-mb", type=float,
                   help="fail when summed host_bytes exceeds this")
    p.add_argument("--device-budget-mb", type=float,
                   help="fail when summed resident_bytes exceeds this")
    p.add_argument("--connect-retries", type=int, default=60)
    p.add_argument("--rpc-timeout-ms", type=int, default=120000)
    p.add_argument("--log-count", type=int, default=200)
    p.add_argument("--dry-run", action="store_true",
                   help="print the waypoint plan as JSON and exit (no renderer needed)")
    args = p.parse_args(argv)

    try:
        args.matrix_km = [float(v) * 1000.0 for v in str(args.matrix_km).split(",") if v.strip()]
    except ValueError:
        p.error("--matrix-km must be comma-separated numbers")
    if not args.matrix_km:
        p.error("--matrix-km must contain at least one distance")
    args.image_channels = [c.strip() for c in args.image_channels.split(",") if c.strip()]
    names = list(STAGE_NAMES) if args.stages.strip().lower() == "all" else \
        [s.strip() for s in args.stages.split(",") if s.strip()]
    bad = [s for s in names if s not in STAGE_NAMES]
    if bad:
        p.error(f"unknown stages: {bad} (choose from {STAGE_NAMES} or 'all')")
    args.stage_list = names
    if not args.dry_run and not args.out_dir:
        p.error("--out-dir is required (or use --dry-run)")
    return args


def offset_position(origin, dx, dz):
    return [origin[0] + dx, origin[1], origin[2] + dz]


def build_plan(args):
    """Ordered (stage, label, position, kind) waypoints for the plan-driven stages."""
    origin = args.origin
    plan = []
    if "teleport_matrix" in args.stage_list:
        for d in args.matrix_km:
            for sx, sz in [(1, 0), (-1, 0), (0, 1), (0, -1),
                           (1, 1), (1, -1), (-1, 1), (-1, -1)]:
                dx, dz = sx * d, sz * d
                label = f"tp_x{dx / 1000.0:+g}km_z{dz / 1000.0:+g}km"
                plan.append(("teleport_matrix", label, offset_position(origin, dx, dz), "gate"))
    if "tour" in args.stage_list:
        radius, n = args.tour_radius_km * 1000.0, args.tour_waypoints
        for i in range(n + 1):  # +1 closes the loop by returning to waypoint 0
            angle = 2.0 * math.pi * (i % n) / n
            kind = "gate" if (i % args.tour_check_every == 0 or i == n) else "hop"
            plan.append(("tour", f"wp{i:02d}_a{round(math.degrees(angle)):04d}",
                         offset_position(origin, radius * math.cos(angle),
                                        radius * math.sin(angle)), kind))
    return plan


class Campaign:
    def __init__(self, client, args, out_dir):
        self.client, self.args, self.out_dir = client, args, out_dir
        self.report = {"meta": {"started_utc": datetime.now(timezone.utc).isoformat(),
                                "endpoint": args.endpoint, "mode": args.mode,
                                "args": {k: str(v) for k, v in vars(args).items()}},
                       "stages": {}, "errors": [], "budget_violations": [], "failures": []}
        self.csv_path = out_dir / "campaign_metrics.csv"
        self.csv_file = open(self.csv_path, "w", newline="", encoding="utf-8")
        self.header = (["ts", "stage", "label", "frame_index", "cam_x", "cam_y", "cam_z",
                        "assets", "settled"] + SUM_KEYS
                       + ["raster_unresolved", "rt_unresolved"])
        self.writer = csv.DictWriter(self.csv_file, fieldnames=self.header, extrasaction="ignore")
        self.writer.writeheader()
        self.frames_stepped = 0
        self.last_position = list(args.origin)
        # Baseline the current error-log state so pre-existing entries do not
        # fail the campaign; only new entries or count increases do.
        self.log_counts = {}
        for e in client.get_recent_logs(args.log_count):
            text = e.get("text", "")
            if e.get("type") == "error" or ERROR_LOG_PATTERN.search(text):
                self.log_counts[text] = e.get("count", 1)

    # ---- polling -------------------------------------------------------
    def lfc_aggregate(self):
        assets = self.client.call("get_gigavoxel_lfc_stats").get("assets", [])
        agg = dict.fromkeys(SUM_KEYS, 0)
        agg.update({"assets": len(assets), "raster_unresolved": 0, "rt_unresolved": 0,
                    "settled": len(assets) > 0})
        for a in assets:
            for k in SUM_KEYS:
                agg[k] += int(a.get(k, 0))
            agg["raster_unresolved"] += len(a.get("raster_unresolved") or [])
            agg["rt_unresolved"] += len(a.get("rt_unresolved") or [])
        for k in ("raster_unresolved", "rt_unresolved", "raster_unresolved_nodes",
                  "rt_unresolved_nodes", "pending_requests", "uploading_nodes",
                  "stale_uploading_nodes"):
            if agg[k]:
                agg["settled"] = False
        return agg

    def record(self, stage, label):
        st = self.client.get_status()
        agg = self.lfc_aggregate()
        cam = st.get("camera", {}).get("position", [0.0, 0.0, 0.0])
        self.writer.writerow({"ts": f"{time.time():.3f}", "stage": stage, "label": label,
                              "frame_index": st.get("frame_index"),
                              "cam_x": cam[0], "cam_y": cam[1], "cam_z": cam[2], **agg})
        self.csv_file.flush()
        self.check_budgets(stage, label, agg)
        self.check_logs()
        return agg

    def check_budgets(self, stage, label, agg):
        for key, limit in [("host_bytes", self.args.host_budget_mb),
                           ("resident_bytes", self.args.device_budget_mb)]:
            if limit is not None and agg[key] > limit * 1024 * 1024:
                msg = f"{stage}/{label}: {key}={agg[key]} exceeds budget {limit} MiB"
                if msg not in self.report["budget_violations"]:
                    self.report["budget_violations"].append(msg)
                self.fail(msg)

    def check_logs(self):
        for e in self.client.get_recent_logs(self.args.log_count):
            text, kind, count = e.get("text", ""), e.get("type", ""), e.get("count", 1)
            if kind != "error" and not ERROR_LOG_PATTERN.search(text):
                continue
            if text in self.log_counts and count <= self.log_counts[text]:
                continue  # already baselined, no new occurrence
            self.log_counts[text] = max(count, self.log_counts.get(text, 0))
            self.report["errors"].append({"type": kind, "count": count, "text": text[:500]})
            self.fail(f"error log: {text[:200]}")

    def fail(self, msg):
        if msg not in self.report["failures"]:
            self.report["failures"].append(msg)

    # ---- motion / frames -------------------------------------------------
    def step(self, n):
        # Suspended rendering paces near display refresh; keep generous slack.
        self.client.step_frames(n, timeout_sec=60.0 + n * 0.15)
        self.frames_stepped += n

    def teleport(self, position):
        self.client.set_camera(position=position, direction=self.args.direction)
        self.last_position = list(position)

    def wait_settled(self, stage, label, budget_frames, strict):
        t0, waited = time.time(), 0
        while waited < budget_frames:
            n = min(self.args.poll_frames, budget_frames - waited)
            self.step(n)
            waited += n
            if self.record(stage, label)["settled"]:
                return {"settled": True, "frames": waited,
                        "wall_sec": round(time.time() - t0, 2),
                        "at_frame": self.client.get_status().get("frame_index")}
        agg = self.record(stage, label)
        result = {"settled": agg["settled"], "frames": waited,
                  "wall_sec": round(time.time() - t0, 2),
                  "at_frame": self.client.get_status().get("frame_index")}
        if strict:
            self.fail(f"{stage}/{label}: not settled after {budget_frames} frames "
                      f"(assets={agg['assets']} unresolved={agg['raster_unresolved']}"
                      f"+{agg['rt_unresolved']} unresolved={agg['raster_unresolved_nodes']}"
                      f"+{agg['rt_unresolved_nodes']} pending={agg['pending_requests']} "
                      f"uploading={agg['uploading_nodes']} stale={agg['stale_uploading_nodes']})")
        return result

    def gate(self, stage, label, position, strict):
        self.teleport(position)
        # Cold-mode waypoint gates get half the cold budget and stay non-fatal
        # (provisional progress is allowed and recorded).
        budget = self.args.settle_frames if strict else max(
            self.args.settle_frames, self.args.cold_converge_frames // 2)
        return self.wait_settled(stage, label, budget, strict)

    def debug_dump(self):
        self.client.console_execute("mc debug dump")
        time.sleep(0.3)
        wanted = ("MacroMC render shell", "streaming host_only=", "gameplay stream_position=")
        return [e.get("text", "") for e in self.client.get_recent_logs(self.args.log_count)
                if any(w in e.get("text", "") for w in wanted)][-3:]

    # ---- stages ----------------------------------------------------------
    def stage_static(self):
        self.record("static_convergence", "t0")
        if self.args.mode == "warm":
            r = self.wait_settled("static_convergence", "origin",
                                  self.args.settle_frames, strict=True)
        else:
            r = self.wait_settled("static_convergence", "origin",
                                  self.args.cold_converge_frames, strict=True)
        self.report["stages"]["static_convergence"] = {"convergence": r,
                                                       "debug": self.debug_dump()}

    def run_plan_stage(self, stage):
        strict = self.args.mode == "warm"
        entries = self.report["stages"].setdefault(stage, {"waypoints": [], "unsettled": 0})
        for st, label, pos, kind in [w for w in build_plan(self.args) if w[0] == stage]:
            if kind == "gate":
                r = self.gate(stage, label, pos, strict)
                entries["waypoints"].append({"label": label, **r})
                entries["unsettled"] += 0 if r["settled"] else 1
            else:
                self.teleport(pos)
                self.step(self.args.hop_frames)
                self.record(stage, label)
        entries["debug"] = self.debug_dump()

    def stage_border_jitter(self):
        center = offset_position(self.args.origin, self.args.border_km * 1000.0,
                                 self.args.border_km * 1000.0)
        for i in range(self.args.jitter_count):
            dx = self.args.jitter_amplitude * (1.0 if i & 1 else -1.0)
            self.teleport([center[0] + dx, center[1], center[2]])
            self.step(self.args.jitter_frames)
            if i % 16 == 0:
                self.record("border_jitter", f"hop{i}")
        r = self.gate("border_jitter", "post_jitter", center, self.args.mode == "warm")
        self.report["stages"]["border_jitter"] = {"hops": self.args.jitter_count,
                                                  "post_settle": r, "debug": self.debug_dump()}

    def stage_near_far(self):
        far = offset_position(self.args.origin, self.args.far_km * 1000.0,
                              self.args.far_km * 1000.0)
        for i in range(self.args.trip_count):
            self.teleport(far)
            self.step(self.args.hop_frames)
            self.record("near_far", f"trip{i}_far")
            self.teleport(self.args.origin)
            self.step(self.args.hop_frames)
            self.record("near_far", f"trip{i}_near")
        r = self.gate("near_far", "post_trips", self.args.origin, self.args.mode == "warm")
        self.report["stages"]["near_far"] = {"trips": self.args.trip_count,
                                             "post_settle": r, "debug": self.debug_dump()}

    def stage_soak(self):
        deadline, i, dumps = time.time() + self.args.soak_seconds, 0, []
        while time.time() < deadline:
            self.step(self.args.poll_frames)
            self.record("soak", f"sample{i}")
            if i % 20 == 0:
                dumps.extend(self.debug_dump())
            i += 1
        r = self.gate("soak", "post_soak", self.last_position, self.args.mode == "warm")
        self.report["stages"]["soak"] = {"seconds": self.args.soak_seconds, "samples": i,
                                         "post_settle": r, "debug": dumps[-3:]}

    def stage_image_sanity(self):
        import numpy as np
        from pymi.image_io import save_channel
        spots = [("origin", list(self.args.origin)), ("current", list(self.last_position))]
        results, skipped = [], []
        for name, pos in spots:
            self.teleport(pos)
            self.step(self.args.image_pre_frames)
            self.record("image_sanity", name)
            out = self.client.render_and_export_current_frame(
                types=self.args.image_channels, pre_frames=0, timeout_sec=180.0)
            skipped.extend(out["meta"].get("skipped_channels", []))
            for ex in out["exports"]:
                info = save_channel(self.out_dir / f"sanity_{name}_{ex['name']}", ex)
                data = ex["data"]
                threshold = 2 if data.dtype == np.uint8 else 1e-4
                stats = {
                    "name": ex["name"], "spot": name, "shape": list(data.shape),
                    "mean": round(float(np.mean(data.astype(np.float64))), 6),
                    "max": float(np.max(data)),
                    "nan_count": int(np.isnan(data).sum())
                    if np.issubdtype(data.dtype, np.floating) else 0,
                    "nonblack_fraction": round(float(
                        np.mean(np.any(data[..., :min(3, data.shape[-1])] > threshold,
                                       axis=-1))), 6),
                    "path": info["path"]}
                results.append(stats)
                if self.args.strict_images and stats["nonblack_fraction"] < 1e-3:
                    self.fail(f"image_sanity/{name}/{ex['name']}: nearly all black "
                              f"(nonblack_fraction={stats['nonblack_fraction']})")
        self.report["stages"]["image_sanity"] = {"images": results, "skipped": skipped}

    # ---- driver ----------------------------------------------------------
    def run(self):
        self.client.set_suspended(True)
        plan_runners = {"teleport_matrix": self.run_plan_stage, "tour": self.run_plan_stage}
        fixed_runners = {"static_convergence": self.stage_static,
                         "border_jitter": self.stage_border_jitter,
                         "near_far": self.stage_near_far, "soak": self.stage_soak,
                         "image_sanity": self.stage_image_sanity}
        for stage in self.args.stage_list:
            print(f"[stage] {stage}", flush=True)
            if stage in plan_runners:
                plan_runners[stage](stage)
            else:
                fixed_runners[stage]()
        budget = self.args.cold_converge_frames if self.args.mode == "cold" \
            else self.args.settle_frames
        self.report["final_settle"] = self.wait_settled(
            "final_settle", "final", budget, strict=True)

    def finish(self):
        self.report["summary"] = {
            "ok": not self.report["failures"],
            "frames_stepped": self.frames_stepped,
            "failures": self.report["failures"],
            "error_log_entries": len(self.report["errors"]),
            "budget_violations": len(self.report["budget_violations"]),
            "finished_utc": datetime.now(timezone.utc).isoformat()}
        self.csv_file.close()
        (self.out_dir / "campaign_report.json").write_text(
            json.dumps(self.report, indent=2), encoding="utf-8")
        print(json.dumps(self.report["summary"], indent=2), flush=True)
        return 0 if self.report["summary"]["ok"] else 1


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        plan = build_plan(args)
        waypoints = [{"stage": s, "label": l, "position": p, "gate": k} for s, l, p, k in plan]
        if "static_convergence" in args.stage_list:
            waypoints.insert(0, {"stage": "static_convergence", "label": "origin",
                                 "position": list(args.origin), "gate": "cold-converge"})
        stage_params = {}
        if "border_jitter" in args.stage_list:
            stage_params["border_jitter"] = {
                "center": offset_position(args.origin, args.border_km * 1000.0,
                                          args.border_km * 1000.0),
                "amplitude_m": args.jitter_amplitude, "hops": args.jitter_count}
        if "near_far" in args.stage_list:
            stage_params["near_far"] = {
                "near": list(args.origin),
                "far": offset_position(args.origin, args.far_km * 1000.0,
                                       args.far_km * 1000.0), "trips": args.trip_count}
        if "soak" in args.stage_list:
            stage_params["soak"] = {"seconds": args.soak_seconds}
        print(json.dumps({"mode": args.mode, "endpoint": args.endpoint,
                          "stages": args.stage_list, "stage_params": stage_params,
                          "waypoints": waypoints}, indent=2))
        return 0

    pymi = import_pymi()
    client, last_exc = None, None
    for _ in range(max(1, args.connect_retries)):
        client = pymi.ViewerClient(args.endpoint, recv_timeout_ms=args.rpc_timeout_ms)
        try:
            client.ping()
            last_exc = None
            break
        except Exception as e:  # noqa: BLE001 - retry any transport failure
            client.close()
            client = None
            last_exc = e
            time.sleep(0.5)
    if client is None:
        print(f"connection failed: {last_exc!r}", file=sys.stderr)
        return 3

    args.out_dir.mkdir(parents=True, exist_ok=True)
    campaign = Campaign(client, args, args.out_dir)
    code = 0
    try:
        campaign.run()
    except KeyboardInterrupt:
        campaign.fail("interrupted")
        code = 130
    except Exception as e:  # noqa: BLE001 - record, then fail the run
        campaign.fail(f"exception: {e!r}")
        code = 1
    finally:
        try:
            client.set_suspended(False)
        except Exception:
            pass
        client.close()
        if code == 0:
            code = campaign.finish()
        else:
            campaign.finish()  # keep 130 for interrupts / 1 for hard exceptions
    return code


if __name__ == "__main__":
    sys.exit(main())
