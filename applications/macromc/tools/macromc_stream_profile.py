"""
MacroMC streaming load profiler (pymi client, no raw sockets).

Launches MacroMC (or attaches to a running one with --attach), polls
get_streaming_stats every --interval seconds until the stream is --duration
seconds old, then prints one JSON document on stdout. Diagnostics go to stderr.
Raw samples are written to <out-dir>/samples.csv.

All times are milliseconds of the app's own stream_age_ms, which starts at the
first streaming tick after the macro terrain is published ("world entry").

  full_ms   first sample where the counter equals its final value
  p95_ms    first sample where the counter reaches 95% of its final value

The final value is the last sample, so the camera has to stay still for the
whole run. peak_chunks_per_s is the largest one-second delta of
chunks_ready_total.

Usage:
  python macromc_stream_profile.py --out-dir runs/base1
  python macromc_stream_profile.py --out-dir runs/base1 --duration 30 \
      --export-dir runs/base1/png        # also export backbuffer at 1 s, 5 s, end
  python macromc_stream_profile.py --attach --duration 10 --no-quit

Exit codes: 0 ok, 2 usage, 3 the app never became reachable or never entered
the world, 4 an RPC failed, 130 interrupted. Requires pyzmq and numpy (pymi);
Pillow for --export-dir.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

UINT64_MAX = 2**64 - 1
GAMEPLAY_KEYS = [
    "tick_index", "stream_age_ms", "chunks_ready_total", "registry_entries", "envelope",
    "pending_unloads", "dirty", "mesh_requests", "meshes_in_flight", "pending_uploads",
    "pending_removals", "lfc_cached", "lfc_jobs", "lfc_queue", "lfc_deferred", "lfc_chunks_generated",
    "lfc_pending_commands", "lfc_exact_hits",
    "lfc_exact_misses", "lfc_lod_hits", "lfc_generated_nodes",
]
RENDER_KEYS = [
    "deferred_uploads", "host_only_chunks", "uploading_chunks", "resident_chunks",
    "evicting_chunks", "resident_vc_chunks", "resident_tfc_chunks", "uploads_started",
    "uploads_published", "lfc_registered_nodes", "lfc_host_nodes", "lfc_uploading_nodes",
    "lfc_resident_nodes", "lfc_raster_nodes", "lfc_rt_nodes", "lfc_raster_unresolved_nodes",
    "lfc_rt_unresolved_nodes", "lfc_pending_requests",
]


def import_pymi():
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


def save_channel(path: Path, exported: dict):
    from pymi.image_io import save_channel as _save_channel
    return _save_channel(path, exported)


def parse_args(argv=None):
    default_exe = (Path(__file__).resolve().parents[3] / "cmake-build-relwithdebinfo"
                   / "applications" / "macromc" / "src" / "macromc_app.exe")
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--endpoint", default=os.environ.get("PYMI_ENDPOINT", "tcp://127.0.0.1:25958"))
    p.add_argument("--exe", default=str(default_exe), help="macromc_app.exe to launch")
    p.add_argument("--attach", action="store_true", help="connect to a running instance")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--duration", type=float, default=20.0, help="stream age to stop at (s)")
    p.add_argument("--interval", type=float, default=0.05)
    p.add_argument("--startup-timeout", type=float, default=120.0)
    p.add_argument("--no-quit", action="store_true")
    p.add_argument("--export-dir", default=None,
                   help="export backbuffer PNGs at stream ages 1 s, 5 s and the end")
    p.add_argument("--export-ages", default="1,5",
                   help="comma separated stream ages (s) for extra exports")
    p.add_argument("--profiler-dump", action="store_true",
                   help="run 'mc profiler dump' at the end and save it to profiler.log")
    return p.parse_args(argv)


def flatten(reply: dict) -> dict:
    gameplay = reply.get("gameplay", {})
    render = reply.get("render") or {}
    row = {k: gameplay.get(k) for k in GAMEPLAY_KEYS}
    row.update({k: render.get(k) for k in RENDER_KEYS})
    return row


def reach_times(rows: list, key: str) -> dict:
    """Full and p95 reach times of a counter, in stream age ms.

    "Full" is the first sample of the trailing run that already holds the final
    value, so a counter that dips once after first reaching it reports the end
    of its last change rather than its first touch.
    """
    valid = [r for r in rows if r.get("stream_age_ms") not in (None, UINT64_MAX)
             and r.get(key) is not None]
    if not valid:
        return {"final": None, "full_ms": None, "p95_ms": None}
    final = valid[-1][key]
    stable = len(valid) - 1
    while stable > 0 and valid[stable - 1][key] == final:
        stable -= 1
    p95 = next((r["stream_age_ms"] for r in valid if r[key] >= final * 0.95), None)
    return {"final": final, "full_ms": valid[stable]["stream_age_ms"], "p95_ms": p95}


def peak_rate(rows: list, key: str, window_ms: int = 1000) -> float:
    """Largest delta of a counter over any one-second window of stream age."""
    valid = [r for r in rows if r.get("stream_age_ms") not in (None, UINT64_MAX)
             and r.get(key) is not None]
    best, start = 0.0, 0
    for end in range(len(valid)):
        while valid[end]["stream_age_ms"] - valid[start]["stream_age_ms"] > window_ms:
            start += 1
        span = valid[end]["stream_age_ms"] - valid[start]["stream_age_ms"]
        if span > 0:
            best = max(best, (valid[end][key] - valid[start][key]) * 1000.0 / span)
    return round(best, 1)


def rate_over(rows: list, key: str, window_ms: int = 1000):
    """Smallest and largest per-second delta of a counter over one-second windows."""
    valid = [r for r in rows if r.get("stream_age_ms") not in (None, UINT64_MAX)
             and r.get(key) is not None]
    if len(valid) < 2:
        return None, None
    worst = best = None
    start = 0
    for end in range(len(valid)):
        while valid[end]["stream_age_ms"] - valid[start]["stream_age_ms"] > window_ms:
            start += 1
        span = valid[end]["stream_age_ms"] - valid[start]["stream_age_ms"]
        if span >= window_ms * 0.5:
            rate = (valid[end][key] - valid[start][key]) * 1000.0 / span
            worst = rate if worst is None else min(worst, rate)
            best = rate if best is None else max(best, rate)
    return (round(worst, 1) if worst is not None else None,
            round(best, 1) if best is not None else None)


def profiler_dump(client, out_dir: Path):
    """Runs 'mc profiler dump' and stores the metric lines it logged."""
    before = {entry.get("text", "") for entry in client.get_recent_logs(2000)}
    client.console_execute("mc profiler dump")
    time.sleep(1.0)
    lines = []
    for entry in client.get_recent_logs(4000):
        text = entry.get("text", "")
        if text not in before and ("[T] " in text or "[C] " in text or "[G] " in text):
            lines.append(text)
    lines.reverse()
    (out_dir / "profiler.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def min_frame_rate(rows: list, window_ms: int = 1000) -> float:
    valid = [r for r in rows if r.get("stream_age_ms") not in (None, UINT64_MAX)
             and r.get("frame_index") is not None]
    worst, start = None, 0
    for end in range(len(valid)):
        while valid[end]["stream_age_ms"] - valid[start]["stream_age_ms"] > window_ms:
            start += 1
        span = valid[end]["stream_age_ms"] - valid[start]["stream_age_ms"]
        if span >= window_ms * 0.5:
            rate = (valid[end]["frame_index"] - valid[start]["frame_index"]) * 1000.0 / span
            worst = rate if worst is None else min(worst, rate)
    return round(worst, 1) if worst is not None else None


def export_backbuffer(client, out_dir: Path, name: str) -> list:
    out_dir.mkdir(parents=True, exist_ok=True)
    result = client.render_and_export_current_frame(types=["backbuffer"], pre_frames=0,
                                                     timeout_sec=60.0)
    for exported in result["exports"]:
        save_channel(out_dir / f"{name}.{exported['name']}", exported)
    return result["meta"].get("skipped_channels", [])


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pymi = import_pymi()

    process = None
    launch_wall = None
    if not args.attach:
        log = open(out_dir / "app.log", "w", encoding="utf-8", errors="replace")
        launch_wall = time.time()
        process = subprocess.Popen([str(Path(args.exe).resolve())],
                                   cwd=str(Path(args.exe).resolve().parent),
                                   stdout=log, stderr=subprocess.STDOUT)

    deadline = time.time() + args.startup_timeout
    client = None
    while time.time() < deadline:
        try:
            candidate = pymi.ViewerClient(args.endpoint, recv_timeout_ms=800)
            candidate.ping()
            client = candidate
            break
        except Exception:
            try:
                candidate.close()
            except Exception:
                pass
            if process is not None and process.poll() is not None:
                print(f"app exited with code {process.returncode} before the RPC came up",
                      file=sys.stderr)
                return 3
            time.sleep(0.25)
    if client is None:
        print("app never became reachable", file=sys.stderr)
        if process is not None and not args.no_quit:
            process.kill()
        return 3
    rpc_wall = time.time()
    print(f"RPC reachable after {rpc_wall - launch_wall:.2f}s" if launch_wall else "attached",
          file=sys.stderr)

    fields = ["wall"] + GAMEPLAY_KEYS + RENDER_KEYS + ["frame_index"]
    rows = []
    exports = []
    failure = None
    export_dir = args.export_dir
    pending_ages = sorted(float(a) for a in args.export_ages.split(",") if a.strip())
    entered = False

    def capture(name: str, age_s: float):
        nonlocal export_dir
        try:
            skipped = export_backbuffer(client, Path(export_dir), name)
            exports.append({"age_s": age_s, "skipped": skipped})
        except Exception as error:
            print(f"export {name} failed, no further exports: {error}", file=sys.stderr)
            export_dir = None

    try:
        sample_file = open(out_dir / "samples.csv", "w", newline="", encoding="utf-8")
        with sample_file:
            writer = csv.DictWriter(sample_file, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            while True:
                try:
                    reply = client.call("get_streaming_stats", timeout_sec=5.0)
                    status = client.get_status()
                except Exception as error:
                    if process is not None and process.poll() is not None:
                        failure = f"app exited early with code {process.returncode}: {error}"
                    else:
                        failure = f"poll failed: {error}"
                    break
                row = flatten(reply)
                row["frame_index"] = status.get("frame_index")
                row["wall"] = round(time.time(), 4)
                age = row.get("stream_age_ms")
                if age is None or age == UINT64_MAX:
                    age = None
                else:
                    entered = True
                writer.writerow(row)
                sample_file.flush()
                rows.append(row)
                if age is None:
                    if time.time() > deadline:
                        failure = "the world was never entered"
                        break
                    time.sleep(args.interval)
                    continue
                if export_dir:
                    while pending_ages and age >= pending_ages[0] * 1000.0:
                        at = pending_ages.pop(0)
                        capture(f"age_{at:g}s", at)
                if age >= args.duration * 1000.0:
                    break
                time.sleep(args.interval)
    except KeyboardInterrupt:
        failure = "interrupted"
    if failure is None and export_dir and rows and rows[-1].get("stream_age_ms") not in (None, UINT64_MAX):
        capture("age_end", round(rows[-1]["stream_age_ms"] / 1000.0, 2))

    summary = {"samples": len(rows), "exports": exports,
               "launch_to_rpc_s": round(rpc_wall - launch_wall, 2) if launch_wall else None,
               "rpc_to_world_entry_s": None}
    if entered:
        first = next(r for r in rows if r["stream_age_ms"] != UINT64_MAX)
        summary["rpc_to_world_entry_s"] = round(max(0.0, first["wall"] - rpc_wall
                                                    - first["stream_age_ms"] / 1000.0), 2)
        for key in ("resident_vc_chunks", "resident_tfc_chunks", "registry_entries",
                    "meshes_in_flight", "pending_uploads"):
            summary[key] = reach_times(rows, key)
        summary["peak_chunks_per_s"] = peak_rate(rows, "chunks_ready_total")
        summary["mean_chunks_per_s"] = round(
            (rows[-1]["chunks_ready_total"] - first["chunks_ready_total"])
            / max(0.001, (rows[-1]["stream_age_ms"] - first["stream_age_ms"]) / 1000.0), 1)
        summary["min_frame_rate"] = min_frame_rate(rows)
        summary["min_tick_rate"], summary["max_tick_rate"] = rate_over(rows, "tick_index")
        summary["lod_chunk_rate"] = dict(zip(("min", "max"),
                                             rate_over(rows, "lfc_chunks_generated")))
        summary["last"] = rows[-1]
    summary["failure"] = failure
    if failure is None and args.profiler_dump:
        try:
            summary["profiler_lines"] = profiler_dump(client, out_dir)
        except Exception as error:
            print(f"profiler dump failed: {error}", file=sys.stderr)

    if process is not None or not args.no_quit:
        try:
            client.console_execute("mc quit")
        except Exception as error:
            print(f"quit request failed: {error}", file=sys.stderr)
    if process is not None:
        try:
            process.wait(timeout=180.0)
            summary["app_exit_code"] = process.returncode
        except subprocess.TimeoutExpired:
            print("app did not exit within 180s; killing", file=sys.stderr)
            process.kill()
            summary["app_exit_code"] = "killed"
    print(json.dumps(summary))
    return {"interrupted": 130}.get(failure, 4) if failure else 0


if __name__ == "__main__":
    sys.exit(main())
