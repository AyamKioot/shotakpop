#!/usr/bin/env python3
"""
Video Inspection, Timing-Preserving H.264 Transcode, Frame Extraction & Contact Sheet Builder
for Roblox R15 Emote #23 (Person A: woman in horizontal black-white striped shirt, black cap,
sunglasses, #23 pants, striped socks).

Outputs (when run on input/tiktok_ref.mp4):
  - logs/ffprobe_report.json : real resolution, codec, duration, r_frame_rate vs avg_frame_rate,
                               nb_frames, per-frame PTS, VFR analysis (raw + transcoded).
  - input/tiktok_ref_h264.mp4: H.264 yuv420p (no audio) preserving original frame timing.
  - frames/frame_XXXXXX.jpg  : all extracted frames in the inspection window (~10s-end).
  - frames/frames_manifest.json : frame index <-> exact PTS timestamp mapping.
  - analysis/contact_sheet_start.jpg    : dense frame-by-frame sheet around ~11.0-14.5s
  - analysis/contact_sheet_end.jpg      : dense frame-by-frame sheet around ~18.0-end
  - analysis/contact_sheet_overview.jpg : overview sheet across the full inspection window
  - analysis/motion_energy.json         : per-frame motion energy aid for boundary verification
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def parse_frac(rate_str: str | None) -> float:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        d = float(den)
        return float(num) / d if d != 0 else 0.0
    return float(rate_str)


def probe_video(video_path: str) -> dict[str, Any]:
    """Run ffprobe to capture stream metadata, format metadata, and exact per-frame PTS."""
    cmd_meta = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", "-select_streams", "v:0",
        video_path,
    ]
    meta_out = subprocess.check_output(cmd_meta, text=True)
    meta = json.loads(meta_out)
    streams = meta.get("streams", [])
    if not streams:
        raise RuntimeError(f"No video stream found in {video_path}")
    vs = streams[0]
    fmt = meta.get("format", {})

    # Extract per-frame timestamps cleanly via show_entries
    cmd_frames = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-select_streams", "v:0",
        "-show_entries", "frame=pts_time,best_effort_timestamp_time,pkt_duration_time,duration_time,pict_type,key_frame",
        video_path,
    ]
    fr_out = subprocess.check_output(cmd_frames, text=True)
    fr_data = json.loads(fr_out).get("frames", [])

    pts_list: list[float] = []
    dur_list: list[float] = []
    keyframe_count = 0
    for idx, f in enumerate(fr_data):
        t_raw = f.get("best_effort_timestamp_time") or f.get("pts_time")
        d_raw = f.get("duration_time") or f.get("pkt_duration_time")
        if t_raw is not None:
            pts_list.append(float(t_raw))
        else:
            # Fallback only if timestamp missing on container
            fallback_fps = parse_frac(vs.get("avg_frame_rate")) or parse_frac(vs.get("r_frame_rate")) or 30.0
            pts_list.append(idx / fallback_fps)
        if d_raw is not None:
            dur_list.append(float(d_raw))
        if int(f.get("key_frame", 0)) == 1:
            keyframe_count += 1

    # Normalize PTS to start at 0 if stream has non-zero start_time, while recording raw offset
    pts_offset = pts_list[0] if pts_list else 0.0
    pts_rel = [round(p - pts_offset, 6) for p in pts_list]

    dts = np.diff(pts_rel) if len(pts_rel) >= 2 else np.array([], dtype=np.float64)
    pos_dts = dts[dts > 0] if len(dts) > 0 else np.array([], dtype=np.float64)

    r_fps = parse_frac(vs.get("r_frame_rate"))
    avg_fps = parse_frac(vs.get("avg_frame_rate"))
    real_fps_from_pts = float(1.0 / np.mean(pos_dts)) if len(pos_dts) > 0 else avg_fps

    dt_stats: dict[str, Any] = {}
    is_vfr = False
    if len(pos_dts) > 0:
        dt_mean = float(np.mean(pos_dts))
        dt_std = float(np.std(pos_dts))
        dt_min = float(np.min(pos_dts))
        dt_max = float(np.max(pos_dts))
        dt_p5 = float(np.percentile(pos_dts, 5))
        dt_p95 = float(np.percentile(pos_dts, 95))
        dt_stats = {
            "mean_sec": round(dt_mean, 6),
            "std_sec": round(dt_std, 6),
            "min_sec": round(dt_min, 6),
            "max_sec": round(dt_max, 6),
            "p5_sec": round(dt_p5, 6),
            "p95_sec": round(dt_p95, 6),
            "non_monotonic_count": int(np.sum(dts <= 0)),
        }
        if (abs(r_fps - avg_fps) > 0.15 and r_fps > 0 and avg_fps > 0) or (dt_std > 0.0025) or ((dt_max - dt_min) > 0.010):
            is_vfr = True

    rotation = 0
    for sd in vs.get("side_data_list", []):
        if "rotation" in sd:
            rotation = int(sd["rotation"])
    if "tags" in vs and "rotate" in vs["tags"]:
        try:
            rotation = int(vs["tags"]["rotate"])
        except ValueError:
            pass

    width = int(vs.get("width", 0))
    height = int(vs.get("height", 0))
    display_w, display_h = (height, width) if abs(rotation) in (90, 270) else (width, height)

    stream_dur = float(vs["duration"]) if vs.get("duration") not in (None, "N/A") else None
    format_dur = float(fmt["duration"]) if fmt.get("duration") not in (None, "N/A") else None
    pts_dur = float(pts_rel[-1] + (dur_list[-1] if dur_list else (1.0 / max(real_fps_from_pts, 1.0)))) if pts_rel else 0.0

    return {
        "file_path": os.path.abspath(video_path),
        "file_size_bytes": os.path.getsize(video_path),
        "codec_name": vs.get("codec_name"),
        "pix_fmt": vs.get("pix_fmt"),
        "coded_resolution": [width, height],
        "display_resolution": [display_w, display_h],
        "rotation_deg": rotation,
        "r_frame_rate_raw": vs.get("r_frame_rate"),
        "avg_frame_rate_raw": vs.get("avg_frame_rate"),
        "r_frame_rate": round(r_fps, 4),
        "avg_frame_rate": round(avg_fps, 4),
        "effective_fps_from_pts": round(real_fps_from_pts, 4),
        "nb_frames_header": int(vs["nb_frames"]) if str(vs.get("nb_frames", "")).isdigit() else None,
        "nb_frames_decoded": len(pts_rel),
        "keyframe_count": keyframe_count,
        "stream_duration_sec": round(stream_dur, 4) if stream_dur is not None else None,
        "format_duration_sec": round(format_dur, 4) if format_dur is not None else None,
        "pts_duration_sec": round(pts_dur, 4),
        "pts_start_offset_sec": round(pts_offset, 6),
        "is_vfr": is_vfr,
        "frame_dt_stats": dt_stats,
        "frame_pts_sec": pts_rel,
    }


def transcode_h264_preserve_timing(src_path: str, dst_path: str, crf: int = 18) -> None:
    """
    Transcode input video to clean upright H.264 yuv420p (no audio) while preserving
    exact per-frame timing (-fps_mode passthrough) so no frames are dropped or duplicated.
    """
    Path(dst_path).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", src_path,
        "-an",
        "-fps_mode", "passthrough",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        dst_path,
    ]
    subprocess.run(cmd, check=True)


def build_contact_sheet(
    items: list[tuple[int, float, np.ndarray]],
    out_path: str,
    cols: int = 6,
    tile_w: int = 240,
    title: str = "",
) -> dict[str, Any]:
    """Render a clearly labeled contact sheet with frame index & exact timestamp on each tile."""
    if not items:
        return {"path": out_path, "tiles": 0}
    h0, w0 = items[0][2].shape[:2]
    img_h = max(32, int(round(tile_w * (h0 / max(w0, 1)))))
    label_h = 24
    tile_h = img_h + label_h
    rows = math.ceil(len(items) / cols)
    header_h = 44 if title else 0
    pad = 4

    canvas_w = cols * (tile_w + pad) + pad
    canvas_h = header_h + rows * (tile_h + pad) + pad
    canvas = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)

    if title:
        cv2.putText(
            canvas, title, (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 240, 250), 2, cv2.LINE_AA,
        )

    for idx, (fidx, t_sec, img) in enumerate(items):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (tile_w + pad)
        y0 = header_h + pad + r * (tile_h + pad)
        tile_img = cv2.resize(img, (tile_w, img_h), interpolation=cv2.INTER_AREA)

        # Dedicated label banner above the tile (never covers frame content or HUD)
        cv2.rectangle(canvas, (x0, y0), (x0 + tile_w, y0 + label_h), (12, 14, 20), -1)
        label = f"f{fidx:04d} | {t_sec:06.3f}s"
        cv2.putText(
            canvas, label, (x0 + 6, y0 + 17),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 255, 170), 1, cv2.LINE_AA,
        )
        canvas[y0 + label_h:y0 + tile_h, x0:x0 + tile_w] = tile_img

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out_path, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return {
        "path": os.path.abspath(out_path),
        "tiles": len(items),
        "grid": [rows, cols],
        "resolution": [canvas_w, canvas_h],
        "first_frame": items[0][0],
        "last_frame": items[-1][0],
        "first_t": round(items[0][1], 4),
        "last_t": round(items[-1][1], 4),
    }


def extract_and_build_sheets(
    video_path: str,
    pts_list: list[float],
    frames_dir: str,
    analysis_dir: str,
    extract_start_sec: float = 10.0,
    extract_end_sec: float = -1.0,
    start_sheet_range: tuple[float, float] = (11.0, 14.5),
    end_sheet_range: tuple[float, float] = (18.0, -1.0),
    sheet_stride: int = 2,
    overview_step_sec: float = 0.25,
) -> dict[str, Any]:
    """Extract all frames in [extract_start_sec, extract_end_sec] and build labeled contact sheets."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps_fallback = cap.get(cv2.CAP_PROP_FPS) or 30.0
    Path(frames_dir).mkdir(parents=True, exist_ok=True)
    Path(analysis_dir).mkdir(parents=True, exist_ok=True)

    duration = pts_list[-1] if pts_list else 0.0
    eff_end = duration + 1.0 if extract_end_sec < 0 else extract_end_sec
    end_sheet_hi = duration + 1.0 if end_sheet_range[1] < 0 else end_sheet_range[1]

    # Auto-adjust window if clip is shorter than extract_start_sec (e.g. smoke test clips)
    if duration > 0 and extract_start_sec >= duration:
        extract_start_sec = 0.0
        start_sheet_range = (0.0, min(duration, 3.0))
        end_sheet_range = (max(0.0, duration - 2.0), duration + 1.0)
        end_sheet_hi = duration + 1.0

    manifest: list[dict[str, Any]] = []
    energy_records: list[dict[str, Any]] = []
    start_tiles: list[tuple[int, float, np.ndarray]] = []
    end_tiles: list[tuple[int, float, np.ndarray]] = []
    overview_tiles: list[tuple[int, float, np.ndarray]] = []

    prev_small_gray = None
    last_overview_t = -1e9
    fidx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t_sec = pts_list[fidx] if fidx < len(pts_list) else (fidx / fps_fallback)

        if extract_start_sec <= t_sec <= eff_end:
            fname = f"frame_{fidx:06d}.jpg"
            fpath = os.path.join(frames_dir, fname)
            cv2.imwrite(fpath, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            manifest.append({
                "frame_idx": fidx,
                "pts_sec": round(t_sec, 6),
                "file": fname,
            })

            # Frame-to-frame motion energy aid
            small_gray = cv2.cvtColor(
                cv2.resize(frame, (180, max(32, int(round(180 * frame.shape[0] / max(frame.shape[1], 1))))), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY,
            )
            if prev_small_gray is not None:
                diff_val = float(np.mean(np.abs(small_gray.astype(np.float32) - prev_small_gray.astype(np.float32))))
            else:
                diff_val = 0.0
            prev_small_gray = small_gray
            energy_records.append({
                "frame_idx": fidx,
                "pts_sec": round(t_sec, 4),
                "mean_abs_diff": round(diff_val, 3),
            })

            if start_sheet_range[0] <= t_sec <= start_sheet_range[1]:
                if (len(manifest) - 1) % max(1, sheet_stride) == 0:
                    start_tiles.append((fidx, t_sec, frame.copy()))

            if end_sheet_range[0] <= t_sec <= end_sheet_hi:
                if (len(manifest) - 1) % max(1, sheet_stride) == 0:
                    end_tiles.append((fidx, t_sec, frame.copy()))

            if t_sec - last_overview_t >= overview_step_sec - 1e-4:
                overview_tiles.append((fidx, t_sec, frame.copy()))
                last_overview_t = t_sec

        fidx += 1
    cap.release()

    manifest_path = os.path.join(frames_dir, "frames_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({
            "source_video": os.path.abspath(video_path),
            "total_video_frames": fidx,
            "extract_start_sec": extract_start_sec,
            "extract_end_sec": eff_end,
            "extracted_count": len(manifest),
            "frames": manifest,
        }, f, indent=2)

    energy_path = os.path.join(analysis_dir, "motion_energy.json")
    with open(energy_path, "w", encoding="utf-8") as f:
        json.dump(energy_records, f, indent=2)

    sheets = {
        "start_sheet": build_contact_sheet(
            start_tiles,
            os.path.join(analysis_dir, "contact_sheet_start.jpg"),
            cols=6, tile_w=240,
            title=f"Start Boundary Inspection ({start_sheet_range[0]:.2f}s - {start_sheet_range[1]:.2f}s, stride={sheet_stride})",
        ),
        "end_sheet": build_contact_sheet(
            end_tiles,
            os.path.join(analysis_dir, "contact_sheet_end.jpg"),
            cols=6, tile_w=240,
            title=f"End Boundary Inspection ({end_sheet_range[0]:.2f}s - end, stride={sheet_stride})",
        ),
        "overview_sheet": build_contact_sheet(
            overview_tiles,
            os.path.join(analysis_dir, "contact_sheet_overview.jpg"),
            cols=6, tile_w=220,
            title=f"Choreography Overview ({extract_start_sec:.2f}s - end, step={overview_step_sec:.2f}s)",
        ),
    }
    return {
        "total_video_frames": fidx,
        "extracted_count": len(manifest),
        "manifest_path": os.path.abspath(manifest_path),
        "motion_energy_path": os.path.abspath(energy_path),
        "sheets": sheets,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze TikTok reference video, transcode H.264 preserving timing, and build contact sheets.")
    p.add_argument("--input", required=True, help="Input MP4 path (e.g. input/tiktok_ref.mp4)")
    p.add_argument("--h264-out", default="/home/antigravity/r15_emote23_project/input/tiktok_ref_h264.mp4")
    p.add_argument("--probe-out", default="/home/antigravity/r15_emote23_project/logs/ffprobe_report.json")
    p.add_argument("--frames-dir", default="/home/antigravity/r15_emote23_project/frames")
    p.add_argument("--analysis-dir", default="/home/antigravity/r15_emote23_project/analysis")
    p.add_argument("--extract-start", type=float, default=10.0)
    p.add_argument("--extract-end", type=float, default=-1.0)
    p.add_argument("--start-sheet-min", type=float, default=11.0)
    p.add_argument("--start-sheet-max", type=float, default=14.5)
    p.add_argument("--end-sheet-min", type=float, default=18.0)
    p.add_argument("--end-sheet-max", type=float, default=-1.0)
    p.add_argument("--sheet-stride", type=int, default=2, help="Frame stride for start/end boundary sheets (1=every frame)")
    p.add_argument("--overview-step", type=float, default=0.25)
    p.add_argument("--skip-transcode", action="store_true")
    p.add_argument("--skip-extract", action="store_true")
    args = p.parse_args()

    if not os.path.isfile(args.input):
        raise FileNotFoundError(f"Input video not found: {args.input}")

    print(f"[1/3] Probing source video: {args.input}")
    src_probe = probe_video(args.input)

    work_video = args.input
    h264_probe = None
    if not args.skip_transcode:
        print(f"[2/3] Transcoding timing-preserving H.264 -> {args.h264_out}")
        transcode_h264_preserve_timing(args.input, args.h264_out)
        h264_probe = probe_video(args.h264_out)
        work_video = args.h264_out

    active_probe = h264_probe or src_probe

    extract_summary = None
    if not args.skip_extract:
        print(f"[3/3] Extracting frames ({args.extract_start}s -> end) & building contact sheets...")
        extract_summary = extract_and_build_sheets(
            work_video,
            active_probe["frame_pts_sec"],
            args.frames_dir,
            args.analysis_dir,
            extract_start_sec=args.extract_start,
            extract_end_sec=args.extract_end,
            start_sheet_range=(args.start_sheet_min, args.start_sheet_max),
            end_sheet_range=(args.end_sheet_min, args.end_sheet_max),
            sheet_stride=args.sheet_stride,
            overview_step_sec=args.overview_step,
        )

    report = {
        "source_probe": src_probe,
        "h264_probe": h264_probe,
        "timing_preserved_check": (
            {
                "frame_count_match": src_probe["nb_frames_decoded"] == h264_probe["nb_frames_decoded"],
                "max_pts_diff_sec": round(
                    float(
                        np.max(
                            np.abs(
                                np.array(src_probe["frame_pts_sec"]) - np.array(h264_probe["frame_pts_sec"])
                            )
                        )
                    ),
                    6,
                )
                if h264_probe and len(src_probe["frame_pts_sec"]) == len(h264_probe["frame_pts_sec"]) and len(src_probe["frame_pts_sec"]) > 0
                else None,
            }
            if h264_probe
            else None
        ),
        "extraction": extract_summary,
    }

    Path(args.probe_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.probe_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Print compact summary (without dumping full pts array)
    compact = {
        "source_resolution": src_probe["display_resolution"],
        "codec": src_probe["codec_name"],
        "r_frame_rate": src_probe["r_frame_rate"],
        "avg_frame_rate": src_probe["avg_frame_rate"],
        "effective_fps_from_pts": src_probe["effective_fps_from_pts"],
        "nb_frames_decoded": src_probe["nb_frames_decoded"],
        "pts_duration_sec": src_probe["pts_duration_sec"],
        "is_vfr": src_probe["is_vfr"],
        "frame_dt_stats": src_probe["frame_dt_stats"],
        "timing_preserved_check": report["timing_preserved_check"],
        "extraction": extract_summary,
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
