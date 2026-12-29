#!/usr/bin/env python3
"""
Emote #23 Preview Data Exporter (Headless Blender 4.0.2).

Extracts exact evaluated 3D world-space bone transforms (Y-up head, tail, local X-axis)
for all 16 Roblox R15 bones at every frame directly from an exported FBX file using
TRUE_R15_LENGTHS (fixing Blender's FBX leaf-bone tail-length quirk), and merges rich
per-frame motion/jump/foot-state/confidence/2D-reference metadata from motion_data.json.

Can be invoked EITHER:
  1. Directly with python3 (automatically re-execs /usr/bin/blender headless with
     PYENV_* env vars stripped), OR
  2. Inside Blender: blender --background --python scripts/export_preview_data23.py -- ...
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Append Debian system dist-packages so Blender's bundled Python can find system numpy/etc.
if "/usr/lib/python3/dist-packages" not in sys.path and os.path.isdir("/usr/lib/python3/dist-packages"):
    sys.path.append("/usr/lib/python3/dist-packages")


def _reexec_in_blender() -> None:
    """Re-launch this script under headless Blender with PYENV_* env vars stripped."""
    blender_bin = "/usr/bin/blender" if os.path.isfile("/usr/bin/blender") else shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("Blender binary not found at /usr/bin/blender or on PATH.")

    clean_env = {k: v for k, v in os.environ.items() if not k.startswith("PYENV")}
    # Also ensure pyenv shims do not shadow system python inside child processes
    if "PATH" in clean_env:
        clean_env["PATH"] = ":".join(
            p for p in clean_env["PATH"].split(":") if ".pyenv" not in p and "/opt/pyenv" not in p
        )

    cmd = [
        blender_bin,
        "--background",
        "--python-exit-code", "1",
        "--python", os.path.abspath(__file__),
        "--",
        *sys.argv[1:],
    ]
    res = subprocess.run(cmd, env=clean_env)
    sys.exit(res.returncode)


try:
    import bpy  # type: ignore
    from mathutils import Vector  # type: ignore
    IN_BLENDER = True
except ImportError:
    bpy = None
    Vector = None
    IN_BLENDER = False


# Box sizes stored in bone-local [size_along_axX, size_along_axZ, size_along_axY] order
# so renderers unpacking (sx, sz, sy) = box["size"] align sy with head->tail (axY),
# sx with bone width (axX), and sz with bone depth/thickness (axZ).
# NOTE: LeftFoot/RightFoot bones run heel->toe along axY (0.23m) with vertical thickness
# along axZ (0.08m, matching FOOT_SOLE_OFFSET = 0.04m).
BOX_SPECS: dict[str, dict] = {
    "LowerTorso":    {"size": [0.38, 0.21, 0.18], "color": "#262c3a"},
    "UpperTorso":    {"size": [0.42, 0.23, 0.35], "color": "#2e7ae0"},
    "Head":          {"size": [0.24, 0.24, 0.24], "color": "#f2cc85"},
    "LeftUpperArm":  {"size": [0.15, 0.15, 0.27], "color": "#2e7ae0"},
    "LeftLowerArm":  {"size": [0.13, 0.13, 0.25], "color": "#f2cc85"},
    "LeftHand":      {"size": [0.12, 0.12, 0.11], "color": "#f2cc85"},
    "RightUpperArm": {"size": [0.15, 0.15, 0.27], "color": "#2e7ae0"},
    "RightLowerArm": {"size": [0.13, 0.13, 0.25], "color": "#f2cc85"},
    "RightHand":     {"size": [0.12, 0.12, 0.11], "color": "#f2cc85"},
    "LeftUpperLeg":  {"size": [0.17, 0.17, 0.43], "color": "#262c3a"},
    "LeftLowerLeg":  {"size": [0.15, 0.15, 0.44], "color": "#262c3a"},
    "LeftFoot":      {"size": [0.15, 0.08, 0.23], "color": "#474d5c"},
    "RightUpperLeg": {"size": [0.17, 0.17, 0.43], "color": "#262c3a"},
    "RightLowerLeg": {"size": [0.15, 0.15, 0.44], "color": "#262c3a"},
    "RightFoot":     {"size": [0.15, 0.08, 0.23], "color": "#474d5c"},
}

BONE_ORDER: list[str] = [
    "HumanoidRootPart", "LowerTorso", "UpperTorso", "Head",
    "LeftUpperArm", "LeftLowerArm", "LeftHand",
    "RightUpperArm", "RightLowerArm", "RightHand",
    "LeftUpperLeg", "LeftLowerLeg", "LeftFoot",
    "RightUpperLeg", "RightLowerLeg", "RightFoot",
]

# True Roblox R15 bone lengths (FBX stores head+rotation for leaf bones, causing Blender
# to assign a ~0.48 synthetic tail length on import if not corrected here).
TRUE_R15_LENGTHS: dict[str, float] = {
    "HumanoidRootPart": 0.14,
    "LowerTorso": 0.18,
    "UpperTorso": 0.36,
    "Head": 0.26,
    "LeftUpperArm": 0.28,
    "LeftLowerArm": 0.26,
    "LeftHand": 0.12,
    "RightUpperArm": 0.28,
    "RightLowerArm": 0.26,
    "RightHand": 0.12,
    "LeftUpperLeg": 0.44,
    "LeftLowerLeg": 0.46,
    "LeftFoot": 0.16,
    "RightUpperLeg": 0.44,
    "RightLowerLeg": 0.46,
    "RightFoot": 0.16,
}

FOOT_SOLE_OFFSET = 0.04  # Matches R15 Foot box half-thickness (0.08 / 2)

# Indices 0..12 stay identical to legacy REF_LM_IDX for backwards compatibility;
# indices 13..16 add heels & toes (29..32) for jump/foot-contact 2D visualization.
REF_LM_IDX: list[int] = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
UPPER_BODY_IDX: tuple[int, ...] = (0, 11, 12, 13, 14, 15, 16)
LOWER_BODY_IDX: tuple[int, ...] = (23, 24, 25, 26, 27, 28, 29, 30, 31, 32)

VALID_PHASES: set[str] = {
    "grounded", "preparation", "takeoff", "ascent",
    "apex", "descent", "landing", "recovery",
}
VALID_FOOT_STATES: set[str] = {"planted", "stepping", "airborne"}


def _norm_phase(val: object) -> str:
    s = str(val or "grounded").strip().lower()
    if s in VALID_PHASES:
        return s
    aliases = {
        "ground": "grounded",
        "stance": "grounded",
        "prep": "preparation",
        "crouch": "preparation",
        "jump": "ascent",
        "air": "ascent",
        "airborne": "ascent",
        "peak": "apex",
        "fall": "descent",
        "land": "landing",
        "recover": "recovery",
    }
    return aliases.get(s, "grounded")


def _norm_foot_state(val: object, planted_fallback: bool | None = None) -> str:
    if isinstance(val, str):
        s = val.strip().lower()
        if s in VALID_FOOT_STATES:
            return s
        if s in ("ground", "grounded", "contact", "lock", "locked"):
            return "planted"
        if s in ("lift", "lifted", "step", "swing", "moving"):
            return "stepping"
        if s in ("air", "jump", "flying"):
            return "airborne"
    if planted_fallback is not None:
        return "planted" if planted_fallback else "stepping"
    return "planted"


def _extract_motion_metadata(
    mdata: dict,
    n_frames: int,
    fps: float,
    fbx_sole_heights: list[list[float]],
) -> dict:
    """Normalizes Emote #23 motion_data.json metadata (with v2 legacy fallbacks)."""
    # 1. Timestamps
    raw_ts = mdata.get("frame_timestamps_sec")
    raw_src_ts = mdata.get("source_timestamps_sec")
    start_time_sec = float(mdata.get("start_time_sec", 0.0) or 0.0)
    if isinstance(raw_ts, list) and len(raw_ts) > 0:
        t0 = float(raw_ts[0])
        timestamps = []
        source_ts = []
        for i in range(n_frames):
            t_rel = float(raw_ts[i]) - t0 if i < len(raw_ts) else (i / max(fps, 1e-6))
            timestamps.append(round(max(0.0, t_rel), 4))
            if isinstance(raw_src_ts, list) and i < len(raw_src_ts):
                source_ts.append(round(float(raw_src_ts[i]), 4))
            else:
                source_ts.append(round(start_time_sec + max(0.0, t_rel), 4))
    else:
        timestamps = [round(i / max(fps, 1e-6), 4) for i in range(n_frames)]
        source_ts = [round(start_time_sec + i / max(fps, 1e-6), 4) for i in range(n_frames)]

    # 2. Jump segments
    raw_jumps = mdata.get("jump_segments")
    jump_segments = raw_jumps if isinstance(raw_jumps, list) else []

    # Helper phase lookup from jump_segments as fallback
    seg_phase_map: dict[int, str] = {}
    for seg in jump_segments:
        if not isinstance(seg, dict):
            continue
        pf = seg.get("prep_frame")
        tf = seg.get("takeoff_frame")
        af = seg.get("apex_frame")
        lf = seg.get("landing_frame")
        rf = seg.get("recovery_frame")
        if all(isinstance(v, (int, float)) for v in (pf, tf, af, lf, rf)):
            pf, tf, af, lf, rf = int(pf), int(tf), int(af), int(lf), int(rf)
            for k in range(pf, tf):
                seg_phase_map[k] = "preparation"
            seg_phase_map[tf] = "takeoff"
            for k in range(tf + 1, af):
                seg_phase_map[k] = "ascent"
            seg_phase_map[af] = "apex"
            for k in range(af + 1, lf):
                seg_phase_map[k] = "descent"
            seg_phase_map[lf] = "landing"
            for k in range(lf + 1, rf + 1):
                seg_phase_map[k] = "recovery"

    # 3. Foot contacts, per-foot states, and per-frame jump phases
    raw_fc = mdata.get("foot_contacts")
    raw_phases = mdata.get("jump_phases")

    foot_states: list[list[str]] = []
    foot_contacts: list[list[int]] = []
    jump_phases: list[str] = []

    for i in range(n_frames):
        lf_sole, rf_sole = fbx_sole_heights[i]
        phase = None
        ls = None
        rs = None
        lp = None
        rp = None

        if isinstance(raw_fc, list) and i < len(raw_fc):
            item = raw_fc[i]
            if isinstance(item, dict):
                lp = bool(item["left_planted"]) if "left_planted" in item else None
                rp = bool(item["right_planted"]) if "right_planted" in item else None
                ls = _norm_foot_state(item.get("left_state"), lp) if ("left_state" in item or lp is not None) else None
                rs = _norm_foot_state(item.get("right_state"), rp) if ("right_state" in item or rp is not None) else None
                if "phase" in item and item["phase"] is not None:
                    phase = _norm_phase(item["phase"])
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                lp = bool(item[0] > 0.5) if isinstance(item[0], (int, float)) else bool(item[0])
                rp = bool(item[1] > 0.5) if isinstance(item[1], (int, float)) else bool(item[1])
                ls = "planted" if lp else "stepping"
                rs = "planted" if rp else "stepping"
        elif isinstance(raw_fc, dict):
            ls_arr = raw_fc.get("left_state")
            rs_arr = raw_fc.get("right_state")
            lp_arr = raw_fc.get("left_planted")
            rp_arr = raw_fc.get("right_planted")
            ph_arr = raw_fc.get("phase")
            if isinstance(lp_arr, list) and i < len(lp_arr):
                lp = bool(lp_arr[i])
            if isinstance(rp_arr, list) and i < len(rp_arr):
                rp = bool(rp_arr[i])
            if isinstance(ls_arr, list) and i < len(ls_arr):
                ls = _norm_foot_state(ls_arr[i], lp)
            elif lp is not None:
                ls = "planted" if lp else "stepping"
            if isinstance(rs_arr, list) and i < len(rs_arr):
                rs = _norm_foot_state(rs_arr[i], rp)
            elif rp is not None:
                rs = "planted" if rp else "stepping"
            if isinstance(ph_arr, list) and i < len(ph_arr) and ph_arr[i] is not None:
                phase = _norm_phase(ph_arr[i])

        if phase is None:
            if isinstance(raw_phases, list) and i < len(raw_phases):
                phase = _norm_phase(raw_phases[i])
            elif i in seg_phase_map:
                phase = seg_phase_map[i]
            elif lf_sole > 0.08 and rf_sole > 0.08:
                phase = "apex"
            else:
                phase = "grounded"

        if ls is None or rs is None:
            both_air = (lf_sole > 0.075 and rf_sole > 0.075) or phase in ("takeoff", "ascent", "apex", "descent")
            if ls is None:
                ls = "airborne" if (both_air and lf_sole > 0.04) else ("planted" if lf_sole < 0.028 else "stepping")
            if rs is None:
                rs = "airborne" if (both_air and rf_sole > 0.04) else ("planted" if rf_sole < 0.028 else "stepping")

        if lp is None:
            lp = (ls == "planted")
        if rp is None:
            rp = (rs == "planted")

        foot_states.append([ls, rs])
        foot_contacts.append([1 if lp else 0, 1 if rp else 0])
        jump_phases.append(phase)

    # 4. Pelvis height norm
    raw_phn = mdata.get("pelvis_height_norm")
    pelvis_height_norm = (
        [round(float(raw_phn[i]), 3) if i < len(raw_phn) else 0.0 for i in range(n_frames)]
        if isinstance(raw_phn, list) and len(raw_phn) > 0
        else None
    )

    # 5. Landmark confidence, status, occlusion & identity summary
    vis_all = mdata.get("visibility") or []
    lm_status_all = mdata.get("landmark_status") or []
    recon_mask_all = mdata.get("reconstructed_mask") or []
    occ_all = mdata.get("occlusion_by_other_person") or []
    id_score_all = mdata.get("identity_score") or []

    det_cnt = 0
    int_cnt = 0
    rec_cnt = 0
    tot_entries = 0
    vis_sum = 0.0
    vis_n = 0
    upper_vis_sum = 0.0
    upper_vis_n = 0
    lower_vis_sum = 0.0
    lower_vis_n = 0
    occ_frames = 0
    id_sum = 0.0
    id_n = 0

    frame_confidence: list[list[float | int]] = []
    for i in range(n_frames):
        vrow = vis_all[i] if i < len(vis_all) and isinstance(vis_all[i], list) else []
        srow = lm_status_all[i] if i < len(lm_status_all) and isinstance(lm_status_all[i], list) else []
        rrow = recon_mask_all[i] if i < len(recon_mask_all) and isinstance(recon_mask_all[i], list) else []

        f_vis = [float(x) for x in vrow] if vrow else []
        f_mean_vis = (sum(f_vis) / len(f_vis)) if f_vis else 0.0
        f_low_vis_vals = [f_vis[j] for j in LOWER_BODY_IDX if j < len(f_vis)]
        f_up_vis_vals = [f_vis[j] for j in UPPER_BODY_IDX if j < len(f_vis)]
        f_low_vis = (sum(f_low_vis_vals) / len(f_low_vis_vals)) if f_low_vis_vals else 0.0

        vis_sum += sum(f_vis)
        vis_n += len(f_vis)
        upper_vis_sum += sum(f_up_vis_vals)
        upper_vis_n += len(f_up_vis_vals)
        lower_vis_sum += sum(f_low_vis_vals)
        lower_vis_n += len(f_low_vis_vals)

        f_rec = 0
        if srow:
            for st in srow:
                st_l = str(st).lower()
                tot_entries += 1
                if st_l == "detected":
                    det_cnt += 1
                elif st_l == "interpolated":
                    int_cnt += 1
                else:
                    rec_cnt += 1
                    f_rec += 1
        elif rrow:
            for is_rec in rrow:
                tot_entries += 1
                if bool(is_rec):
                    rec_cnt += 1
                    f_rec += 1
                else:
                    det_cnt += 1

        occ_i = 1 if (i < len(occ_all) and bool(occ_all[i])) else 0
        if occ_i:
            occ_frames += 1

        id_i = float(id_score_all[i]) if i < len(id_score_all) and id_score_all[i] is not None else -1.0
        if id_i >= 0.0:
            id_sum += id_i
            id_n += 1

        # [mean_vis, lower_vis, reconstructed_joints_count, occluded_01, identity_score]
        frame_confidence.append([
            round(f_mean_vis, 3),
            round(f_low_vis, 3),
            int(f_rec),
            int(occ_i),
            round(id_i, 3) if id_i >= 0.0 else -1,
        ])

    airborne_frames = sum(1 for ls, rs in foot_states if ls == "airborne" and rs == "airborne")
    planted_frames = sum(1 for ls, rs in foot_states if ls == "planted" or rs == "planted")

    src_res = mdata.get("source_resolution")
    if isinstance(src_res, (list, tuple)) and len(src_res) >= 2 and src_res[1]:
        ref_aspect = round(float(src_res[0]) / float(src_res[1]), 4)
    else:
        ref_aspect = 0.5625

    landmark_summary = {
        "detected_pct": round(100.0 * det_cnt / tot_entries, 2) if tot_entries else 100.0,
        "interpolated_pct": round(100.0 * int_cnt / tot_entries, 2) if tot_entries else 0.0,
        "reconstructed_pct": round(100.0 * rec_cnt / tot_entries, 2) if tot_entries else 0.0,
        "mean_visibility": round(vis_sum / vis_n, 3) if vis_n else 0.0,
        "mean_upper_visibility": round(upper_vis_sum / upper_vis_n, 3) if upper_vis_n else 0.0,
        "mean_lower_visibility": round(lower_vis_sum / lower_vis_n, 3) if lower_vis_n else 0.0,
        "occluded_frames_count": int(occ_frames),
        "mean_identity_score": round(id_sum / id_n, 3) if id_n else None,
        "jump_count": len(jump_segments),
        "airborne_frames_count": int(airborne_frames),
        "planted_frames_count": int(planted_frames),
        "tracker_version": mdata.get("tracker_version", "unknown"),
        "start_frame": mdata.get("start_frame"),
        "end_frame": mdata.get("end_frame"),
        "source_resolution": src_res,
    }

    # 6. 2D reference skeleton overlay with per-joint status code (2=detected, 1=interpolated, 0=reconstructed)
    img_lm_all = mdata.get("image_landmarks") or []
    ref_2d: list[list[list[float | int]]] = []
    for i in range(min(n_frames, len(img_lm_all))):
        img_lm = img_lm_all[i]
        srow = lm_status_all[i] if i < len(lm_status_all) and isinstance(lm_status_all[i], list) else []
        rrow = recon_mask_all[i] if i < len(recon_mask_all) and isinstance(recon_mask_all[i], list) else []
        vrow = vis_all[i] if i < len(vis_all) and isinstance(vis_all[i], list) else []
        pts_i = []
        for lm_idx in REF_LM_IDX:
            if lm_idx >= len(img_lm):
                continue
            pt = img_lm[lm_idx]
            if srow and lm_idx < len(srow):
                st_l = str(srow[lm_idx]).lower()
                code = 2 if st_l == "detected" else (1 if st_l == "interpolated" else 0)
            elif rrow and lm_idx < len(rrow):
                code = 0 if bool(rrow[lm_idx]) else 2
            elif vrow and lm_idx < len(vrow):
                code = 2 if float(vrow[lm_idx]) >= 0.5 else (1 if float(vrow[lm_idx]) >= 0.25 else 0)
            else:
                code = 2
            pts_i.append([round(float(pt[0]), 3), round(float(pt[1]), 3), code])
        ref_2d.append(pts_i)

    return {
        "timestamps": timestamps,
        "source_timestamps_sec": source_ts,
        "foot_contacts": foot_contacts,
        "foot_states": foot_states,
        "jump_phases": jump_phases,
        "jump_segments": jump_segments,
        "pelvis_height_norm": pelvis_height_norm,
        "frame_confidence": frame_confidence,
        "landmark_summary": landmark_summary,
        "ref_aspect": ref_aspect,
        "ref_2d": ref_2d,
    }


def extract(
    fbx_path: str,
    motion_json_path: str,
    out_json: str,
    label: str | None = None,
    eval_json_path: str | None = None,
    baseline_eval_json_path: str | None = None,
    start_frame_override: int | None = None,
) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=os.path.abspath(fbx_path))

    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if arm is None:
        raise RuntimeError(f"No ARMATURE object found after importing {fbx_path}")

    action = (
        arm.animation_data.action
        if (arm.animation_data and arm.animation_data.action)
        else (bpy.data.actions[0] if len(bpy.data.actions) > 0 else None)
    )
    if action is None:
        raise RuntimeError(f"No animation action found in {fbx_path}")

    f_start = int(round(action.frame_range[0]))
    f_end = int(round(action.frame_range[1]))
    scene = bpy.context.scene
    raw_fbx_fps = float(scene.render.fps) / max(float(scene.render.fps_base), 1e-6)
    fbx_fps: float | int = int(round(raw_fbx_fps)) if abs(raw_fbx_fps - round(raw_fbx_fps)) < 0.01 else round(raw_fbx_fps, 3)

    missing_bones = [b for b in BONE_ORDER if b not in arm.pose.bones]
    if missing_bones:
        raise RuntimeError(f"FBX {fbx_path} missing required R15 bones: {missing_bones}")

    parents = {b.name: (b.parent.name if b.parent else None) for b in arm.data.bones}

    frames_data: list[list[list[float]]] = []
    fbx_sole_heights: list[list[float]] = []
    fbx_root_y: list[float] = []

    for f in range(f_start, f_end + 1):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        frame_bones = []
        lf_sole = 1.0
        rf_sole = 1.0
        root_y = 0.96

        for bname in BONE_ORDER:
            pb = arm.pose.bones[bname]
            mw = arm.matrix_world @ pb.matrix
            rot3 = mw.to_3x3()
            h = arm.matrix_world @ pb.head
            vy = (rot3 @ Vector((0, 1, 0))).normalized()
            vx = (rot3 @ Vector((1, 0, 0))).normalized()
            t = h + vy * TRUE_R15_LENGTHS[bname]

            # Convert Blender Z-up (x, y, z) -> Y-up (x, z, -y) (det = +1)
            frame_bones.append([
                round(h.x, 4), round(h.z, 4), round(-h.y, 4),
                round(t.x, 4), round(t.z, 4), round(-t.y, 4),
                round(vx.x, 3), round(vx.z, 3), round(-vx.y, 3),
            ])
            if bname == "HumanoidRootPart":
                root_y = float(h.z)
            elif bname == "LeftFoot":
                lf_sole = min(float(h.z), float(t.z)) - FOOT_SOLE_OFFSET
            elif bname == "RightFoot":
                rf_sole = min(float(h.z), float(t.z)) - FOOT_SOLE_OFFSET

        frames_data.append(frame_bones)
        fbx_sole_heights.append([round(lf_sole, 3), round(rf_sole, 3)])
        fbx_root_y.append(round(root_y, 3))

    with open(motion_json_path, "r", encoding="utf-8") as mf:
        mdata = json.load(mf)

    motion_fps = float(mdata.get("fps", fbx_fps) or fbx_fps)
    fps = fbx_fps
    n_frames = len(frames_data)
    meta_bundle = _extract_motion_metadata(mdata, n_frames, float(fps), fbx_sole_heights)

    # Duration from actual timestamps when available, else frames/fps
    ts_arr = meta_bundle["timestamps"]
    duration = round(max(ts_arr[-1] + (1.0 / float(fps)), n_frames / float(fps)), 3) if ts_arr else round(n_frames / float(fps), 3)

    eval_summary = None
    if eval_json_path and os.path.isfile(eval_json_path):
        with open(eval_json_path, "r", encoding="utf-8") as ef:
            ev = json.load(ef)
        comp = ev.get("composite_error_index_lower_is_better")
        jm = ev.get("jump_and_airborne_metrics") or {}
        eval_summary = {
            "composite_error": comp,
            "jumps_cleared": jm.get("jumps_with_valid_clearance_ge_4cm"),
            "total_jumps": jm.get("total_jumps"),
            "mean_jump_timing_error_ms": jm.get("mean_jump_timing_error_ms"),
        }
        if baseline_eval_json_path and os.path.isfile(baseline_eval_json_path) and isinstance(comp, (int, float)):
            with open(baseline_eval_json_path, "r", encoding="utf-8") as bf:
                bv = json.load(bf)
            bcomp = bv.get("composite_error_index_lower_is_better")
            if isinstance(bcomp, (int, float)) and bcomp > 0:
                eval_summary["baseline_composite_error"] = bcomp
                eval_summary["error_reduction_pct"] = round((bcomp - comp) / bcomp * 100.0, 2)

    start_frame = start_frame_override if start_frame_override is not None else mdata.get("start_frame")

    out = {
        "schema_version": "emote23_preview_v2",
        "source": os.path.basename(fbx_path),
        "fps": fps,
        "frames_count": n_frames,
        "duration": duration,
        "bones": BONE_ORDER,
        "parents": [BONE_ORDER.index(parents[b]) if parents.get(b) in BONE_ORDER else -1 for b in BONE_ORDER],
        "boxes": [BOX_SPECS.get(b) for b in BONE_ORDER],
        "frames": frames_data,
        "fbx_foot_sole_y": fbx_sole_heights,
        "fbx_root_y": fbx_root_y,
        "timestamps": meta_bundle["timestamps"],
        "source_timestamps_sec": meta_bundle["source_timestamps_sec"],
        "foot_contacts": meta_bundle["foot_contacts"],
        "foot_states": meta_bundle["foot_states"],
        "jump_phases": meta_bundle["jump_phases"],
        "jump_segments": meta_bundle["jump_segments"],
        "pelvis_height_norm": meta_bundle["pelvis_height_norm"],
        "frame_confidence": meta_bundle["frame_confidence"],
        "landmark_summary": meta_bundle["landmark_summary"],
        "ref_aspect": meta_bundle["ref_aspect"],
        "ref_2d": meta_bundle["ref_2d"],
        "meta": {
            "project": "Roblox R15 Emote #23",
            "label": label or Path(fbx_path).stem,
            "fbx_fps": fbx_fps,
            "motion_fps": round(motion_fps, 3),
            "fbx_frame_range": [f_start, f_end],
            "start_frame": start_frame,
            "end_frame": mdata.get("end_frame"),
            "source_start_time_sec": mdata.get("start_time_sec"),
            "eval_summary": eval_summary,
        },
    }

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))
    print(
        f"Exported {out_json}: {os.path.getsize(out_json):,} bytes | "
        f"{n_frames} frames @ {fps} FPS ({duration:.2f}s) | "
        f"jumps={meta_bundle['landmark_summary']['jump_count']} | "
        f"airborne_frames={meta_bundle['landmark_summary']['airborne_frames_count']}"
    )


def main() -> None:
    if not IN_BLENDER:
        _reexec_in_blender()
        return

    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Extract R15 Emote #23 preview JSON directly from exported FBX.")
    parser.add_argument("--fbx", required=True, help="Path to exported Roblox R15 FBX.")
    parser.add_argument("--motion-json", required=True, help="Path to output/motion_data.json.")
    parser.add_argument("--out-json", required=True, help="Destination JSON path.")
    parser.add_argument("--label", default=None, help="Optional display label (e.g. 'Final (Cycle 5)' or 'Baseline').")
    parser.add_argument("--eval-json", default=None, help="Optional evaluation metrics JSON to embed in meta.")
    parser.add_argument("--baseline-eval-json", default=None, help="Optional baseline eval JSON for error reduction %.")
    parser.add_argument("--start-frame", type=int, default=None, help="Optional source video start_frame override.")
    args = parser.parse_args(argv)

    extract(
        fbx_path=args.fbx,
        motion_json_path=args.motion_json,
        out_json=args.out_json,
        label=args.label,
        eval_json_path=args.eval_json,
        baseline_eval_json_path=args.baseline_eval_json,
        start_frame_override=args.start_frame,
    )


if __name__ == "__main__":
    main()
