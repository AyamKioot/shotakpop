#!/usr/bin/env python3
"""
Headless Blender QC Validator for Roblox R15 Emote #23 FBX (+ optional GLB/blend & motion_data cross-check).

Can be invoked either:
  1. Inside headless Blender:
     env -u PYENV_ROOT -u PYENV_VERSION blender --background --factory-startup \
       --python scripts/validate_fbx23.py -- --fbx output/emote.fbx \
       --motion-json output/motion_data.json --out-json validation/fbx_validation.json
  2. Directly via python3 (auto-dispatches to headless /usr/bin/blender with PYENV_* stripped):
     python3 scripts/validate_fbx23.py --fbx output/emote.fbx \
       --motion-json output/motion_data.json --out-json validation/fbx_validation.json

Re-imports the FBX into a completely empty Blender scene and verifies:
  1. Exact 16-bone Roblox R15 hierarchy, names, and parent-child links (no Mixamo or extra leaf bones)
  2. Animation action & F-curves present for all 16 required bones (no missing tracks, no extraneous actions)
  3. Duration (< 10.0s Roblox Marketplace spec), frame range, and FPS matching motion_data.json
  4. Zero NaN / Inf across all F-curve keyframes and evaluated pose transforms
  5. Zero unintended bone scale drift (< 1e-3) and zero limb-length stretching across frames
  6. Rotation continuity: per-bone max per-frame quaternion angle jump, flagging abnormal flips (> 90 deg/frame)
  7. World-space HumanoidRootPart position range (X, Y, Z), jump elevation vs horizontal drift,
     and floor penetration bounds (bone-sole and mesh-sole checks, plus jump/contact cross-check when motion_data provided)
  8. Structured JSON report written to validation/fbx_validation.json (or --out-json).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import shutil
import statistics
import struct
import subprocess
import sys
from pathlib import Path

if "/usr/lib/python3/dist-packages" not in sys.path and os.path.isdir("/usr/lib/python3/dist-packages"):
    sys.path.append("/usr/lib/python3/dist-packages")


def _dispatch_to_blender_if_needed() -> None:
    """If launched with regular python3 instead of Blender, re-exec cleanly under headless Blender."""
    try:
        import bpy  # noqa: F401
        return
    except ImportError:
        pass

    blender_bin = shutil.which("blender") or "/usr/bin/blender"
    if not os.path.exists(blender_bin):
        sys.stderr.write("ERROR: bpy not available and /usr/bin/blender not found.\n")
        sys.exit(2)

    clean_env = {
        k: v for k, v in os.environ.items()
        if not k.startswith("PYENV_") and k != "PYTHONPATH"
    }
    cmd = [
        blender_bin, "--background", "--factory-startup",
        "--python", os.path.abspath(__file__),
        "--", *sys.argv[1:],
    ]
    proc = subprocess.run(cmd, env=clean_env)
    sys.exit(proc.returncode)


_dispatch_to_blender_if_needed()

import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

EXPECTED_R15_HIERARCHY: dict[str, str | None] = {
    "HumanoidRootPart": None,
    "LowerTorso": "HumanoidRootPart",
    "UpperTorso": "LowerTorso",
    "Head": "UpperTorso",
    "LeftUpperArm": "UpperTorso",
    "LeftLowerArm": "LeftUpperArm",
    "LeftHand": "LeftLowerArm",
    "RightUpperArm": "UpperTorso",
    "RightLowerArm": "RightUpperArm",
    "RightHand": "RightLowerArm",
    "LeftUpperLeg": "LowerTorso",
    "LeftLowerLeg": "LeftUpperLeg",
    "LeftFoot": "LeftLowerLeg",
    "RightUpperLeg": "LowerTorso",
    "RightLowerLeg": "RightUpperLeg",
    "RightFoot": "RightLowerLeg",
}

DEFAULT_FOOT_SOLE_OFFSET_M = 0.04
ROBLOX_MAX_DURATION_SEC = 10.0
SCALE_DRIFT_LIMIT = 1e-3
LIMB_LENGTH_DRIFT_LIMIT_M = 5e-3
ABNORMAL_ROTATION_FLIP_DEG = 90.0
HIGH_VELOCITY_ADVISORY_DEG = 45.0
FLOOR_PENETRATION_LIMIT_M = 0.025  # 2.5 cm tolerance below Z=0
PLANTED_FLOATING_LIMIT_M = 0.04    # 4.0 cm tolerance above Z=0 when planted
ROBLOX_HORIZONTAL_DRIFT_WARN_M = 2.5


def _is_bad_float(x: float) -> tuple[bool, bool]:
    return math.isnan(x), math.isinf(x)


def _check_matrix_finite(mat) -> tuple[int, int]:
    nans = 0
    infs = 0
    for row in mat:
        for val in row:
            is_n, is_i = _is_bad_float(float(val))
            nans += int(is_n)
            infs += int(is_i)
    return nans, infs


def _check_glb(glb_path: str) -> dict:
    p = Path(glb_path)
    if not p.is_file():
        return {"checked": True, "pass": False, "path": str(p.resolve()), "error": "file not found"}
    size = p.stat().st_size
    if size < 12:
        return {"checked": True, "pass": False, "path": str(p.resolve()), "bytes": size, "error": "file too small"}
    with p.open("rb") as f:
        header = f.read(12)
    magic, version, declared_len = struct.unpack("<4sII", header)
    ok = magic == b"glTF" and version == 2 and declared_len == size
    return {
        "checked": True,
        "pass": ok,
        "path": str(p.resolve()),
        "bytes": size,
        "magic": magic.decode("ascii", errors="replace"),
        "version": version,
        "declared_length": declared_len,
    }


def _check_blend(blend_path: str) -> dict:
    p = Path(blend_path)
    if not p.is_file():
        return {"checked": True, "pass": False, "path": str(p.resolve()), "error": "file not found"}
    size = p.stat().st_size
    with p.open("rb") as f:
        head = f.read(12)
    is_raw = head.startswith(b"BLENDER")
    is_gz = head.startswith(b"\x1f\x8b")
    is_zstd = head.startswith(b"\x28\xb5\x2f\xfd")
    ok = size > 1024 and (is_raw or is_gz or is_zstd)
    return {
        "checked": True,
        "pass": ok,
        "path": str(p.resolve()),
        "bytes": size,
        "format": "raw_blend" if is_raw else ("gzip_blend" if is_gz else ("zstd_blend" if is_zstd else "unknown")),
    }


def _load_motion_json(motion_json_path: str | None) -> dict | None:
    if not motion_json_path:
        return None
    p = Path(motion_json_path)
    if not p.is_file():
        raise FileNotFoundError(f"motion_data.json not found: {motion_json_path}")
    return json.loads(p.read_text(encoding="utf-8"))


def _extract_motion_expectations(motion: dict) -> dict:
    fps = motion.get("fps") or motion.get("video_fps") or motion.get("target_fps")
    frames_list = motion.get("frames") or motion.get("landmarks_3d") or motion.get("world_landmarks") or []
    frame_count = motion.get("frame_count") or motion.get("num_frames") or len(frames_list)
    timestamps = motion.get("frame_timestamps_sec")
    duration_sec = motion.get("duration_sec")
    if duration_sec is None and fps and frame_count:
        duration_sec = frame_count / float(fps)
    elif duration_sec is None and timestamps and len(timestamps) >= 2:
        duration_sec = float(timestamps[-1]) - float(timestamps[0])

    # Foot contacts may be top-level list OR nested inside each frame dict
    foot_contacts = motion.get("foot_contacts")
    if foot_contacts is None and frames_list and isinstance(frames_list[0], dict) and "foot_contacts" in frames_list[0]:
        foot_contacts = [fr.get("foot_contacts") for fr in frames_list]

    jump_segments = motion.get("jump_segments") or []
    return {
        "fps": float(fps) if fps is not None else None,
        "frame_count": int(frame_count) if frame_count else None,
        "duration_sec": round(float(duration_sec), 4) if duration_sec is not None else None,
        "foot_contacts": foot_contacts,
        "jump_segments": jump_segments,
    }


def _mesh_world_min_z(obj, depsgraph) -> float | None:
    if obj is None or obj.type != "MESH":
        return None
    eval_obj = obj.evaluated_get(depsgraph)
    mw = eval_obj.matrix_world
    zs = [(mw @ Vector(corner)).z for corner in eval_obj.bound_box]
    return min(zs) if zs else None


def validate_fbx(
    fbx_path: str,
    motion_json_path: str | None = None,
    glb_path: str | None = None,
    blend_path: str | None = None,
    flip_threshold_deg: float = ABNORMAL_ROTATION_FLIP_DEG,
) -> dict:
    fbx_abs = os.path.abspath(fbx_path)
    if not os.path.isfile(fbx_abs):
        raise FileNotFoundError(f"FBX file not found: {fbx_abs}")

    motion_raw = _load_motion_json(motion_json_path)
    motion_exp = _extract_motion_expectations(motion_raw) if motion_raw else None

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=fbx_abs)

    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()

    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]

    failures: list[str] = []
    warnings: list[str] = []

    if len(armatures) != 1:
        failures.append(f"Expected exactly 1 armature, found {len(armatures)}")
        return {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "blender_version": bpy.app.version_string,
            "fbx_file": fbx_abs,
            "fbx_bytes": os.path.getsize(fbx_abs),
            "armature_count": len(armatures),
            "failures": failures,
            "overall_pass": False,
        }

    arm = armatures[0]

    # 1. Exact 16-bone R15 hierarchy check
    actual_hierarchy = {
        b.name: (b.parent.name if b.parent else None)
        for b in arm.data.bones
    }
    missing_bones = [b for b in EXPECTED_R15_HIERARCHY if b not in actual_hierarchy]
    extra_bones = [b for b in actual_hierarchy if b not in EXPECTED_R15_HIERARCHY]
    mixamo_bones = [b for b in actual_hierarchy if "mixamo" in b.lower()]
    leaf_like_bones = [b for b in extra_bones if b.lower().endswith(("_end", "end", "nub", "leaf"))]
    hierarchy_mismatches = [
        f"{b}: expected parent {exp}, got {actual_hierarchy.get(b)}"
        for b, exp in EXPECTED_R15_HIERARCHY.items()
        if b in actual_hierarchy and actual_hierarchy[b] != exp
    ]

    if missing_bones:
        failures.append(f"Missing R15 bones: {missing_bones}")
    if extra_bones:
        failures.append(f"Extra non-R15 bones: {extra_bones}")
    if hierarchy_mismatches:
        failures.append(f"Hierarchy mismatches: {hierarchy_mismatches}")

    # 2. Animation action & F-curve track completeness
    actions_count = len(bpy.data.actions)
    action = arm.animation_data.action if arm.animation_data else None
    if action is None:
        failures.append("No animation action bound to armature after FBX import")
        return {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "blender_version": bpy.app.version_string,
            "fbx_file": fbx_abs,
            "fbx_bytes": os.path.getsize(fbx_abs),
            "armature_name": arm.name,
            "bone_count": len(actual_hierarchy),
            "actions_count": actions_count,
            "failures": failures,
            "overall_pass": False,
        }

    if actions_count != 1:
        failures.append(f"Expected exactly 1 clean action, found {actions_count}: {[a.name for a in bpy.data.actions]}")

    nan_keyframe_count = 0
    inf_keyframe_count = 0
    total_keyframes = 0
    bone_channels: dict[str, set[str]] = {}
    unknown_track_bones: set[str] = set()
    fcurve_rot_modes: set[str] = set()

    for fc in action.fcurves:
        if fc.data_path.startswith('pose.bones["'):
            parts = fc.data_path.split('"')
            bname = parts[1]
            prop = parts[2].lstrip("].") if len(parts) > 2 else ""
            bone_channels.setdefault(bname, set()).add(prop)
            if "rotation" in prop:
                fcurve_rot_modes.add(prop)
            if bname not in EXPECTED_R15_HIERARCHY:
                unknown_track_bones.add(bname)
        for kp in fc.keyframe_points:
            total_keyframes += 1
            for coord in (kp.co[0], kp.co[1]):
                is_n, is_i = _is_bad_float(float(coord))
                nan_keyframe_count += int(is_n)
                inf_keyframe_count += int(is_i)

    bones_missing_tracks = [b for b in EXPECTED_R15_HIERARCHY if b not in bone_channels]
    bones_missing_rotation = [
        b for b in EXPECTED_R15_HIERARCHY
        if b in bone_channels and not any("rotation" in ch for ch in bone_channels[b])
    ]
    root_has_location = "location" in bone_channels.get("HumanoidRootPart", set())

    if len(action.fcurves) == 0:
        failures.append("Action has 0 F-curves")
    if bones_missing_tracks:
        failures.append(f"R15 bones missing animation tracks: {bones_missing_tracks}")
    if bones_missing_rotation:
        failures.append(f"R15 bones missing rotation tracks: {bones_missing_rotation}")
    if not root_has_location:
        failures.append("HumanoidRootPart is missing location F-curve tracks")
    if unknown_track_bones:
        failures.append(f"F-curves target non-R15 bones: {sorted(unknown_track_bones)}")

    # 3. Frame range, FPS, duration & motion_data.json matching
    f_start = int(round(action.frame_range[0]))
    f_end = int(round(action.frame_range[1]))
    frame_count = f_end - f_start + 1
    fps_num = int(scene.render.fps)
    fps_base = float(scene.render.fps_base) if scene.render.fps_base else 1.0
    effective_fps = fps_num / fps_base
    duration_sec = frame_count / max(effective_fps, 1e-6)
    duration_under_10s = duration_sec < ROBLOX_MAX_DURATION_SEC

    if not duration_under_10s:
        failures.append(f"Duration {duration_sec:.3f}s exceeds Roblox Marketplace < 10.0s limit")
    if frame_count < 2:
        failures.append(f"Too few frames in FBX action: {frame_count}")

    motion_match = None
    if motion_exp is not None:
        fps_delta = abs(effective_fps - motion_exp["fps"]) if motion_exp["fps"] else None
        fc_delta = abs(frame_count - motion_exp["frame_count"]) if motion_exp["frame_count"] else None
        dur_delta = abs(duration_sec - motion_exp["duration_sec"]) if motion_exp["duration_sec"] else None
        fps_ok = (fps_delta is None) or (fps_delta <= 0.5)
        fc_ok = (fc_delta is None) or (fc_delta <= 1)
        dur_ok = (dur_delta is None) or (dur_delta <= 0.15)
        motion_match = {
            "motion_json_path": os.path.abspath(motion_json_path),
            "expected_fps": motion_exp["fps"],
            "actual_effective_fps": round(effective_fps, 4),
            "fps_delta": round(fps_delta, 4) if fps_delta is not None else None,
            "fps_match": fps_ok,
            "expected_frame_count": motion_exp["frame_count"],
            "actual_frame_count": frame_count,
            "frame_count_delta": fc_delta,
            "frame_count_match": fc_ok,
            "expected_duration_sec": motion_exp["duration_sec"],
            "actual_duration_sec": round(duration_sec, 4),
            "duration_delta_sec": round(dur_delta, 4) if dur_delta is not None else None,
            "duration_match": dur_ok,
        }
        if not fps_ok:
            failures.append(
                f"FBX FPS ({effective_fps:.3f}) does not match motion_data.json FPS ({motion_exp['fps']})"
            )
        if not fc_ok:
            failures.append(
                f"FBX frame count ({frame_count}) does not match motion_data.json ({motion_exp['frame_count']})"
            )
        if not dur_ok:
            warnings.append(
                f"FBX duration ({duration_sec:.3f}s) differs from motion_data.json ({motion_exp['duration_sec']}s) by {dur_delta:.3f}s"
            )

    # 4-7. Per-frame evaluated pose checks: NaN/Inf, scale drift, limb length, rotation continuity, root & floor bounds
    nan_pose_count = 0
    inf_pose_count = 0
    prev_rots = {}
    max_frame_jump_deg: dict[str, float] = {}
    max_frame_jump_at: dict[str, int] = {}
    abnormal_rotation_flips: list[dict] = []
    high_velocity_jumps_gt_45deg: list[dict] = []

    max_scale_drift = 0.0
    per_bone_scale_drift: dict[str, float] = {}
    initial_bone_offsets: dict[str, float] = {}
    max_limb_length_drift_m = 0.0
    per_bone_length_drift_m: dict[str, float] = {}

    root_xs: list[float] = []
    root_ys: list[float] = []
    root_zs: list[float] = []
    left_sole_zs_bone: list[float] = []
    right_sole_zs_bone: list[float] = []
    left_sole_zs_mesh: list[float] = []
    right_sole_zs_mesh: list[float] = []

    # Derive foot sole offset from rest pose when available (default 0.04m for Roblox R15 rig)
    rest_root_z = float((arm.matrix_world @ arm.data.bones["HumanoidRootPart"].head_local).z) if "HumanoidRootPart" in arm.data.bones else 0.96
    foot_sole_offset = DEFAULT_FOOT_SOLE_OFFSET_M
    if "LeftFoot" in arm.data.bones and "RightFoot" in arm.data.bones:
        rest_foot_z = min(
            float((arm.matrix_world @ arm.data.bones["LeftFoot"].head_local).z),
            float((arm.matrix_world @ arm.data.bones["RightFoot"].head_local).z),
        )
        if 0.01 <= rest_foot_z <= 0.12:
            foot_sole_offset = rest_foot_z

    mesh_by_name = {m.name: m for m in meshes}
    left_foot_mesh = (
        mesh_by_name.get("LeftFoot_Geo")
        or mesh_by_name.get("LeftFoot")
        or mesh_by_name.get("LeftFoot_Mesh")
        or next((m for m in meshes if "leftfoot" in m.name.lower()), None)
    )
    right_foot_mesh = (
        mesh_by_name.get("RightFoot_Geo")
        or mesh_by_name.get("RightFoot")
        or mesh_by_name.get("RightFoot_Mesh")
        or next((m for m in meshes if "rightfoot" in m.name.lower()), None)
    )

    for frame_idx, f in enumerate(range(f_start, f_end + 1)):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()

        mw = arm.matrix_world
        for pb in arm.pose.bones:
            # Finite transform checks
            n_m, i_m = _check_matrix_finite(pb.matrix)
            n_mb, i_mb = _check_matrix_finite(pb.matrix_basis)
            nan_pose_count += n_m + n_mb
            inf_pose_count += i_m + i_mb

            # Scale drift
            sc = pb.scale
            drift = max(abs(float(sc.x) - 1.0), abs(float(sc.y) - 1.0), abs(float(sc.z) - 1.0))
            if drift > max_scale_drift:
                max_scale_drift = drift
            if drift > per_bone_scale_drift.get(pb.name, 0.0):
                per_bone_scale_drift[pb.name] = round(drift, 6)

            # Parent-child distance constancy (detects any unintended limb stretching)
            if pb.parent is not None:
                p_head = mw @ pb.parent.head
                c_head = mw @ pb.head
                dist = float((c_head - p_head).length)
                if pb.name not in initial_bone_offsets:
                    initial_bone_offsets[pb.name] = dist
                else:
                    ldrift = abs(dist - initial_bone_offsets[pb.name])
                    if ldrift > max_limb_length_drift_m:
                        max_limb_length_drift_m = ldrift
                    if ldrift > per_bone_length_drift_m.get(pb.name, 0.0):
                        per_bone_length_drift_m[pb.name] = round(ldrift, 6)

            # Rotation continuity (shortest-arc quaternion angle jump)
            q = pb.matrix_basis.to_quaternion().normalized()
            if pb.name in prev_rots:
                dot = max(-1.0, min(1.0, abs(float(prev_rots[pb.name].dot(q)))))
                jump_deg = math.degrees(2.0 * math.acos(dot))
                if jump_deg > max_frame_jump_deg.get(pb.name, 0.0):
                    max_frame_jump_deg[pb.name] = round(jump_deg, 2)
                    max_frame_jump_at[pb.name] = frame_idx
                if jump_deg > flip_threshold_deg:
                    abnormal_rotation_flips.append({
                        "bone": pb.name,
                        "frame_idx": frame_idx,
                        "fbx_frame": f,
                        "jump_deg": round(jump_deg, 2),
                    })
                elif jump_deg > HIGH_VELOCITY_ADVISORY_DEG:
                    high_velocity_jumps_gt_45deg.append({
                        "bone": pb.name,
                        "frame_idx": frame_idx,
                        "fbx_frame": f,
                        "jump_deg": round(jump_deg, 2),
                    })
            prev_rots[pb.name] = q.copy()

            # World-space root & foot heights
            if pb.name == "HumanoidRootPart":
                wp = mw @ pb.head
                root_xs.append(float(wp.x))
                root_ys.append(float(wp.y))
                root_zs.append(float(wp.z))
            elif pb.name == "LeftFoot":
                left_sole_zs_bone.append(float((mw @ pb.head).z) - foot_sole_offset)
            elif pb.name == "RightFoot":
                right_sole_zs_bone.append(float((mw @ pb.head).z) - foot_sole_offset)

        if left_foot_mesh is not None:
            mz = _mesh_world_min_z(left_foot_mesh, depsgraph)
            if mz is not None:
                left_sole_zs_mesh.append(float(mz))
        if right_foot_mesh is not None:
            mz = _mesh_world_min_z(right_foot_mesh, depsgraph)
            if mz is not None:
                right_sole_zs_mesh.append(float(mz))

    total_nan = nan_keyframe_count + nan_pose_count
    total_inf = inf_keyframe_count + inf_pose_count
    if total_nan > 0:
        failures.append(f"Detected {total_nan} NaN transform/keyframe values")
    if total_inf > 0:
        failures.append(f"Detected {total_inf} Inf transform/keyframe values")
    if max_scale_drift >= SCALE_DRIFT_LIMIT:
        failures.append(f"Bone scale drift {max_scale_drift:.6f} exceeds limit {SCALE_DRIFT_LIMIT}")
    if max_limb_length_drift_m >= LIMB_LENGTH_DRIFT_LIMIT_M:
        failures.append(f"Bone inter-joint length drift {max_limb_length_drift_m:.6f}m exceeds limit {LIMB_LENGTH_DRIFT_LIMIT_M}m")
    if abnormal_rotation_flips:
        failures.append(
            f"Detected {len(abnormal_rotation_flips)} abnormal rotation flips (> {flip_threshold_deg} deg/frame): "
            f"{abnormal_rotation_flips[:5]}"
        )
    if high_velocity_jumps_gt_45deg:
        warnings.append(
            f"{len(high_velocity_jumps_gt_45deg)} frame transitions exceeded {HIGH_VELOCITY_ADVISORY_DEG} deg/frame "
            f"(max={max(max_frame_jump_deg.values(), default=0.0):.2f} deg)"
        )

    # Root trajectory, jump elevation vs horizontal drift
    root_x_range = [round(min(root_xs), 4), round(max(root_xs), 4)] if root_xs else [0.0, 0.0]
    root_y_range = [round(min(root_ys), 4), round(max(root_ys), 4)] if root_ys else [0.0, 0.0]
    root_z_range = [round(min(root_zs), 4), round(max(root_zs), 4)] if root_zs else [0.0, 0.0]
    horiz_radii = [math.hypot(x, y) for x, y in zip(root_xs, root_ys)]
    max_horiz_drift_m = max(horiz_radii) if horiz_radii else 0.0
    start_to_end_horiz_m = (
        math.hypot(root_xs[-1] - root_xs[0], root_ys[-1] - root_ys[0]) if len(root_xs) >= 2 else 0.0
    )
    if max_horiz_drift_m > ROBLOX_HORIZONTAL_DRIFT_WARN_M:
        warnings.append(
            f"HumanoidRootPart horizontal radial excursion {max_horiz_drift_m:.3f}m exceeds advisory {ROBLOX_HORIZONTAL_DRIFT_WARN_M}m"
        )

    # Floor penetration bounds (prefer bone-derived sole Z for consistent armature check; also report mesh-derived if present)
    min_foot_per_frame = [
        min(lz, rz) for lz, rz in zip(left_sole_zs_bone, right_sole_zs_bone)
    ] if (left_sole_zs_bone and right_sole_zs_bone) else []
    min_foot_sole_z = min(min_foot_per_frame) if min_foot_per_frame else 0.0
    max_min_foot_sole_z = max(min_foot_per_frame) if min_foot_per_frame else 0.0
    max_floor_penetration_m = max(0.0, -min_foot_sole_z)
    floor_penetration_frames = sum(1 for z in min_foot_per_frame if z < -FLOOR_PENETRATION_LIMIT_M)

    mesh_floor_info = None
    if left_sole_zs_mesh and right_sole_zs_mesh:
        min_mesh_per_frame = [min(lz, rz) for lz, rz in zip(left_sole_zs_mesh, right_sole_zs_mesh)]
        mesh_floor_info = {
            "min_mesh_foot_z_m": round(min(min_mesh_per_frame), 4),
            "max_min_mesh_foot_z_m": round(max(min_mesh_per_frame), 4),
            "mesh_penetration_frames_gt_2p5cm": sum(1 for z in min_mesh_per_frame if z < -FLOOR_PENETRATION_LIMIT_M),
        }

    if max_floor_penetration_m > FLOOR_PENETRATION_LIMIT_M:
        failures.append(
            f"Floor penetration {max_floor_penetration_m:.4f}m ({floor_penetration_frames} frames) exceeds {FLOOR_PENETRATION_LIMIT_M}m tolerance"
        )

    # Jump elevation & foot-contact cross-check (if motion_data.json supplies contacts/jumps)
    grounded_root_zs: list[float] = []
    planted_floating_frames_bone = 0
    planted_floating_frames_mesh = 0 if (left_sole_zs_mesh and right_sole_zs_mesh) else None
    jump_segment_checks: list[dict] = []

    if motion_exp and motion_exp.get("foot_contacts"):
        fcs = motion_exp["foot_contacts"]
        n_cmp = min(len(fcs), len(root_zs), len(left_sole_zs_bone), len(right_sole_zs_bone))
        has_mesh_feet = (
            len(left_sole_zs_mesh) >= n_cmp and len(right_sole_zs_mesh) >= n_cmp
        )
        for i in range(n_cmp):
            fc_item = fcs[i] if isinstance(fcs[i], dict) else {}
            l_pl = bool(fc_item.get("left_planted")) or fc_item.get("left_state") == "planted"
            r_pl = bool(fc_item.get("right_planted")) or fc_item.get("right_state") == "planted"
            if l_pl or r_pl or fc_item.get("phase") == "grounded":
                grounded_root_zs.append(root_zs[i])
            if l_pl and left_sole_zs_bone[i] > PLANTED_FLOATING_LIMIT_M:
                planted_floating_frames_bone += 1
            elif r_pl and right_sole_zs_bone[i] > PLANTED_FLOATING_LIMIT_M:
                planted_floating_frames_bone += 1
            if has_mesh_feet and planted_floating_frames_mesh is not None:
                if l_pl and left_sole_zs_mesh[i] > PLANTED_FLOATING_LIMIT_M:
                    planted_floating_frames_mesh += 1
                elif r_pl and right_sole_zs_mesh[i] > PLANTED_FLOATING_LIMIT_M:
                    planted_floating_frames_mesh += 1

    baseline_root_z = statistics.median(grounded_root_zs) if grounded_root_zs else rest_root_z
    jump_elevation_above_baseline_m = (max(root_zs) - baseline_root_z) if root_zs else 0.0
    jump_elevation_above_rest_m = (max(root_zs) - rest_root_z) if root_zs else 0.0

    min_mesh_per_frame = [
        min(lz, rz) for lz, rz in zip(left_sole_zs_mesh, right_sole_zs_mesh)
    ] if (left_sole_zs_mesh and right_sole_zs_mesh) else []

    if motion_exp and motion_exp.get("jump_segments"):
        for js in motion_exp["jump_segments"]:
            tf = max(0, int(js.get("takeoff_frame", 0)))
            lf = min(len(min_foot_per_frame) - 1, int(js.get("landing_frame", len(min_foot_per_frame) - 1)))
            if lf >= tf and min_foot_per_frame:
                seg_foot = min_foot_per_frame[tf: lf + 1]
                seg_root = root_zs[tf: lf + 1]
                seg_mesh = min_mesh_per_frame[tf: lf + 1] if len(min_mesh_per_frame) > lf else []
                peak_rel_idx = max(range(len(seg_root)), key=lambda k: seg_root[k])
                mesh_peak = round(max(seg_mesh), 4) if seg_mesh else None
                jump_segment_checks.append({
                    "jump_id": js.get("jump_id"),
                    "ref_takeoff_frame": tf,
                    "ref_apex_frame": js.get("apex_frame"),
                    "ref_landing_frame": lf,
                    "fbx_peak_root_frame": tf + peak_rel_idx,
                    "fbx_peak_root_z_m": round(max(seg_root), 4),
                    "fbx_jump_elevation_m": round(max(seg_root) - baseline_root_z, 4),
                    "fbx_peak_both_feet_clearance_m": round(max(seg_foot), 4),
                    "fbx_peak_mesh_sole_clearance_m": mesh_peak,
                    "both_feet_left_floor": (mesh_peak > 0.02) if mesh_peak is not None else (max(seg_foot) > 0.02),
                })

    # Optional GLB / .blend sidecar checks
    glb_check = _check_glb(glb_path) if glb_path else None
    blend_check = _check_blend(blend_path) if blend_path else None
    if glb_check and not glb_check["pass"]:
        failures.append(f"GLB check failed: {glb_check}")
    if blend_check and not blend_check["pass"]:
        failures.append(f"Blend check failed: {blend_check}")

    checks = {
        "single_armature": len(armatures) == 1,
        "exact_16_r15_bones": (len(actual_hierarchy) == 16 and len(missing_bones) == 0 and len(extra_bones) == 0),
        "hierarchy_exact": len(hierarchy_mismatches) == 0,
        "no_mixamo_or_leaf_bones": len(mixamo_bones) == 0 and len(leaf_like_bones) == 0 and len(extra_bones) == 0,
        "single_clean_action": actions_count == 1 and action is not None,
        "all_16_bones_animated": len(bones_missing_tracks) == 0 and len(bones_missing_rotation) == 0 and root_has_location,
        "no_unknown_bone_tracks": len(unknown_track_bones) == 0,
        "duration_under_10s": duration_under_10s,
        "motion_json_fps_and_frames_match": (
            True if motion_match is None else (motion_match["fps_match"] and motion_match["frame_count_match"])
        ),
        "zero_nan_inf": total_nan == 0 and total_inf == 0,
        "zero_scale_drift": max_scale_drift < SCALE_DRIFT_LIMIT,
        "zero_limb_stretching": max_limb_length_drift_m < LIMB_LENGTH_DRIFT_LIMIT_M,
        "no_abnormal_rotation_flips": len(abnormal_rotation_flips) == 0,
        "within_floor_penetration_bounds": max_floor_penetration_m <= FLOOR_PENETRATION_LIMIT_M,
        "glb_valid": True if glb_check is None else glb_check["pass"],
        "blend_valid": True if blend_check is None else blend_check["pass"],
    }

    overall_pass = all(checks.values()) and len(failures) == 0

    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "blender_version": bpy.app.version_string,
        "fbx_file": fbx_abs,
        "fbx_bytes": os.path.getsize(fbx_abs),
        "armature_name": arm.name,
        "mesh_count": len(meshes),
        "bone_count": len(actual_hierarchy),
        "missing_bones": missing_bones,
        "extra_bones": extra_bones,
        "mixamo_bones": mixamo_bones,
        "leaf_like_bones": leaf_like_bones,
        "hierarchy_mismatches": hierarchy_mismatches,
        "bones_missing_tracks": bones_missing_tracks,
        "bones_missing_rotation": bones_missing_rotation,
        "root_has_location_track": root_has_location,
        "unknown_track_bones": sorted(unknown_track_bones),
        "fcurve_rotation_modes": sorted(fcurve_rot_modes),
        "action_name": action.name,
        "actions_count": actions_count,
        "fcurves_count": len(action.fcurves),
        "total_keyframes": total_keyframes,
        "frame_range": [f_start, f_end],
        "frame_count": frame_count,
        "fps": fps_num,
        "fps_base": fps_base,
        "effective_fps": round(effective_fps, 4),
        "duration_sec": round(duration_sec, 4),
        "duration_under_10s": duration_under_10s,
        "motion_data_match": motion_match,
        "nan_values": total_nan,
        "inf_values": total_inf,
        "nan_keyframe_values": nan_keyframe_count,
        "nan_pose_values": nan_pose_count,
        "max_scale_drift": round(max_scale_drift, 6),
        "per_bone_scale_drift": per_bone_scale_drift,
        "max_limb_length_drift_m": round(max_limb_length_drift_m, 6),
        "rotation_continuity": {
            "flip_threshold_deg": flip_threshold_deg,
            "advisory_threshold_deg": HIGH_VELOCITY_ADVISORY_DEG,
            "overall_max_jump_deg": round(max(max_frame_jump_deg.values(), default=0.0), 2),
            "max_frame_to_frame_jump_deg": max_frame_jump_deg,
            "max_jump_frame_idx_per_bone": max_frame_jump_at,
            "abnormal_rotation_flips": abnormal_rotation_flips,
            "high_velocity_jumps_gt_45deg_count": len(high_velocity_jumps_gt_45deg),
            "high_velocity_jumps_gt_45deg_sample": high_velocity_jumps_gt_45deg[:10],
        },
        "root_world_analysis_blender_zup": {
            "rest_root_z_m": round(rest_root_z, 4),
            "grounded_median_root_z_m": round(baseline_root_z, 4),
            "root_world_range_xyz": {
                "x": root_x_range,
                "y": root_y_range,
                "z": root_z_range,
            },
            "root_span_xyz_m": {
                "dx": round(root_x_range[1] - root_x_range[0], 4),
                "dy": round(root_y_range[1] - root_y_range[0], 4),
                "dz": round(root_z_range[1] - root_z_range[0], 4),
            },
            "max_horizontal_radial_drift_m": round(max_horiz_drift_m, 4),
            "start_to_end_horizontal_offset_m": round(start_to_end_horiz_m, 4),
            "jump_elevation_above_rest_m": round(jump_elevation_above_rest_m, 4),
            "jump_elevation_above_grounded_median_m": round(jump_elevation_above_baseline_m, 4),
        },
        "floor_and_jump_bounds": {
            "foot_sole_offset_m": round(foot_sole_offset, 4),
            "min_foot_sole_z_m": round(min_foot_sole_z, 4),
            "max_both_feet_clearance_z_m": round(max_min_foot_sole_z, 4),
            "max_floor_penetration_m": round(max_floor_penetration_m, 4),
            "floor_penetration_threshold_m": FLOOR_PENETRATION_LIMIT_M,
            "floor_penetration_frames": floor_penetration_frames,
            "planted_floating_frames_gt_4cm": (
                planted_floating_frames_mesh
                if planted_floating_frames_mesh is not None
                else planted_floating_frames_bone
            ) if (motion_exp and motion_exp.get("foot_contacts")) else None,
            "ankle_head_planted_floating_frames_gt_4cm": (
                planted_floating_frames_bone if (motion_exp and motion_exp.get("foot_contacts")) else None
            ),
            "mesh_foot_bounds": mesh_floor_info,
            "jump_segment_checks": jump_segment_checks,
        },
        "sidecar_checks": {
            "glb": glb_check,
            "blend": blend_check,
        },
        "checks": checks,
        "warnings": warnings,
        "failures": failures,
        "overall_pass": overall_pass,
    }
    return report


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    parser = argparse.ArgumentParser(description="Validate Roblox R15 Emote #23 FBX via headless Blender re-import.")
    parser.add_argument("--fbx", required=True, help="Path to exported emote.fbx")
    parser.add_argument(
        "--out-json",
        default="/home/antigravity/r15_emote23_project/validation/fbx_validation.json",
        help="Output JSON validation report path",
    )
    parser.add_argument("--motion-json", default=None, help="Optional motion_data.json for FPS/frame/jump/contact cross-checks")
    parser.add_argument("--glb", default=None, help="Optional emote.glb to verify glTF 2.0 binary header")
    parser.add_argument("--blend", default=None, help="Optional emote.blend to verify Blender file header")
    parser.add_argument("--flip-threshold-deg", type=float, default=ABNORMAL_ROTATION_FLIP_DEG)
    parser.add_argument("--allow-fail", action="store_true", help="Exit 0 even if validation fails (still sets overall_pass=false)")
    args = parser.parse_args(argv)

    rep = validate_fbx(
        fbx_path=args.fbx,
        motion_json_path=args.motion_json,
        glb_path=args.glb,
        blend_path=args.blend,
        flip_threshold_deg=args.flip_threshold_deg,
    )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    print("QC_REPORT_BEGIN")
    print(json.dumps(rep, indent=2))
    print("QC_REPORT_END")

    if not rep["overall_pass"] and not args.allow_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
