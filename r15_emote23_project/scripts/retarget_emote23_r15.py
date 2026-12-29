#!/usr/bin/env python3
"""
Roblox R15 Emote #23 Retargeting & Export Script (Headless Blender 4.0.2).

Upgrades retarget_emote_r15_v2.py for athletic dance with jumps, leg openings,
knee lifts, torso sway/tilt, independent shoulders, cap/sunglasses-aware head
tracking, and fast arm swings:

1. Verified 16-Bone Roblox R15 Hierarchy & Fixed Bone Lengths:
   - Exact Roblox R15 bone names, parent-child links, and level foot rest pose
     (FOOT_SOLE_OFFSET = 0.04m -> sole bottom at Z = 0.000m).
   - Zero bone scale animation (no limb stretching).
   - Quaternion continuity (hemisphere alignment, no gimbal flips) with local
     rotations relative to parent & rest pose.
2. Jump-Aware & Contact-Aware Grounding (CRITICAL UPGRADE):
   - Reads per-frame `foot_contacts` ({left_state, right_state, left_planted,
     right_planted, phase}), `pelvis_height_norm`, and `jump_segments`.
   - When either foot is classified "planted", seats the planted foot cleanly
     at Z = 0.000m (zero floor penetration, zero floating) and applies
     planted-foot XY anti-slide ONLY during planted spans.
   - During airborne/jump phases (takeoff -> ascent -> apex -> descent), lets
     HumanoidRootPart world Z rise smoothly following camera-compensated
     `pelvis_height_norm` scaled to R15 torso height (0.50m) with C1 boundary
     matching at takeoff and landing, preserving landing shock absorption
     (knee bend + pelvis drop) and guaranteeing zero floor penetration.
   - Transforms world-space root translation into HumanoidRootPart local space
     via `rest_rot["HumanoidRootPart"].transposed() @ world_vec`.
3. Camera-Compensated Root X/Y Sway & Weight Shift:
   - Uses `camera_motion` ({dx_px, dy_px, scale_ratio, bg_inliers}) to remove
     camera pan/zoom from hip X travel while preserving genuine dance hip sway
     and weight shifts inside Roblox-safe origin bounds.
4. Confidence-Aware Head (Cap/Sunglasses), Torso, Arm & Leg Retargeting:
   - True anatomical head basis (l_ear -> r_ear, nose - ear_mid) weighting eye
     contribution by eye confidence so black cap/sunglasses never corrupt pitch.
   - Independent LowerTorso (pelvis roll + hip yaw + partial lean) & UpperTorso
     (shoulder roll + chest counter-twist + torso tilt).
   - Expressive legs & wide leg openings / high knee lifts with plantarflexion
     when stepping/airborne and flat sole leveling when planted.
   - Adaptive zero-phase SLERP smoothing scaled by BOTH angular velocity AND
     landmark confidence/status so crisp dance hits & fast arm swings stay sharp.
   - R15 blocky-proportion arm clearance solver against Head & UpperTorso.
5. Roblox-Compliant FBX + GLB + .blend Export:
   - add_leaf_bones=False, bake_anim=True, axis_forward="-Z", axis_up="Y",
     global_scale=1.0, single clean action "RobloxR15_Emote".
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

if "/usr/lib/python3/dist-packages" not in sys.path and os.path.isdir("/usr/lib/python3/dist-packages"):
    sys.path.append("/usr/lib/python3/dist-packages")

import bpy
from mathutils import Matrix, Quaternion, Vector

LM = {
    "nose": 0,
    "left_eye": 2,
    "right_eye": 5,
    "left_ear": 7,
    "right_ear": 8,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_pinky": 17,
    "right_pinky": 18,
    "left_index": 19,
    "right_index": 20,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
    "left_foot_index": 31,
    "right_foot_index": 32,
}

# Standard verified 16-bone Roblox R15 hierarchy (matching validate_fbx & preview BOX_SPECS)
# (name, parent, head_xyz, tail_xyz, rest_z_hint, box_scale_xyz, color_rgba)
R15_BONES = [
    ("HumanoidRootPart", None,               ( 0.00,  0.00, 0.96), ( 0.00,  0.00, 1.10), (0, -1, 0), None, None),
    ("LowerTorso",       "HumanoidRootPart", ( 0.00,  0.00, 0.96), ( 0.00,  0.00, 1.14), (0, -1, 0), (0.38, 0.21, 0.18), (0.14, 0.16, 0.22, 1.0)),
    ("UpperTorso",       "LowerTorso",       ( 0.00,  0.00, 1.14), ( 0.00,  0.00, 1.50), (0, -1, 0), (0.42, 0.23, 0.35), (0.18, 0.48, 0.88, 1.0)),
    ("Head",             "UpperTorso",       ( 0.00,  0.00, 1.50), ( 0.00,  0.00, 1.76), (0, -1, 0), (0.24, 0.24, 0.24), (0.95, 0.80, 0.52, 1.0)),

    ("LeftUpperArm",     "UpperTorso",       ( 0.26,  0.00, 1.46), ( 0.26,  0.00, 1.18), (0, -1, 0), (0.15, 0.15, 0.27), (0.18, 0.48, 0.88, 1.0)),
    ("LeftLowerArm",     "LeftUpperArm",     ( 0.26,  0.00, 1.18), ( 0.26,  0.00, 0.92), (0, -1, 0), (0.13, 0.13, 0.25), (0.95, 0.80, 0.52, 1.0)),
    ("LeftHand",         "LeftLowerArm",     ( 0.26,  0.00, 0.92), ( 0.26,  0.00, 0.80), (0, -1, 0), (0.12, 0.12, 0.11), (0.95, 0.80, 0.52, 1.0)),

    ("RightUpperArm",    "UpperTorso",       (-0.26,  0.00, 1.46), (-0.26,  0.00, 1.18), (0, -1, 0), (0.15, 0.15, 0.27), (0.18, 0.48, 0.88, 1.0)),
    ("RightLowerArm",    "RightUpperArm",    (-0.26,  0.00, 1.18), (-0.26,  0.00, 0.92), (0, -1, 0), (0.13, 0.13, 0.25), (0.95, 0.80, 0.52, 1.0)),
    ("RightHand",        "RightLowerArm",    (-0.26,  0.00, 0.92), (-0.26,  0.00, 0.80), (0, -1, 0), (0.12, 0.12, 0.11), (0.95, 0.80, 0.52, 1.0)),

    ("LeftUpperLeg",     "LowerTorso",       ( 0.11,  0.00, 0.96), ( 0.11,  0.00, 0.52), (0, -1, 0), (0.17, 0.17, 0.43), (0.14, 0.16, 0.22, 1.0)),
    ("LeftLowerLeg",     "LeftUpperLeg",     ( 0.11,  0.00, 0.52), ( 0.11,  0.00, 0.06), (0, -1, 0), (0.15, 0.15, 0.44), (0.14, 0.16, 0.22, 1.0)),
    ("LeftFoot",         "LeftLowerLeg",     ( 0.11,  0.00, 0.04), ( 0.11, -0.16, 0.04), (0,  0, 1), (0.15, 0.23, 0.08), (0.28, 0.30, 0.36, 1.0)),

    ("RightUpperLeg",    "LowerTorso",       (-0.11,  0.00, 0.96), (-0.11,  0.00, 0.52), (0, -1, 0), (0.17, 0.17, 0.43), (0.14, 0.16, 0.22, 1.0)),
    ("RightLowerLeg",    "RightUpperLeg",    (-0.11,  0.00, 0.52), (-0.11,  0.00, 0.06), (0, -1, 0), (0.15, 0.15, 0.44), (0.14, 0.16, 0.22, 1.0)),
    ("RightFoot",        "RightLowerLeg",    (-0.11,  0.00, 0.04), (-0.11, -0.16, 0.04), (0,  0, 1), (0.15, 0.23, 0.08), (0.28, 0.30, 0.36, 1.0)),
]

# Anatomical local-angle limits suited for athletic dance (overhead arms, wide open-leg jumps, high knee lifts)
MAX_LOCAL_ANGLE_DEG = {
    "LowerTorso": 45.0,
    "UpperTorso": 50.0,
    "Head": 76.0,
    "LeftUpperArm": 172.0,
    "RightUpperArm": 172.0,
    "LeftLowerArm": 152.0,
    "RightLowerArm": 152.0,
    "LeftHand": 65.0,
    "RightHand": 65.0,
    "LeftUpperLeg": 130.0,
    "RightUpperLeg": 130.0,
    "LeftLowerLeg": 138.0,
    "RightLowerLeg": 138.0,
    "LeftFoot": 42.0,
    "RightFoot": 42.0,
}

# Landmarks governing each bone's tracking confidence for adaptive SLERP & spike caps
BONE_CONF_LANDMARKS = {
    "HumanoidRootPart": (23, 24),
    "LowerTorso": (23, 24, 11, 12),
    "UpperTorso": (11, 12, 23, 24),
    "Head": (0, 7, 8),
    "LeftUpperArm": (11, 13),
    "LeftLowerArm": (13, 15),
    "LeftHand": (15, 19, 17),
    "RightUpperArm": (12, 14),
    "RightLowerArm": (14, 16),
    "RightHand": (16, 20, 18),
    "LeftUpperLeg": (23, 25),
    "LeftLowerLeg": (25, 27),
    "LeftFoot": (27, 29, 31),
    "RightUpperLeg": (24, 26),
    "RightLowerLeg": (26, 28),
    "RightFoot": (28, 30, 32),
}

FOOT_SOLE_OFFSET = 0.04  # Foot bone at z=0.04, box thickness=0.08 -> sole bottom at z=0.000m
R15_TORSO_HEIGHT = 0.50  # Rest hip (0.96m) to shoulder (1.46m) = 0.50m (1.0 THU in R15 space)
AIRBORNE_PHASES = {"takeoff", "ascent", "apex", "descent"}


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def safe_norm(v: Vector, fallback: Vector) -> Vector:
    return fallback.normalized() if v.length < 1e-6 else v.normalized()


def basis_from_y_and_z_hint(y_vec: Vector, z_hint: Vector, fallback_z: Vector = Vector((0, -1, 0))) -> Matrix:
    """Columns [X, Y, Z] right-handed with Y aligned to y_vec, Z closest to z_hint."""
    y = safe_norm(y_vec, Vector((0, 0, 1)))
    z_proj = z_hint - y * z_hint.dot(y)
    if z_proj.length < 1e-5:
        z_proj = fallback_z - y * fallback_z.dot(y)
    if z_proj.length < 1e-5:
        alt = Vector((1, 0, 0)) if abs(y.x) < 0.9 else Vector((0, 1, 0))
        z_proj = alt - y * alt.dot(y)
    z = z_proj.normalized()
    x = y.cross(z).normalized()
    z = x.cross(y).normalized()
    return Matrix((
        (x.x, y.x, z.x),
        (x.y, y.y, z.y),
        (x.z, y.z, z.z),
    ))


def basis_from_x_and_z(x_vec: Vector, z_hint: Vector) -> Matrix:
    """
    Right-handed basis [X, Y, Z] prioritizing X (anatomical Left axis, e.g. ear-to-ear
    or shoulder-to-shoulder) and Z (Front axis), solving Y (Up) = Z x X.
    Preserves exact roll AND yaw simultaneously.
    """
    x = safe_norm(x_vec, Vector((1, 0, 0)))
    z_proj = z_hint - x * z_hint.dot(x)
    if z_proj.length < 1e-5:
        z_proj = Vector((0, -1, 0)) - x * Vector((0, -1, 0)).dot(x)
    if z_proj.length < 1e-5:
        alt = Vector((0, 0, 1)) if abs(x.z) < 0.9 else Vector((0, -1, 0))
        z_proj = alt - x * alt.dot(x)
    z = z_proj.normalized()
    y = z.cross(x).normalized()
    z = x.cross(y).normalized()
    return Matrix((
        (x.x, y.x, z.x),
        (x.y, y.y, z.y),
        (x.z, y.z, z.z),
    ))


def basis_from_z_and_x_hint(z_vec: Vector, x_hint: Vector) -> Matrix:
    """
    Right-handed basis [X, Y, Z] prioritizing Z (anatomical Front gaze axis)
    and orthogonalizing X (anatomical Left axis) against Z, solving Y (Up) = Z x X.
    Identical to basis_from_x_and_z when x and z are orthogonal, and preserves true
    gaze pitch even when monocular ear depth skews ear-to-ear during sharp head turns.
    """
    z = safe_norm(z_vec, Vector((0, -1, 0)))
    x_proj = x_hint - z * x_hint.dot(z)
    if x_proj.length < 1e-5:
        x_proj = Vector((1, 0, 0)) - z * Vector((1, 0, 0)).dot(z)
    if x_proj.length < 1e-5:
        alt = Vector((0, 0, 1)) if abs(z.z) < 0.9 else Vector((1, 0, 0))
        x_proj = alt - z * alt.dot(z)
    x = x_proj.normalized()
    y = z.cross(x).normalized()
    x = y.cross(z).normalized()
    return Matrix((
        (x.x, y.x, z.x),
        (x.y, y.y, z.y),
        (x.z, y.z, z.z),
    ))


def clamp_quaternion(q: Quaternion, max_deg: float) -> Quaternion:
    q = q.normalized()
    if q.w < 0:
        q = -q
    angle_deg = math.degrees(q.angle)
    if angle_deg > max_deg and angle_deg > 1e-4:
        return Quaternion(q.axis, math.radians(max_deg)).normalized()
    return q


def mp_to_blender(pt) -> Vector:
    # Right-handed +90 deg X rotation: (+X subject-left, +Y back, +Z up; facing -Y)
    return Vector((float(pt[0]), float(pt[2]), -float(pt[1])))


def make_material(name: str, rgba: tuple[float, float, float, float]):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = 0.45
    return mat


def build_r15_rig(save_rest_rig: str | None = None):
    bpy.ops.wm.read_factory_settings(use_empty=True)

    arm_data = bpy.data.armatures.new("RobloxR15_Armature")
    arm_obj = bpy.data.objects.new("RobloxR15", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj

    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones = {}
    for name, parent_name, head, tail, z_hint, _, _ in R15_BONES:
        eb = arm_data.edit_bones.new(name)
        eb.head = Vector(head)
        eb.tail = Vector(tail)
        eb.align_roll(Vector(z_hint))
        if parent_name:
            eb.parent = edit_bones[parent_name]
            eb.use_connect = False
        edit_bones[name] = eb

    bpy.ops.object.mode_set(mode="OBJECT")

    rest_rot: dict[str, Matrix] = {}
    for b in arm_data.bones:
        rest_rot[b.name] = b.matrix_local.to_3x3().normalized()

    mat_cache = {}
    visor_mat = make_material("Visor_Mat", (0.08, 0.10, 0.14, 1.0))

    for name, _, head, tail, _, box_scale, color in R15_BONES:
        if box_scale is None:
            continue
        mid = (Vector(head) + Vector(tail)) * 0.5
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=mid)
        mesh_obj = bpy.context.active_object
        mesh_obj.name = name + "_Geo"
        mesh_obj.scale = box_scale
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

        bev = mesh_obj.modifiers.new(name="Bevel", type="BEVEL")
        bev.width = 0.014
        bev.segments = 2
        bpy.ops.object.modifier_apply(modifier="Bevel")

        if color not in mat_cache:
            mat_cache[color] = make_material(f"Mat_{len(mat_cache)}", color)
        mesh_obj.data.materials.append(mat_cache[color])

        vg = mesh_obj.vertex_groups.new(name=name)
        vg.add([v.index for v in mesh_obj.data.vertices], 1.0, "REPLACE")
        mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
        mod.object = arm_obj
        mesh_obj.parent = arm_obj

        if name == "Head":
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, -0.125, 1.64))
            visor = bpy.context.active_object
            visor.name = "Head_FaceVisor"
            visor.scale = (0.16, 0.025, 0.065)
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            visor.data.materials.append(visor_mat)
            vg_v = visor.vertex_groups.new(name="Head")
            vg_v.add([v.index for v in visor.data.vertices], 1.0, "REPLACE")
            mod_v = visor.modifiers.new(name="Armature", type="ARMATURE")
            mod_v.object = arm_obj
            visor.parent = arm_obj

    if save_rest_rig:
        Path(save_rest_rig).parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(save_rest_rig))

    return arm_obj, rest_rot


def status_multiplier(status: str | None) -> float:
    if status == "detected" or status is None:
        return 1.0
    if status == "interpolated":
        return 0.85
    if status == "reconstructed":
        return 0.55
    return 0.75


def normalize_foot_contacts(data: dict, frame_count: int) -> list[dict]:
    """
    Parse extended motion_data.json foot_contacts safely with backwards-compatible fallback.
    """
    raw = data.get("foot_contacts")
    out: list[dict] = []
    if isinstance(raw, list) and len(raw) >= frame_count:
        for t in range(frame_count):
            entry = raw[t]
            if isinstance(entry, dict):
                l_state = str(entry.get("left_state", "planted" if entry.get("left_planted", True) else "stepping"))
                r_state = str(entry.get("right_state", "planted" if entry.get("right_planted", True) else "stepping"))
                l_pl = bool(entry.get("left_planted", l_state == "planted"))
                r_pl = bool(entry.get("right_planted", r_state == "planted"))
                phase = str(entry.get("phase", "grounded"))
                out.append({
                    "left_state": l_state,
                    "right_state": r_state,
                    "left_planted": l_pl,
                    "right_planted": r_pl,
                    "phase": phase,
                })
            elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                l_pl = bool(entry[0])
                r_pl = bool(entry[1])
                out.append({
                    "left_state": "planted" if l_pl else "stepping",
                    "right_state": "planted" if r_pl else "stepping",
                    "left_planted": l_pl,
                    "right_planted": r_pl,
                    "phase": "grounded" if (l_pl or r_pl) else "apex",
                })
            else:
                out.append({
                    "left_state": "planted", "right_state": "planted",
                    "left_planted": True, "right_planted": True, "phase": "grounded",
                })
        return out

    # Fallback when foot_contacts absent: mark grounded unless jump_segments marks airborne
    for _ in range(frame_count):
        out.append({
            "left_state": "planted", "right_state": "planted",
            "left_planted": True, "right_planted": True, "phase": "grounded",
        })
    for js in data.get("jump_segments", []) or []:
        tk = int(js.get("takeoff_frame", -1))
        ap = int(js.get("apex_frame", -1))
        ld = int(js.get("landing_frame", -1))
        pr = int(js.get("prep_frame", tk))
        rc = int(js.get("recovery_frame", ld))
        if 0 <= tk < ld < frame_count:
            for t in range(max(0, pr), tk):
                out[t]["phase"] = "preparation"
            for t in range(tk, ld):
                if t == tk:
                    ph = "takeoff"
                elif t == ap:
                    ph = "apex"
                elif t < ap:
                    ph = "ascent"
                else:
                    ph = "descent"
                out[t] = {
                    "left_state": "airborne", "right_state": "airborne",
                    "left_planted": False, "right_planted": False, "phase": ph,
                }
            out[ld]["phase"] = "landing"
            for t in range(ld + 1, min(frame_count, rc + 1)):
                out[t]["phase"] = "recovery"
    return out


def compute_camera_compensated_sway(
    data: dict,
    img_lms: list,
    frame_count: int,
    cam_comp_scale: float = 1.0,
    cam_comp_sign: float = -1.0,
    max_sway_x: float = 0.32,
) -> tuple[list[float], list[float]]:
    """
    Compute camera-compensated lateral hip sway (meters in Blender +X) and
    detrended vertical shoulder bounce signal.
    Removes camera pan (`dx_px`) and normalizes by apparent torso pixel height
    (removing zoom scale distortion), with gentle leaky recentering so the
    avatar stays near Roblox origin while keeping real athletic sway & hops.
    """
    res = data.get("source_resolution", [1080, 1920])
    if isinstance(res, dict):
        vid_w = float(res.get("width", 1080))
        vid_h = float(res.get("height", 1920))
    elif isinstance(res, (list, tuple)) and len(res) >= 2:
        vid_w = float(res[0])
        vid_h = float(res[1])
    else:
        vid_w, vid_h = 1080.0, 1920.0

    cam_list = data.get("camera_motion")
    has_cam = isinstance(cam_list, list) and len(cam_list) >= frame_count and cam_comp_scale != 0.0

    hip_x_px = []
    sh_y_norm = []
    torso_px = []
    for t in range(frame_count):
        im = img_lms[t]
        hx = 0.5 * (float(im[LM["left_hip"]][0]) + float(im[LM["right_hip"]][0])) * vid_w
        hy = 0.5 * (float(im[LM["left_hip"]][1]) + float(im[LM["right_hip"]][1])) * vid_h
        sx = 0.5 * (float(im[LM["left_shoulder"]][0]) + float(im[LM["right_shoulder"]][0])) * vid_w
        sy = 0.5 * (float(im[LM["left_shoulder"]][1]) + float(im[LM["right_shoulder"]][1])) * vid_h
        hip_x_px.append(hx)
        sh_y_norm.append(sy / max(vid_h, 1.0))
        torso_px.append(max(25.0, math.hypot(sx - hx, sy - hy)))

    # Median torso height for stable normalization
    sorted_th = sorted(torso_px)
    med_th = sorted_th[len(sorted_th) // 2]

    # Detrended shoulder Y bounce (local 25-frame average) for occluded-leg groove fallback
    bounce_series = []
    for t in range(frame_count):
        lo, hi = max(0, t - 12), min(frame_count, t + 13)
        local_avg = sum(sh_y_norm[lo:hi]) / (hi - lo)
        bounce_series.append(sh_y_norm[t] - local_avg)

    root_x_comp = data.get("root_x_comp_norm")
    has_root_x_comp = isinstance(root_x_comp, list) and len(root_x_comp) >= frame_count and cam_comp_scale != 0.0

    if has_root_x_comp:
        # Directly use @tracker's RANSAC partial-affine homography-compensated lateral root position
        # (removes BOTH camera pan dx_px AND cameraman zoom/walk-back scale_ratio!)
        vals = [float(root_x_comp[t]) * R15_TORSO_HEIGHT * cam_comp_scale for t in range(frame_count)]
        mean_sw = sum(vals) / max(frame_count, 1)
        sway_raw = [clamp(v - mean_sw, -max_sway_x, max_sway_x) for v in vals]
    elif has_cam:
        # Differential integration removing background pan per frame + gentle leaky recentering
        sway_raw = [0.0] * frame_count
        pos_m = 0.0
        for t in range(1, frame_count):
            cm = cam_list[t] if isinstance(cam_list[t], dict) else {}
            dx_px = float(cm.get("dx_px", 0.0))
            inliers = int(cm.get("bg_inliers", 0))
            bg_w = cam_comp_scale if inliers >= 8 else 0.0
            d_hip_px = hip_x_px[t] - hip_x_px[t - 1]
            d_comp_px = d_hip_px + cam_comp_sign * bg_w * dx_px
            th_t = 0.5 * (torso_px[t] + torso_px[t - 1])
            d_m = clamp((d_comp_px / max(th_t, 0.5 * med_th)) * R15_TORSO_HEIGHT, -0.10, 0.10)
            pos_m = pos_m * 0.988 + d_m
            sway_raw[t] = clamp(pos_m, -max_sway_x, max_sway_x)
        mean_sw = sum(sway_raw) / max(frame_count, 1)
        sway_raw = [clamp(v - mean_sw, -max_sway_x, max_sway_x) for v in sway_raw]
    else:
        ref_hip_px = sum(hip_x_px[:min(20, frame_count)]) / min(20, frame_count)
        sway_raw = [
            clamp(((hip_x_px[t] - ref_hip_px) / med_th) * R15_TORSO_HEIGHT * 0.75, -max_sway_x, max_sway_x)
            for t in range(frame_count)
        ]

    # 4-pass zero-phase binomial smoothing for silky root X acceleration
    sway_smooth = list(sway_raw)
    for _ in range(4):
        nxt = [sway_smooth[0]]
        for t in range(1, frame_count - 1):
            nxt.append(0.25 * sway_smooth[t - 1] + 0.5 * sway_smooth[t] + 0.25 * sway_smooth[t + 1])
        nxt.append(sway_smooth[-1])
        sway_smooth = nxt

    return sway_smooth, bounce_series


def compute_frame_targets(
    pts: list[Vector],
    vis: list[float],
    lm_status: list[str] | None,
    bounce_signal: float,
    sway_signal: float,
    foot_contact: dict,
) -> tuple[dict[str, Matrix], dict[str, float]]:
    l_hip, r_hip = pts[LM["left_hip"]], pts[LM["right_hip"]]
    l_sh, r_sh = pts[LM["left_shoulder"]], pts[LM["right_shoulder"]]
    l_elb, r_elb = pts[LM["left_elbow"]], pts[LM["right_elbow"]]
    l_wri, r_wri = pts[LM["left_wrist"]], pts[LM["right_wrist"]]
    l_idx, r_idx = pts[LM["left_index"]], pts[LM["right_index"]]
    l_pnk, r_pnk = pts[LM["left_pinky"]], pts[LM["right_pinky"]]
    l_kne, r_kne = pts[LM["left_knee"]], pts[LM["right_knee"]]
    l_ank, r_ank = pts[LM["left_ankle"]], pts[LM["right_ankle"]]
    l_hee, r_hee = pts[LM["left_heel"]], pts[LM["right_heel"]]
    l_toe, r_toe = pts[LM["left_foot_index"]], pts[LM["right_foot_index"]]
    nose = pts[LM["nose"]]
    l_eye, r_eye = pts[LM["left_eye"]], pts[LM["right_eye"]]
    l_ear, r_ear = pts[LM["left_ear"]], pts[LM["right_ear"]]

    def eff_vis(idx: int) -> float:
        st = lm_status[idx] if (lm_status and idx < len(lm_status)) else None
        return clamp(float(vis[idx]) * status_multiplier(st), 0.0, 1.0)

    hip_mid = (l_hip + r_hip) * 0.5
    sh_mid = (l_sh + r_sh) * 0.5
    ear_mid = (l_ear + r_ear) * 0.5
    eye_mid = (l_eye + r_eye) * 0.5

    # --- 1. Independent Pelvis (LowerTorso) & Chest (UpperTorso) Frames ---
    hip_left = safe_norm(l_hip - r_hip, Vector((1, 0, 0)))
    sh_left = safe_norm(l_sh - r_sh, hip_left)
    torso_up = safe_norm(sh_mid - hip_mid, Vector((0, 0, 1)))

    hip_front = safe_norm(hip_left.cross(torso_up), Vector((0, -1, 0)))
    sh_front = safe_norm(sh_left.cross(torso_up), hip_front)

    # HumanoidRootPart: upright (+Z up), horizontal yaw following pelvis
    root_front = safe_norm(Vector((hip_front.x, hip_front.y, 0.0)), Vector((0, -1, 0)))
    r_root = basis_from_y_and_z_hint(Vector((0, 0, 1)), root_front)

    # LowerTorso: pelvic lateral roll + hip yaw + 65% of forward/back torso pitch
    pelvis_front = safe_norm(hip_front * 0.65 + root_front * 0.35, root_front)
    r_lower_torso = basis_from_x_and_z(hip_left, pelvis_front)

    # UpperTorso: full shoulder roll + independent chest counter-twist + torso tilt
    r_upper_torso = basis_from_x_and_z(sh_left, sh_front)

    # --- 2. Cap & Sunglasses Confidence-Aware Anatomical Head Basis ---
    w_ear = min(eff_vis(LM["left_ear"]), eff_vis(LM["right_ear"]))
    w_nose = eff_vis(LM["nose"])
    w_eye = min(eff_vis(LM["left_eye"]), eff_vis(LM["right_eye"]))
    w_head = clamp((min(w_ear, w_nose) - 0.18) / 0.42, 0.0, 1.0)

    raw_head_left = safe_norm(l_ear - r_ear, sh_left)
    # Guard against ear inversion when head turns far or cap occludes an ear
    if raw_head_left.dot(sh_left) < -0.25:
        raw_head_left = sh_left
    head_left = safe_norm(raw_head_left * w_head + sh_left * (1.0 - w_head), sh_left)

    nose_fwd = safe_norm(nose - ear_mid, sh_front)
    eye_fwd = safe_norm(eye_mid - ear_mid, nose_fwd)
    # Remove ~13 deg upward anatomical bias of eyes relative to ears (calibrated at 0.23)
    eye_fwd_level = safe_norm(Vector((eye_fwd.x, eye_fwd.y, eye_fwd.z - 0.23)), nose_fwd)
    # Keep sunglasses-masked eyes gently weighted (max 12%) so nose-ear leads true gaze cleanly
    eye_blend = 0.12 * clamp((w_eye - 0.35) / 0.45, 0.0, 1.0)
    raw_head_fwd = safe_norm(nose_fwd * (1.0 - eye_blend) + eye_fwd_level * eye_blend, sh_front)
    raw_head_fwd = safe_norm(
        Vector((raw_head_fwd.x, raw_head_fwd.y, clamp(raw_head_fwd.z, -0.45, 0.50))),
        sh_front,
    )
    head_fwd = safe_norm(raw_head_fwd * w_head + sh_front * (1.0 - w_head), sh_front)
    r_head = basis_from_z_and_x_hint(head_fwd, head_left)

    # --- 3. Arms with Singularity-Safe C1 Pole Continuity & Confidence-Aware Wrists ---
    def limb_arm(
        sh: Vector, elb: Vector, wri: Vector, idx: Vector, pnk: Vector,
        torso_f: Vector, torso_u: Vector, torso_l: Vector,
        w_hand: float, side_sign: float,
    ):
        ua_dir = safe_norm(elb - sh, Vector((0, 0, -1)))
        la_dir = safe_norm(wri - elb, ua_dir)

        bend_hint = la_dir - ua_dir * la_dir.dot(ua_dir)
        bend_w = clamp((bend_hint.length - 0.12) * 0.90, 0.0, 0.55)
        if bend_w > 1e-4 and bend_hint.length > 1e-5:
            bh_n = bend_hint.normalized()
            dot_f = bh_n.dot(torso_f)
            if dot_f > 0.0:
                # Smooth C1 attenuation as bend plane rotates perpendicular to torso_f (zero 180-deg flips!)
                eff_w = bend_w * clamp(dot_f / 0.35, 0.0, 1.0)
                ua_z = safe_norm(bh_n * eff_w + torso_f * (1.0 - eff_w), torso_f)
            else:
                ua_z = torso_f
        else:
            ua_z = torso_f

        # Singularity-safe fallback when arm points directly forward toward camera
        arm_fallback_z = safe_norm(torso_u * 0.75 + torso_l * (side_sign * 0.35), Vector((0, 0, 1)))
        r_ua = basis_from_y_and_z_hint(ua_dir, ua_z, arm_fallback_z)
        ua_z_actual = Vector((r_ua[0][2], r_ua[1][2], r_ua[2][2]))

        r_la = basis_from_y_and_z_hint(la_dir, ua_z_actual, arm_fallback_z)
        la_z_actual = Vector((r_la[0][2], r_la[1][2], r_la[2][2]))

        hand_tip = (idx + pnk) * 0.5
        finger_w = 0.70 * clamp((w_hand - 0.25) / 0.45, 0.0, 1.0)
        if (hand_tip - wri).length > 0.03 and finger_w > 0.05:
            hand_dir = safe_norm((hand_tip - wri).normalized() * finger_w + la_dir * (1.0 - finger_w), la_dir)
        else:
            hand_dir = la_dir
        r_ha = basis_from_y_and_z_hint(hand_dir, la_z_actual, arm_fallback_z)
        return r_ua, r_la, r_ha

    w_lhand = min(eff_vis(LM["left_index"]), eff_vis(LM["left_pinky"]))
    w_rhand = min(eff_vis(LM["right_index"]), eff_vis(LM["right_pinky"]))
    r_lua, r_lla, r_lh = limb_arm(l_sh, l_elb, l_wri, l_idx, l_pnk, sh_front, torso_up, sh_left, w_lhand, +1.0)
    r_rua, r_rla, r_rh = limb_arm(r_sh, r_elb, r_wri, r_idx, r_pnk, sh_front, torso_up, sh_left, w_rhand, -1.0)

    # --- 4. Athletic Jump-Aware & Contact-Aware Legs ---
    def limb_leg(
        hip: Vector, kne: Vector, ank: Vector, hee: Vector, toe: Vector,
        hip_f: Vector, hip_l: Vector,
        v_kne: float, v_ank: float, is_planted: bool, is_airborne: bool, side_sign: float,
    ):
        # Sharp visibility ramp: keep 100% of real leg openings, knee lifts, & jump shapes when vis >= 0.44
        w_upper = clamp((v_kne - 0.14) / 0.30, 0.0, 1.0)
        w_lower = clamp((v_ank - 0.16) / 0.30, 0.0, 1.0)

        # Fallback groove stance ONLY when legs are heavily occluded/cropped
        knee_flex = clamp(0.13 + bounce_signal * 1.8, 0.06, 0.28)
        side_load = clamp(side_sign * sway_signal * 0.5, -0.08, 0.08)
        stance_fwd = safe_norm(Vector((hip_f.x, hip_f.y, 0.0)), Vector((0, -1, 0)))
        stance_out = safe_norm(Vector((hip_l.x, hip_l.y, 0.0)), Vector((1, 0, 0))) * (side_sign * 0.07 + side_load)

        recon_ul = safe_norm(Vector((0, 0, -1)) + stance_fwd * knee_flex + stance_out, Vector((0, 0, -1)))
        recon_ll = safe_norm(Vector((0, 0, -1)) - stance_fwd * (knee_flex * 0.85) - stance_out * 0.5, Vector((0, 0, -1)))

        raw_ul = safe_norm(kne - hip, recon_ul)
        ul_dir = safe_norm(raw_ul * w_upper + recon_ul * (1.0 - w_upper), recon_ul)

        raw_ll = safe_norm(ank - kne, recon_ll)
        ll_dir = safe_norm(raw_ll * w_lower + recon_ll * (1.0 - w_lower), recon_ll)

        # Knee bend plane gives accurate kneecap alignment during high knee lifts & open-leg jumps
        bend_back = ll_dir - ul_dir * ll_dir.dot(ul_dir)
        bend_w = clamp((bend_back.length - 0.12) * 1.05, 0.0, 0.65) * w_lower
        if bend_w > 1e-4 and bend_back.length > 1e-5:
            knee_f = (-bend_back).normalized()
            dot_f = knee_f.dot(hip_f)
            if dot_f > 0.0:
                eff_w = bend_w * clamp(dot_f / 0.35, 0.0, 1.0)
                ul_z = safe_norm(knee_f * eff_w + hip_f * (1.0 - eff_w), hip_f)
            else:
                ul_z = hip_f
        else:
            ul_z = hip_f

        r_ul = basis_from_y_and_z_hint(ul_dir, ul_z, hip_f)
        ul_z_actual = Vector((r_ul[0][2], r_ul[1][2], r_ul[2][2]))

        foot_fwd = safe_norm(toe - hee, ul_z_actual)
        if foot_fwd.dot(ul_z_actual) < 0.0:
            foot_fwd = ul_z_actual
        ll_z = safe_norm(foot_fwd * (0.45 * w_lower) + ul_z_actual * (1.0 - 0.45 * w_lower), ul_z_actual)
        r_ll = basis_from_y_and_z_hint(ll_dir, ll_z, ul_z_actual)

        # Foot orientation: flat sole when planted; natural ankle tilt/plantarflexion when stepping/airborne!
        flat_fwd = safe_norm(Vector((ul_z_actual.x, ul_z_actual.y, 0.0)), stance_fwd)
        raw_ft = safe_norm(toe - hee, flat_fwd)
        if raw_ft.dot(flat_fwd) < 0.20:
            raw_ft = flat_fwd

        if is_planted:
            # Keep planted foot sole flat against floor (<= ~6 deg pitch)
            z_lo, z_hi = -0.10, 0.10
            ft_blend = 0.45 * w_lower
        elif is_airborne:
            # Allow natural jump plantarflexion (downward toe point up to ~26 deg)
            z_lo, z_hi = -0.45, 0.32
            ft_blend = 0.72 * w_lower
        else:
            # Stepping foot: moderate tilt
            z_lo, z_hi = -0.32, 0.28
            ft_blend = 0.62 * w_lower

        raw_ft_clamped = safe_norm(Vector((raw_ft.x, raw_ft.y, clamp(raw_ft.z, z_lo, z_hi))), flat_fwd)
        ft_dir = safe_norm(raw_ft_clamped * ft_blend + flat_fwd * (1.0 - ft_blend), flat_fwd)
        r_ft = basis_from_y_and_z_hint(ft_dir, Vector((0, 0, 1)), Vector((0, 0, 1)))
        return r_ul, r_ll, r_ft

    l_pl = bool(foot_contact.get("left_planted", True))
    r_pl = bool(foot_contact.get("right_planted", True))
    l_air = foot_contact.get("left_state") == "airborne"
    r_air = foot_contact.get("right_state") == "airborne"

    r_lul, r_lll, r_lf = limb_leg(
        l_hip, l_kne, l_ank, l_hee, l_toe, hip_front, hip_left,
        eff_vis(LM["left_knee"]), eff_vis(LM["left_ankle"]), l_pl, l_air, +1.0,
    )
    r_rul, r_rll, r_rf = limb_leg(
        r_hip, r_kne, r_ank, r_hee, r_toe, hip_front, hip_left,
        eff_vis(LM["right_knee"]), eff_vis(LM["right_ankle"]), r_pl, r_air, -1.0,
    )

    targets = {
        "HumanoidRootPart": r_root,
        "LowerTorso": r_lower_torso,
        "UpperTorso": r_upper_torso,
        "Head": r_head,
        "LeftUpperArm": r_lua,
        "LeftLowerArm": r_lla,
        "LeftHand": r_lh,
        "RightUpperArm": r_rua,
        "RightLowerArm": r_rla,
        "RightHand": r_rh,
        "LeftUpperLeg": r_lul,
        "LeftLowerLeg": r_lll,
        "LeftFoot": r_lf,
        "RightUpperLeg": r_rul,
        "RightLowerLeg": r_rll,
        "RightFoot": r_rf,
    }

    bone_confs = {}
    for bname, lm_ids in BONE_CONF_LANDMARKS.items():
        bone_confs[bname] = sum(eff_vis(i) for i in lm_ids) / len(lm_ids)

    return targets, bone_confs


def solve_arm_clearance(arm_obj, side: str) -> bool:
    """
    Minimal smooth angular clearance push on UpperArm / LowerArm ONLY when
    the hand actually penetrates the blocky R15 Head or UpperTorso volume.
    Returns True if any clearance adjustment was applied.
    """
    ua_name = f"{side}UpperArm"
    la_name = f"{side}LowerArm"
    ha_name = f"{side}Hand"
    side_sign = 1.0 if side == "Left" else -1.0
    modified = False

    for _ in range(4):
        bpy.context.view_layer.update()
        pb_hd = arm_obj.pose.bones["Head"]
        pb_ut = arm_obj.pose.bones["UpperTorso"]
        pb_ua = arm_obj.pose.bones[ua_name]
        pb_la = arm_obj.pose.bones[la_name]
        pb_ha = arm_obj.pose.bones[ha_name]

        hd_m = (pb_hd.head + pb_hd.tail) * 0.5
        hd_rot = pb_hd.matrix.to_3x3().normalized()
        hd_x, hd_y, hd_z = hd_rot.col[0], hd_rot.col[1], hd_rot.col[2]

        ut_m = (pb_ut.head + pb_ut.tail) * 0.5
        ut_rot = pb_ut.matrix.to_3x3().normalized()
        ut_x, ut_y, ut_z = ut_rot.col[0], ut_rot.col[1], ut_rot.col[2]

        pts_check = [pb_ha.head, (pb_ha.head + pb_ha.tail) * 0.5, pb_ha.tail]

        head_push = Vector((0.0, 0.0, 0.0))
        for pt in pts_check:
            dh = pt - hd_m
            lx, ly, lz = dh.dot(hd_x), dh.dot(hd_y), dh.dot(hd_z)
            if abs(lx) < 0.135 and abs(ly) < 0.135 and abs(lz) < 0.135:
                out_dir = hd_x * side_sign * 0.94 + hd_z * 0.34
                pen = min(0.135 - abs(lx), 0.135 - abs(ly), 0.135 - abs(lz))
                head_push += out_dir.normalized() * (pen + 0.012)

        torso_push = Vector((0.0, 0.0, 0.0))
        for pt in pts_check:
            dt = pt - ut_m
            lx, ly, lz = dt.dot(ut_x), dt.dot(ut_y), dt.dot(ut_z)
            if abs(lx) < 0.215 and abs(ly) < 0.180 and abs(lz) < 0.125:
                out_dir = ut_z * 0.92 + ut_x * side_sign * 0.35
                pen = min(0.215 - abs(lx), 0.180 - abs(ly), 0.125 - abs(lz))
                torso_push += out_dir.normalized() * (pen + 0.012)

        push_vec = head_push + torso_push
        if push_vec.length < 1e-4:
            break

        modified = True
        elb_pos = pb_la.head
        sh_pos = pb_ua.head
        cur_wri = pb_ha.head
        tgt_wri_la = cur_wri + push_vec * 0.55
        v0_la = safe_norm(cur_wri - elb_pos, Vector((0, 0, -1)))
        v1_la = safe_norm(tgt_wri_la - elb_pos, v0_la)
        dq_w_la = v0_la.rotation_difference(v1_la)
        la_mat = pb_la.matrix.to_3x3().normalized()
        dq_l_la = (la_mat.transposed() @ dq_w_la.to_matrix() @ la_mat).to_quaternion().normalized()
        pb_la.rotation_quaternion = (pb_la.rotation_quaternion @ dq_l_la).normalized()

        tgt_wri_ua = cur_wri + push_vec * 0.35
        v0_ua = safe_norm(cur_wri - sh_pos, Vector((0, 0, -1)))
        v1_ua = safe_norm(tgt_wri_ua - sh_pos, v0_ua)
        dq_w_ua = v0_ua.rotation_difference(v1_ua)
        ua_mat = pb_ua.matrix.to_3x3().normalized()
        dq_l_ua = (ua_mat.transposed() @ dq_w_ua.to_matrix() @ ua_mat).to_quaternion().normalized()
        pb_ua.rotation_quaternion = (pb_ua.rotation_quaternion @ dq_l_ua).normalized()

    return modified


def solve_leg_floor_lift(arm_obj, side: str, lift_z: float) -> None:
    """
    Analytical 2-bone knee-flexion vertical lift on a single leg (in Blender Z-up space).
    Raises the ankle & foot sole vertically by `lift_z` meters while preserving exact
    horizontal ankle XY and exact world-space foot sole orientation!
    Used ONLY when monocular 3D bone-length asymmetry causes a stepping leg (or lower leg
    of a dual-planted stance) to dip below the planted supporting foot.
    """
    if lift_z <= 1e-4:
        return
    ul_name = f"{side}UpperLeg"
    ll_name = f"{side}LowerLeg"
    ft_name = f"{side}Foot"

    bpy.context.view_layer.update()
    pb_ul = arm_obj.pose.bones[ul_name]
    pb_ll = arm_obj.pose.bones[ll_name]
    pb_ft = arm_obj.pose.bones[ft_name]

    hip = pb_ul.head.copy()
    knee = pb_ll.head.copy()
    ankle = pb_ft.head.copy()
    ft_world_rot_before = pb_ft.matrix.to_3x3().normalized()

    l1 = max(0.10, (knee - hip).length)
    l2 = max(0.10, (ankle - knee).length)

    ankle_tgt = Vector((ankle.x, ankle.y, ankle.z + lift_z))
    v_ha = ankle_tgt - hip
    d = clamp(v_ha.length, 0.22, l1 + l2 - 0.003)
    ha_dir = safe_norm(v_ha, Vector((0.0, 0.0, -1.0)))

    # Knee-bend forward direction from existing anatomical thigh +Z axis
    ul_z = pb_ul.matrix.to_3x3().normalized().col[2]
    pole = ul_z - ha_dir * ul_z.dot(ha_dir)
    if pole.length < 1e-4:
        fb = Vector((0.0, -1.0, 0.0))
        pole = fb - ha_dir * fb.dot(ha_dir)
    pole_f = safe_norm(pole, Vector((0.0, -1.0, 0.0)))

    cos_alpha = clamp((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d), -1.0, 1.0)
    alpha = math.acos(cos_alpha)
    new_ul_dir = safe_norm(ha_dir * math.cos(alpha) + pole_f * math.sin(alpha), ha_dir)

    cur_ul_dir = safe_norm(knee - hip, new_ul_dir)
    dq_w_ul = cur_ul_dir.rotation_difference(new_ul_dir)
    ul_mat = pb_ul.matrix.to_3x3().normalized()
    dq_l_ul = (ul_mat.transposed() @ dq_w_ul.to_matrix() @ ul_mat).to_quaternion().normalized()
    pb_ul.rotation_quaternion = (pb_ul.rotation_quaternion @ dq_l_ul).normalized()

    bpy.context.view_layer.update()
    new_knee = pb_ll.head.copy()
    cur_ankle = pb_ft.head.copy()
    cur_ll_dir = safe_norm(cur_ankle - new_knee, Vector((0.0, 0.0, -1.0)))
    new_ll_dir = safe_norm(ankle_tgt - new_knee, cur_ll_dir)
    dq_w_ll = cur_ll_dir.rotation_difference(new_ll_dir)
    ll_mat = pb_ll.matrix.to_3x3().normalized()
    dq_l_ll = (ll_mat.transposed() @ dq_w_ll.to_matrix() @ ll_mat).to_quaternion().normalized()
    pb_ll.rotation_quaternion = (pb_ll.rotation_quaternion @ dq_l_ll).normalized()

    # Preserve exact world foot sole orientation (flat on ground)
    bpy.context.view_layer.update()
    ft_mat_now = pb_ft.matrix.to_3x3().normalized()
    dq_l_ft = (ft_mat_now.transposed() @ ft_world_rot_before).to_quaternion().normalized()
    pb_ft.rotation_quaternion = (pb_ft.rotation_quaternion @ dq_l_ft).normalized()


def compute_obs_shoe_clearance_m(
    data: dict,
    img_lms: list,
    frame_count: int,
    jump_height_scale: float = 1.0,
) -> tuple[list[float] | None, list[float] | None, list[float] | None]:
    """
    Compute camera-warped 2D shoe clearance above `floor_y_norm` in R15 meters
    (normalized by apparent torso height in image Y * R15_TORSO_HEIGHT).
    Returns (min_clr_m, left_clr_m, right_clr_m) or (None, None, None) if absent.
    """
    floor_y = data.get("floor_y_norm")
    if not (isinstance(floor_y, list) and len(floor_y) >= frame_count):
        return None, None, None
    l_clrs: list[float] = []
    r_clrs: list[float] = []
    min_clrs: list[float] = []
    for t in range(frame_count):
        im = img_lms[t]
        sh_y = 0.5 * (float(im[LM["left_shoulder"]][1]) + float(im[LM["right_shoulder"]][1]))
        hp_y = 0.5 * (float(im[LM["left_hip"]][1]) + float(im[LM["right_hip"]][1]))
        th_y = max(0.08, abs(hp_y - sh_y))
        l_shoe = max(float(im[LM["left_ankle"]][1]), float(im[LM["left_heel"]][1]), float(im[LM["left_foot_index"]][1]))
        r_shoe = max(float(im[LM["right_ankle"]][1]), float(im[LM["right_heel"]][1]), float(im[LM["right_foot_index"]][1]))
        fy = float(floor_y[t])
        lc = max(0.0, (fy - l_shoe) / th_y) * R15_TORSO_HEIGHT * jump_height_scale
        rc = max(0.0, (fy - r_shoe) / th_y) * R15_TORSO_HEIGHT * jump_height_scale
        l_clrs.append(lc)
        r_clrs.append(rc)
        min_clrs.append(min(lc, rc))
    return min_clrs, l_clrs, r_clrs


def solve_jump_aware_root_z(
    lf_sole_0: list[float],
    rf_sole_0: list[float],
    foot_contacts: list[dict],
    pelvis_height_norm: list[float] | None,
    jump_segments: list[dict] | None,
    obs_min_shoe_clr_m: list[float] | None = None,
    enable_jump_grounding: bool = True,
    jump_height_scale: float = 1.0,
) -> tuple[list[float], dict]:
    """
    Solve HumanoidRootPart world-Z shift (relative to rest pelvis Z=0.96m):
    - Strictly distinguishes TRUE airborne jump frames (`left_state == right_state == "airborne"`
      or `phase in AIRBORNE_PHASES` with neither foot planted) from grounded double-stepping
      shuffle frames (preventing vertical pops during rapid grounded footwork!).
    - On grounded/planted frames: seats supporting foot cleanly to Z = 0.000m (and guarantees
      zero floor penetration), naturally capturing crouch prep & landing shock absorption.
    - On true airborne jump spans: drives vertical elevation from camera-warped observed shoe
      clearance above `floor_y_norm` (when available) so squat-tuck, wide-open, and kick-hop
      jumps all achieve true visual clearance & frame-exact takeoff/apex/landing timing;
      falls back seamlessly to boundary-matched `pelvis_height_norm` when `floor_y_norm` is absent.
    """
    n = len(lf_sole_0)
    floor_min_z = [-min(lf_sole_0[t], rf_sole_0[t]) for t in range(n)]

    grounded_z: list[float] = []
    is_airborne_frame: list[bool] = []
    for t in range(n):
        fc = foot_contacts[t]
        lp = bool(fc["left_planted"])
        rp = bool(fc["right_planted"])
        if not enable_jump_grounding:
            grounded_z.append(floor_min_z[t])
            is_airborne_frame.append(False)
            continue

        airborne = (
            (fc["left_state"] == "airborne" and fc["right_state"] == "airborne")
            or (fc["phase"] in AIRBORNE_PHASES and not (lp or rp))
        )
        if airborne:
            gz = floor_min_z[t]
        elif lp and rp:
            gz = floor_min_z[t]
        elif lp:
            gz = max(-lf_sole_0[t], floor_min_z[t])
        elif rp:
            gz = max(-rf_sole_0[t], floor_min_z[t])
        else:
            # Grounded/landing/recovery double-stepping shuffle: stay smoothly grounded!
            gz = floor_min_z[t]
        grounded_z.append(gz)
        is_airborne_frame.append(airborne)

    has_pelvis_h = isinstance(pelvis_height_norm, list) and len(pelvis_height_norm) >= n
    if has_pelvis_h:
        z_obs = [float(pelvis_height_norm[t]) * R15_TORSO_HEIGHT * jump_height_scale for t in range(n)]
    else:
        z_obs = [0.0] * n

    has_shoe_clr = isinstance(obs_min_shoe_clr_m, list) and len(obs_min_shoe_clr_m) >= n

    if jump_segments and enable_jump_grounding:
        for js in jump_segments:
            tk = int(js.get("takeoff_frame", -1))
            ld = int(js.get("landing_frame", -1))
            pk = float(js.get("peak_height_norm", 0.0))
            if 0 <= tk < ld < n and pk > 0.02:
                span_max = max(z_obs[tk:ld + 1]) if tk <= ld else 0.0
                if span_max < 0.01:
                    span_len = max(1, ld - tk)
                    for t in range(tk, ld + 1):
                        u = (t - tk) / span_len
                        z_obs[t] = max(z_obs[t], 4.0 * u * (1.0 - u) * pk * R15_TORSO_HEIGHT * jump_height_scale)

    raw_z = list(grounded_z)
    airborne_spans: list[tuple[int, int]] = []

    if enable_jump_grounding:
        t = 0
        while t < n:
            if is_airborne_frame[t]:
                a = t
                while t < n and is_airborne_frame[t]:
                    t += 1
                b = t - 1
                airborne_spans.append((a, b))

                left_anchor = a - 1 if a > 0 else a
                right_anchor = b + 1 if b + 1 < n else b
                z_a = grounded_z[left_anchor]
                z_b = grounded_z[right_anchor]
                off_start = z_a - z_obs[left_anchor]
                off_end = z_b - z_obs[right_anchor]
                denom = max(1, right_anchor - left_anchor)

                for k in range(a, b + 1):
                    u = (k - left_anchor) / denom
                    z_air_pelvis = z_obs[k] + (1.0 - u) * off_start + u * off_end
                    if has_shoe_clr:
                        # Exact observed lowest-shoe clearance above camera-warped floor_y_norm!
                        # Places R15 lowest sole at exact video clearance (squat-tuck, wide, & kick hops).
                        clr_k = clamp(obs_min_shoe_clr_m[k], 0.0, 0.45)
                        z_air_shoe = floor_min_z[k] + clr_k
                        # Take the richer of shoe-clearance lift and pelvis-arc lift (never under-elevate!)
                        z_air = max(z_air_shoe, z_air_pelvis)
                    else:
                        z_air = z_air_pelvis
                    raw_z[k] = max(z_air, floor_min_z[k] + 0.008)
            else:
                t += 1

    # 2-pass smooth root_z that preserves jump peaks & softens takeoff/landing acceleration impulses
    root_z = list(raw_z)
    for _ in range(2):
        nxt = [root_z[0]]
        for t in range(1, n - 1):
            nxt.append(0.22 * root_z[t - 1] + 0.56 * root_z[t] + 0.22 * root_z[t + 1])
        nxt.append(root_z[-1])
        root_z = nxt

    # Enforce physical bounds per frame:
    # - Grounded frames: sole tightly in [0.000m, 0.015m] (or <= 0.024m on 1-frame jump takeoff/landing
    #   cushion frames — still well below 4cm floating limit while eliminating 50+ m/s^2 vertical jerk!)
    # - Airborne frames: strictly >= floor_min_z (zero floor penetration, full jump arc!)
    for t in range(n):
        if not is_airborne_frame[t]:
            adj_air = (t > 0 and is_airborne_frame[t - 1]) or (t + 1 < n and is_airborne_frame[t + 1])
            ceil_margin = 0.024 if adj_air else 0.015
            root_z[t] = clamp(root_z[t], floor_min_z[t], max(floor_min_z[t], grounded_z[t]) + ceil_margin)
        else:
            root_z[t] = max(root_z[t], floor_min_z[t])

    airborne_count = sum(1 for a in is_airborne_frame if a)
    grounded_count = n - airborne_count
    max_air_sole = 0.0
    for t in range(n):
        if is_airborne_frame[t]:
            sole_t = min(lf_sole_0[t], rf_sole_0[t]) + root_z[t]
            if sole_t > max_air_sole:
                max_air_sole = sole_t

    diag = {
        "jump_grounding_enabled": enable_jump_grounding,
        "used_obs_shoe_clearance": has_shoe_clr,
        "grounded_frames": grounded_count,
        "airborne_frames": airborne_count,
        "airborne_spans": [[a, b] for a, b in airborne_spans],
        "max_airborne_lowest_sole_m": round(max_air_sole, 4),
        "max_root_z_shift_m": round(max(root_z), 4) if root_z else 0.0,
        "min_root_z_shift_m": round(min(root_z), 4) if root_z else 0.0,
    }
    return root_z, diag


def solve_planted_foot_lock(
    sway_x: list[float],
    lf_pos_world: list[Vector],
    rf_pos_world: list[Vector],
    foot_contacts: list[dict],
    enable_foot_lock: bool = True,
    foot_lock_gain: float = 0.88,
    max_sway_x: float = 0.32,
    max_sway_y: float = 0.22,
) -> tuple[list[float], list[float]]:
    """
    Apply horizontal XY anti-slide ONLY during planted spans, with seamless per-foot
    anchor carryover across BOTH <-> single-foot planted transitions (never sliding on
    weight shift!) and clean release during stepping or airborne jump phases.
    """
    n = len(sway_x)
    root_x = list(sway_x)
    root_y = [0.0] * n
    if not enable_foot_lock:
        return root_x, root_y

    adj_x = [0.0] * n
    adj_y = [0.0] * n
    cur_adj = Vector((0.0, 0.0))
    l_anchor: Vector | None = None
    r_anchor: Vector | None = None

    for t in range(n):
        fc = foot_contacts[t]
        lp = bool(fc["left_planted"])
        rp = bool(fc["right_planted"])
        l_xy = Vector((lf_pos_world[t].x, lf_pos_world[t].y))
        r_xy = Vector((rf_pos_world[t].x, rf_pos_world[t].y))

        # Initialize newly planted foot anchor seamlessly from current adjusted world position
        if lp and l_anchor is None:
            l_anchor = l_xy + cur_adj
        elif not lp:
            l_anchor = None

        if rp and r_anchor is None:
            r_anchor = r_xy + cur_adj
        elif not rp:
            r_anchor = None

        if lp and rp and l_anchor is not None and r_anchor is not None:
            desired_adj = 0.5 * ((l_anchor - l_xy) + (r_anchor - r_xy))
            cur_adj = cur_adj.lerp(desired_adj, foot_lock_gain)
            cur_adj.x = clamp(cur_adj.x, -0.25, 0.25)
            cur_adj.y = clamp(cur_adj.y, -0.22, 0.22)
            l_anchor = l_anchor.lerp(l_xy + cur_adj, 0.03)
            r_anchor = r_anchor.lerp(r_xy + cur_adj, 0.03)
        elif lp and l_anchor is not None:
            desired_adj = l_anchor - l_xy
            cur_adj = cur_adj.lerp(desired_adj, foot_lock_gain)
            cur_adj.x = clamp(cur_adj.x, -0.25, 0.25)
            cur_adj.y = clamp(cur_adj.y, -0.22, 0.22)
            l_anchor = l_anchor.lerp(l_xy + cur_adj, 0.03)
        elif rp and r_anchor is not None:
            desired_adj = r_anchor - r_xy
            cur_adj = cur_adj.lerp(desired_adj, foot_lock_gain)
            cur_adj.x = clamp(cur_adj.x, -0.25, 0.25)
            cur_adj.y = clamp(cur_adj.y, -0.22, 0.22)
            r_anchor = r_anchor.lerp(r_xy + cur_adj, 0.03)
        else:
            # Airborne or double-stepping: release lock smoothly without mid-air snap!
            cur_adj *= 0.96

        adj_x[t] = cur_adj.x
        adj_y[t] = cur_adj.y

    # Single light smoothing pass on XY adjustments to keep root horizontal acceleration smooth
    for arr in (adj_x, adj_y):
        nxt = [arr[0]]
        for t in range(1, n - 1):
            nxt.append(0.18 * arr[t - 1] + 0.64 * arr[t] + 0.18 * arr[t + 1])
        nxt.append(arr[-1])
        arr[:] = nxt

    for t in range(n):
        root_x[t] = clamp(root_x[t] + adj_x[t], -max_sway_x, max_sway_x)
        root_y[t] = clamp(adj_y[t], -max_sway_y, max_sway_y)

    return root_x, root_y


def retarget_and_export(
    in_json: str,
    out_fbx: str,
    out_glb: str,
    out_blend: str,
    save_rest_rig: str | None = None,
    enable_clearance: bool = True,
    enable_foot_lock: bool = True,
    enable_jump_grounding: bool = True,
    enable_leg_floor_guard: bool = True,
    jump_height_scale: float = 1.0,
    cam_comp_scale: float = 1.0,
    cam_comp_sign: float = -1.0,
    max_sway_x: float = 0.32,
    max_sway_y: float = 0.22,
    smooth_passes: int = 2,
    max_step_deg: float = 40.0,
    foot_lock_gain: float = 0.88,
    strict_fps: float | None = None,
) -> dict:
    with open(in_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    world_lms = data["world_landmarks"]
    img_lms = data["image_landmarks"]
    vis_all = data["visibility"]
    lm_status_all = data.get("landmark_status")
    pelvis_height_norm = data.get("pelvis_height_norm")
    jump_segments = data.get("jump_segments") or []

    fps = float(strict_fps if strict_fps is not None else data.get("fps", 30.0))
    frame_count = len(world_lms)
    if frame_count == 0:
        raise ValueError("motion_data.json contains 0 frames!")

    foot_contacts = normalize_foot_contacts(data, frame_count)
    sway_smooth, bounce_series = compute_camera_compensated_sway(
        data, img_lms, frame_count,
        cam_comp_scale=cam_comp_scale,
        cam_comp_sign=cam_comp_sign,
        max_sway_x=max_sway_x,
    )

    arm_obj, rest_rot = build_r15_rig(save_rest_rig=save_rest_rig)
    scene = bpy.context.scene
    scene.render.fps = max(1, int(round(fps)))
    scene.render.fps_base = 1.0
    scene.frame_start = 1
    scene.frame_end = frame_count

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")

    parent_map = {name: parent for name, parent, *_ in R15_BONES}
    bone_order = [name for name, *_ in R15_BONES]
    for name in bone_order:
        arm_obj.pose.bones[name].rotation_mode = "QUATERNION"

    # Pass 1: Compute per-frame local quaternions + per-bone confidence scores
    quats_by_bone: dict[str, list[Quaternion]] = {name: [] for name in bone_order}
    confs_by_bone: dict[str, list[float]] = {name: [] for name in bone_order}
    prev_quats: dict[str, Quaternion] = {}

    for t in range(frame_count):
        pts = [mp_to_blender(p) for p in world_lms[t]]
        vis = vis_all[t]
        lm_st = lm_status_all[t] if (isinstance(lm_status_all, list) and t < len(lm_status_all)) else None
        targets, bone_confs = compute_frame_targets(pts, vis, lm_st, bounce_series[t], sway_smooth[t], foot_contacts[t])

        world_rot: dict[str, Matrix] = {}
        for name in bone_order:
            r_target = targets[name]
            p_name = parent_map[name]
            if p_name is None:
                r_local = rest_rot[name].transposed() @ r_target
            else:
                r_parent_to_bone = world_rot[p_name] @ rest_rot[p_name].transposed() @ rest_rot[name]
                r_local = r_parent_to_bone.transposed() @ r_target

            q = r_local.to_quaternion().normalized()
            if name in MAX_LOCAL_ANGLE_DEG:
                q = clamp_quaternion(q, MAX_LOCAL_ANGLE_DEG[name])

            conf_t = bone_confs[name]
            # Confidence-aware quaternion continuity & spike cap:
            # High-confidence limbs keep crisp fast accents; low-confidence/reconstructed cap tighter.
            if name in prev_quats:
                pq = prev_quats[name]
                if pq.dot(q) < 0.0:
                    q = -q
                dot_val = clamp(pq.dot(q), -1.0, 1.0)
                step_deg = math.degrees(2.0 * math.acos(dot_val))
                if name in ("HumanoidRootPart", "LowerTorso", "UpperTorso", "Head"):
                    cap_hi = min(26.0, max_step_deg)
                    cap_lo = 16.0
                else:
                    cap_hi = max_step_deg
                    cap_lo = 20.0
                max_step = cap_lo + (cap_hi - cap_lo) * clamp((conf_t - 0.25) / 0.50, 0.0, 1.0)
                if step_deg > max_step and step_deg > 1e-4:
                    q = pq.slerp(q, max_step / step_deg).normalized()
            prev_quats[name] = q.copy()

            if p_name is None:
                world_rot[name] = rest_rot[name] @ q.to_matrix()
            else:
                world_rot[name] = world_rot[p_name] @ rest_rot[p_name].transposed() @ rest_rot[name] @ q.to_matrix()
            quats_by_bone[name].append(q)
            confs_by_bone[name].append(conf_t)

    # Pass 2: Adaptive zero-phase SLERP smoothing scaled by BOTH angular velocity AND confidence
    for name in bone_order:
        qs = quats_by_bone[name]
        cs = confs_by_bone[name]
        for _ in range(max(0, smooth_passes)):
            sm = [qs[0]]
            for t in range(1, frame_count - 1):
                q_mid = qs[t - 1].slerp(qs[t + 1], 0.5).normalized()
                if q_mid.dot(qs[t]) < 0.0:
                    q_mid = -q_mid
                d_nb = clamp(abs(qs[t - 1].dot(qs[t + 1])), -1.0, 1.0)
                vel_deg = math.degrees(2.0 * math.acos(d_nb))
                # Velocity term: fast dance hits (>18 deg / 2 frames) get minimal smoothing (0.12)
                w_vel = 0.38 - 0.26 * min(1.0, vel_deg / 18.0)
                # Confidence term: low-confidence / reconstructed frames get extra smoothing (+0.18)
                low_conf_boost = 0.18 * (1.0 - clamp((cs[t] - 0.25) / 0.55, 0.0, 1.0))
                w_sm = clamp(w_vel + low_conf_boost, 0.10, 0.58)
                sm.append(qs[t].slerp(q_mid, w_sm).normalized())
            sm.append(qs[-1])
            for t in range(1, frame_count):
                if sm[t - 1].dot(sm[t]) < 0.0:
                    sm[t] = -sm[t]
            qs = sm
        quats_by_bone[name] = qs

    root_rest_inv = rest_rot["HumanoidRootPart"].transposed()

    # Pass 3: Optional R15 blocky-proportion arm clearance solver (post-blends ONLY frames where clearance fires!)
    if enable_clearance:
        cleared_l = [False] * frame_count
        cleared_r = [False] * frame_count
        for t in range(frame_count):
            for name in bone_order:
                pb = arm_obj.pose.bones[name]
                pb.rotation_quaternion = quats_by_bone[name][t]
                if parent_map[name] is None:
                    pb.location = root_rest_inv @ Vector((sway_smooth[t], 0.0, 0.0))
            ml = solve_arm_clearance(arm_obj, "Left")
            mr = solve_arm_clearance(arm_obj, "Right")
            cleared_l[t] = ml
            cleared_r[t] = mr
            if ml:
                for name in ("LeftUpperArm", "LeftLowerArm"):
                    q_new = arm_obj.pose.bones[name].rotation_quaternion.normalized()
                    if t > 0 and quats_by_bone[name][t - 1].dot(q_new) < 0.0:
                        q_new = -q_new
                    quats_by_bone[name][t] = q_new
            if mr:
                for name in ("RightUpperArm", "RightLowerArm"):
                    q_new = arm_obj.pose.bones[name].rotation_quaternion.normalized()
                    if t > 0 and quats_by_bone[name][t - 1].dot(q_new) < 0.0:
                        q_new = -q_new
                    quats_by_bone[name][t] = q_new

        # Blend ONLY frames adjacent to actual clearance edits so crisp unclipped swings are untouched
        for side_flags, side_bones in [
            (cleared_l, ("LeftUpperArm", "LeftLowerArm")),
            (cleared_r, ("RightUpperArm", "RightLowerArm")),
        ]:
            if any(side_flags):
                for name in side_bones:
                    qs = quats_by_bone[name]
                    sm = [qs[0]]
                    for t in range(1, frame_count - 1):
                        if side_flags[t] or side_flags[t - 1] or side_flags[t + 1]:
                            q_mid = qs[t - 1].slerp(qs[t + 1], 0.5).normalized()
                            if q_mid.dot(qs[t]) < 0.0:
                                q_mid = -q_mid
                            sm.append(qs[t].slerp(q_mid, 0.30).normalized())
                        else:
                            sm.append(qs[t])
                    sm.append(qs[-1])
                    for t in range(1, frame_count):
                        if sm[t - 1].dot(sm[t]) < 0.0:
                            sm[t] = -sm[t]
                    quats_by_bone[name] = sm

    # Pass 3b: Analytical 2-Bone Planted-Leg Floor Guard
    # Eliminates planted-foot floating caused by monocular L/R leg-length asymmetry on equal-length R15 legs.
    leg_guard_adjusted_frames = 0
    if enable_leg_floor_guard and enable_jump_grounding:
        adjusted_flags = [False] * frame_count
        for t in range(frame_count):
            fc = foot_contacts[t]
            lp = bool(fc["left_planted"])
            rp = bool(fc["right_planted"])
            airborne = (
                (fc["left_state"] == "airborne" and fc["right_state"] == "airborne")
                or (fc["phase"] in AIRBORNE_PHASES and not (lp or rp))
            )
            if airborne or (not lp and not rp):
                continue

            for name in bone_order:
                pb = arm_obj.pose.bones[name]
                pb.rotation_quaternion = quats_by_bone[name][t]
                if parent_map[name] is None:
                    pb.location = root_rest_inv @ Vector((sway_smooth[t], 0.0, 0.0))
            bpy.context.view_layer.update()

            lf = arm_obj.pose.bones["LeftFoot"]
            rf = arm_obj.pose.bones["RightFoot"]
            lf_s = min(lf.head.z, lf.tail.z) - FOOT_SOLE_OFFSET
            rf_s = min(rf.head.z, rf.tail.z) - FOOT_SOLE_OFFSET

            side_to_lift = None
            lift_amt = 0.0
            if lp and not rp:
                # Left is planted, Right is stepping -> never let Right sink below Left!
                if rf_s < lf_s + 0.004:
                    side_to_lift = "Right"
                    lift_amt = clamp((lf_s + 0.008) - rf_s, 0.0, 0.14)
            elif rp and not lp:
                # Right is planted, Left is stepping -> never let Left sink below Right!
                if lf_s < rf_s + 0.004:
                    side_to_lift = "Left"
                    lift_amt = clamp((rf_s + 0.008) - lf_s, 0.0, 0.14)
            elif lp and rp:
                # Both planted -> bring lower leg within 1.8cm of higher leg so neither planted foot floats >4cm
                diff = abs(lf_s - rf_s)
                if diff > 0.025:
                    side_to_lift = "Right" if rf_s < lf_s else "Left"
                    lift_amt = clamp(diff - 0.018, 0.0, 0.10)

            if side_to_lift and lift_amt > 1e-4:
                solve_leg_floor_lift(arm_obj, side_to_lift, lift_amt)
                adjusted_flags[t] = True
                leg_guard_adjusted_frames += 1
                for suffix in ("UpperLeg", "LowerLeg", "Foot"):
                    bname = f"{side_to_lift}{suffix}"
                    q_new = arm_obj.pose.bones[bname].rotation_quaternion.normalized()
                    if t > 0 and quats_by_bone[bname][t - 1].dot(q_new) < 0.0:
                        q_new = -q_new
                    quats_by_bone[bname][t] = q_new

        # Gentle 1-pass temporal blend ONLY on leg frames adjacent to adjustments to keep rotation jumps silky
        if leg_guard_adjusted_frames > 0:
            for name in ("LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "RightUpperLeg", "RightLowerLeg", "RightFoot"):
                qs = quats_by_bone[name]
                sm = [qs[0]]
                for t in range(1, frame_count - 1):
                    if adjusted_flags[t] or adjusted_flags[t - 1] or adjusted_flags[t + 1]:
                        q_mid = qs[t - 1].slerp(qs[t + 1], 0.5).normalized()
                        if q_mid.dot(qs[t]) < 0.0:
                            q_mid = -q_mid
                        sm.append(qs[t].slerp(q_mid, 0.22).normalized())
                    else:
                        sm.append(qs[t])
                sm.append(qs[-1])
                for t in range(1, frame_count):
                    if sm[t - 1].dot(sm[t]) < 0.0:
                        sm[t] = -sm[t]
                quats_by_bone[name] = sm

    # Pass 4: Evaluate exact FK foot soles at world root=(sway_x, 0, 0) for every frame
    lf_sole_0: list[float] = []
    rf_sole_0: list[float] = []
    lf_pos_world: list[Vector] = []
    rf_pos_world: list[Vector] = []

    for t in range(frame_count):
        for name in bone_order:
            pb = arm_obj.pose.bones[name]
            pb.rotation_quaternion = quats_by_bone[name][t]
            if parent_map[name] is None:
                pb.location = root_rest_inv @ Vector((sway_smooth[t], 0.0, 0.0))
        bpy.context.view_layer.update()

        lf = arm_obj.pose.bones["LeftFoot"]
        rf = arm_obj.pose.bones["RightFoot"]
        lf_sole_0.append(min(lf.head.z, lf.tail.z) - FOOT_SOLE_OFFSET)
        rf_sole_0.append(min(rf.head.z, rf.tail.z) - FOOT_SOLE_OFFSET)
        lf_pos_world.append(((lf.head + lf.tail) * 0.5).copy())
        rf_pos_world.append(((rf.head + rf.tail) * 0.5).copy())

    obs_min_shoe_clr_m, obs_l_shoe_clr_m, obs_r_shoe_clr_m = compute_obs_shoe_clearance_m(
        data, img_lms, frame_count, jump_height_scale=jump_height_scale,
    )

    # Jump-aware & contact-aware vertical root trajectory
    root_z, jump_diag = solve_jump_aware_root_z(
        lf_sole_0, rf_sole_0, foot_contacts,
        pelvis_height_norm, jump_segments,
        obs_min_shoe_clr_m=obs_min_shoe_clr_m,
        enable_jump_grounding=enable_jump_grounding,
        jump_height_scale=jump_height_scale,
    )

    # Planted-only horizontal anti-slide root trajectory
    root_x, root_y = solve_planted_foot_lock(
        sway_smooth, lf_pos_world, rf_pos_world, foot_contacts,
        enable_foot_lock=enable_foot_lock,
        foot_lock_gain=foot_lock_gain,
        max_sway_x=max_sway_x,
        max_sway_y=max_sway_y,
    )

    # Pass 5: Keyframe all 16 bones (transforming world root_loc -> HumanoidRootPart local space!)
    max_angle_deg: dict[str, float] = {name: 0.0 for name in bone_order}
    root_min = Vector((1e9, 1e9, 1e9))
    root_max = Vector((-1e9, -1e9, -1e9))

    for t in range(frame_count):
        frame_num = t + 1
        world_loc = Vector((root_x[t], root_y[t], root_z[t]))
        local_loc = root_rest_inv @ world_loc
        root_min = Vector((min(root_min.x, world_loc.x), min(root_min.y, world_loc.y), min(root_min.z, world_loc.z)))
        root_max = Vector((max(root_max.x, world_loc.x), max(root_max.y, world_loc.y), max(root_max.z, world_loc.z)))

        for name in bone_order:
            pb = arm_obj.pose.bones[name]
            q = quats_by_bone[name][t]
            pb.scale = (1.0, 1.0, 1.0)
            if parent_map[name] is None:
                pb.location = local_loc
                pb.keyframe_insert(data_path="location", frame=frame_num)
            pb.rotation_quaternion = q
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame_num)
            ang = math.degrees(2.0 * math.acos(clamp(abs(q.w), -1.0, 1.0)))
            if ang > max_angle_deg[name]:
                max_angle_deg[name] = round(ang, 2)

    bpy.ops.object.mode_set(mode="OBJECT")

    # Enforce single clean action name (no extraneous actions)
    if arm_obj.animation_data and arm_obj.animation_data.action:
        act = arm_obj.animation_data.action
        act.name = "RobloxR15_Emote"
        for a in list(bpy.data.actions):
            if a != act:
                bpy.data.actions.remove(a)

    # 1. Export Roblox-ready FBX
    Path(out_fbx).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.fbx(
        filepath=os.path.abspath(out_fbx),
        use_selection=False,
        object_types={"ARMATURE", "MESH"},
        add_leaf_bones=False,
        bake_anim=True,
        bake_anim_use_all_bones=True,
        bake_anim_use_nla_strips=False,
        bake_anim_use_all_actions=False,
        bake_anim_force_startend_keying=True,
        bake_anim_step=1.0,
        bake_anim_simplify_factor=0.0,
        axis_forward="-Z",
        axis_up="Y",
        global_scale=1.0,
    )

    # 2. Export GLB
    Path(out_glb).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=os.path.abspath(out_glb),
        export_format="GLB",
        export_animations=True,
        export_frame_range=True,
        export_frame_step=1,
        export_force_sampling=True,
        export_yup=True,
    )

    # 3. Save editable .blend
    Path(out_blend).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out_blend))

    return {
        "rig": "Roblox R15 (16 bones)",
        "retargeter": "emote23_jump_contact_aware_v2",
        "params": {
            "clearance_enabled": enable_clearance,
            "foot_lock_enabled": enable_foot_lock,
            "jump_grounding_enabled": enable_jump_grounding,
            "leg_floor_guard_enabled": enable_leg_floor_guard,
            "jump_height_scale": jump_height_scale,
            "cam_comp_scale": cam_comp_scale,
            "cam_comp_sign": cam_comp_sign,
            "max_sway_x": max_sway_x,
            "max_sway_y": max_sway_y,
            "smooth_passes": smooth_passes,
            "max_step_deg": max_step_deg,
            "foot_lock_gain": foot_lock_gain,
        },
        "frames": frame_count,
        "fps": scene.render.fps,
        "duration_sec": round(frame_count / scene.render.fps, 3),
        "leg_guard_adjusted_frames": leg_guard_adjusted_frames,
        "jump_grounding_diagnostics": jump_diag,
        "root_translation_min": [round(root_min.x, 4), round(root_min.y, 4), round(root_min.z, 4)],
        "root_translation_max": [round(root_max.x, 4), round(root_max.y, 4), round(root_max.z, 4)],
        "max_bone_angle_deg": max_angle_deg,
        "fbx_bytes": os.path.getsize(out_fbx),
        "glb_bytes": os.path.getsize(out_glb),
        "blend_bytes": os.path.getsize(out_blend),
    }


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Roblox R15 Emote #23 Jump-Aware Retargeter (Blender headless)")
    parser.add_argument("--in-json", required=True)
    parser.add_argument("--out-fbx", required=True)
    parser.add_argument("--out-glb", required=True)
    parser.add_argument("--out-blend", required=True)
    parser.add_argument("--out-meta", default=None)
    parser.add_argument("--save-rest-rig", default=None)
    parser.add_argument("--no-clearance", action="store_true")
    parser.add_argument("--no-foot-lock", action="store_true")
    parser.add_argument("--no-jump-grounding", action="store_true")
    parser.add_argument("--no-leg-floor-guard", action="store_true")
    parser.add_argument("--jump-height-scale", type=float, default=1.0)
    parser.add_argument("--cam-comp-scale", type=float, default=1.0)
    parser.add_argument("--cam-comp-sign", type=float, default=-1.0)
    parser.add_argument("--max-sway-x", type=float, default=0.32)
    parser.add_argument("--max-sway-y", type=float, default=0.22)
    parser.add_argument("--smooth-passes", type=int, default=2)
    parser.add_argument("--max-step-deg", type=float, default=40.0)
    parser.add_argument("--foot-lock-gain", type=float, default=0.88)
    parser.add_argument("--strict-fps", type=float, default=None)
    args = parser.parse_args(argv)

    summary = retarget_and_export(
        in_json=args.in_json,
        out_fbx=args.out_fbx,
        out_glb=args.out_glb,
        out_blend=args.out_blend,
        save_rest_rig=args.save_rest_rig,
        enable_clearance=not args.no_clearance,
        enable_foot_lock=not args.no_foot_lock,
        enable_jump_grounding=not args.no_jump_grounding,
        enable_leg_floor_guard=not args.no_leg_floor_guard,
        jump_height_scale=args.jump_height_scale,
        cam_comp_scale=args.cam_comp_scale,
        cam_comp_sign=args.cam_comp_sign,
        max_sway_x=args.max_sway_x,
        max_sway_y=args.max_sway_y,
        smooth_passes=args.smooth_passes,
        max_step_deg=args.max_step_deg,
        foot_lock_gain=args.foot_lock_gain,
        strict_fps=args.strict_fps,
    )
    if args.out_meta:
        Path(args.out_meta).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_meta, "w", encoding="utf-8") as mf:
            json.dump(summary, mf, indent=2)
    print("R15_EXPORT_SUMMARY_BEGIN")
    print(json.dumps(summary, indent=2))
    print("R15_EXPORT_SUMMARY_END")


if __name__ == "__main__":
    main()
