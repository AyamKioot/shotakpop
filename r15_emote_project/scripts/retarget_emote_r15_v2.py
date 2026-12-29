#!/usr/bin/env python3
"""
Cycle 2 Upgraded Roblox R15 Retargeting & Export Script (Headless Blender 4.0.2).
Major anatomical & physical upgrades over baseline retarget_emote_r15.py:
1. True Anatomical Head Basis:
   - Uses l_ear -> r_ear (exact yaw & roll) and nose - ear_mid (horizontal gaze)
     with head_up = head_fwd x head_left, fixing the 62-deg forward head slouch bug.
2. Independent Pelvic (LowerTorso) & Chest (UpperTorso) Frames:
   - LowerTorso preserves real pelvic lateral roll + hip yaw + partial spine lean.
   - UpperTorso preserves real shoulder roll + chest counter-twist + spine lean.
3. Crisp Observable Legs (f000-f155) + Groove-Consistent Reconstructed Stance (f156-end):
   - Stops over-damping visible leg choreography (kick at f034, cross at f051, 3/4 knee bends).
   - When ankles/feet are cropped off-frame (vis < 0.25), drives natural knee groove from
     observed hip/shoulder vertical bounce & lateral weight shift.
4. R15 Blocky-Proportion Self-Collision Clearance Solver:
   - Prevents hands/forearms from penetrating the blocky R15 Head or UpperTorso while
     preserving halo/hands-on-head and chest-groove silhouettes.
5. Exact FK Floor Grounding + Smooth Weight-Shifting Root:
   - Computes exact Blender pose-space lowest foot sole height per frame and seats
     the supporting foot cleanly at Z = 0.000m (eliminating floor penetration & floating).
6. Adaptive Velocity-Preserving Quaternion Smoothing:
   - Removes micro-jitter without washing out crisp choreography hits & accents.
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

# Standard Roblox R15 bone hierarchy (16 bones)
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

MAX_LOCAL_ANGLE_DEG = {
    "LowerTorso": 42.0,
    "UpperTorso": 48.0,
    "Head": 58.0,
    "LeftUpperArm": 158.0,
    "RightUpperArm": 158.0,
    "LeftLowerArm": 148.0,
    "RightLowerArm": 148.0,
    "LeftHand": 65.0,
    "RightHand": 65.0,
    "LeftUpperLeg": 115.0,
    "RightUpperLeg": 115.0,
    "LeftLowerLeg": 125.0,
    "RightLowerLeg": 125.0,
    "LeftFoot": 35.0,
    "RightFoot": 35.0,
}

FOOT_SOLE_OFFSET = 0.04  # Foot bone at z=0.04, box thickness=0.08 -> sole bottom at z=0.000m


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
    Preserves exact roll AND yaw simultaneously!
    """
    x = safe_norm(x_vec, Vector((1, 0, 0)))
    z_proj = z_hint - x * z_hint.dot(x)
    if z_proj.length < 1e-5:
        z_proj = Vector((0, -1, 0)) - x * Vector((0, -1, 0)).dot(x)
    z = z_proj.normalized()
    y = z.cross(x).normalized()
    z = x.cross(y).normalized()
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


def build_r15_rig():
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

    return arm_obj, rest_rot


def compute_frame_targets(
    pts: list[Vector],
    vis: list[float],
    img_pts: list[list[float]],
    bounce_signal: float,
    sway_signal: float,
) -> dict[str, Matrix]:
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

    hip_mid = (l_hip + r_hip) * 0.5
    sh_mid = (l_sh + r_sh) * 0.5
    ear_mid = (l_ear + r_ear) * 0.5
    eye_mid = (l_eye + r_eye) * 0.5

    # --- 1. Anatomical Pelvis (LowerTorso) & Chest (UpperTorso) Frames ---
    hip_left = safe_norm(l_hip - r_hip, Vector((1, 0, 0)))
    sh_left = safe_norm(l_sh - r_sh, hip_left)
    torso_up = safe_norm(sh_mid - hip_mid, Vector((0, 0, 1)))

    # Front vectors orthogonal to anatomical left & spine up
    hip_front = safe_norm(hip_left.cross(torso_up), Vector((0, -1, 0)))
    sh_front = safe_norm(sh_left.cross(torso_up), hip_front)

    # HumanoidRootPart: strictly upright (+Z up), horizontal yaw following pelvis
    root_front = safe_norm(Vector((hip_front.x, hip_front.y, 0.0)), Vector((0, -1, 0)))
    r_root = basis_from_y_and_z_hint(Vector((0, 0, 1)), root_front)

    # LowerTorso: preserves pelvic roll (hip_left) + hip yaw + 45% of torso forward/side lean
    pelvis_front = safe_norm(hip_front * 0.65 + root_front * 0.35, root_front)
    r_lower_torso = basis_from_x_and_z(hip_left, pelvis_front)

    # UpperTorso: preserves full shoulder roll (sh_left) + chest counter-twist (sh_front) + lean!
    # Also incorporate forward/back pitch from torso_up relative to world vertical
    r_upper_torso = basis_from_x_and_z(sh_left, sh_front)

    # --- 2. True Anatomical Head Basis (fixes 62-deg forward slouch bug!) ---
    # In MediaPipe world landmarks, nose - ear_mid is near-horizontal (~+4 deg),
    # whereas eye_mid - ear_mid is ~+17 deg above horizontal.
    # Blending nose-ear (75%) + leveled eye-ear (25%) gives rock-solid gaze pitch,
    # and l_ear - r_ear gives exact head roll & yaw!
    head_left = safe_norm(l_ear - r_ear, sh_left)
    nose_fwd = safe_norm(nose - ear_mid, sh_front)
    eye_fwd = safe_norm(eye_mid - ear_mid, nose_fwd)
    # Remove ~13 deg upward anatomical bias of eyes relative to ears
    eye_fwd_level = safe_norm(Vector((eye_fwd.x, eye_fwd.y, eye_fwd.z - 0.22)), nose_fwd)
    head_fwd = safe_norm(nose_fwd * 0.75 + eye_fwd_level * 0.25, sh_front)
    # Damp extreme monocular head pitch slightly so face remains readable
    head_fwd_clamped = safe_norm(Vector((head_fwd.x, head_fwd.y, max(-0.42, min(0.45, head_fwd.z)))), sh_front)
    r_head = basis_from_x_and_z(head_left, head_fwd_clamped)

    # --- 3. Arms with Clean Pole Continuity ---
    def limb_arm(sh: Vector, elb: Vector, wri: Vector, idx: Vector, pnk: Vector, torso_f: Vector, side_sign: float):
        ua_dir = safe_norm(elb - sh, Vector((0, 0, -1)))
        la_dir = safe_norm(wri - elb, ua_dir)

        # Continuous bend-plane hint (smooth ramp, no threshold discontinuity)
        bend_hint = la_dir - ua_dir * la_dir.dot(ua_dir)
        bend_w = max(0.0, min(0.42, (bend_hint.length - 0.14) * 0.85))
        if bend_w > 1e-4 and bend_hint.length > 1e-5:
            bh_n = bend_hint.normalized()
            if bh_n.dot(torso_f) < 0.0:
                bh_n = -bh_n
            ua_z = safe_norm(bh_n * bend_w + torso_f * (1.0 - bend_w), torso_f)
        else:
            ua_z = torso_f

        r_ua = basis_from_y_and_z_hint(ua_dir, ua_z, torso_f)
        ua_z_actual = Vector((r_ua[0][2], r_ua[1][2], r_ua[2][2]))

        r_la = basis_from_y_and_z_hint(la_dir, ua_z_actual, torso_f)
        la_z_actual = Vector((r_la[0][2], r_la[1][2], r_la[2][2]))

        hand_tip = (idx + pnk) * 0.5
        # Only use finger landmarks if wrist-to-finger vector is reasonable (> 3cm)
        if (hand_tip - wri).length > 0.03:
            hand_dir = safe_norm((hand_tip - wri).normalized() * 0.7 + la_dir * 0.3, la_dir)
        else:
            hand_dir = la_dir
        r_ha = basis_from_y_and_z_hint(hand_dir, la_z_actual, torso_f)
        return r_ua, r_la, r_ha

    r_lua, r_lla, r_lh = limb_arm(l_sh, l_elb, l_wri, l_idx, l_pnk, sh_front, +1.0)
    r_rua, r_rla, r_rh = limb_arm(r_sh, r_elb, r_wri, r_idx, r_pnk, sh_front, -1.0)

    # --- 4. Legs: Full Expressiveness When Visible + Natural Groove Stance When Cropped ---
    def limb_leg(hip, kne, ank, hee, toe, hip_f, hip_l, v_kne, v_ank, side_sign: float):
        # Much sharper visibility ramp: keep 100% of real leg motion when vis >= 0.45!
        w_upper = max(0.0, min(1.0, (v_kne - 0.14) / 0.30))
        w_lower = max(0.0, min(1.0, (v_ank - 0.16) / 0.30))

        # Reconstructed groove stance for occluded/cropped lower-body frames (t >= 156):
        # Uses observed hip bounce (knee flexion 6..18 deg) & lateral weight shift (slight stance angle)
        knee_flex = max(0.06, min(0.28, 0.13 + bounce_signal * 1.8))
        # Supporting leg bends slightly less than non-supporting leg during sway
        side_load = max(-0.08, min(0.08, side_sign * sway_signal * 0.5))
        stance_fwd = safe_norm(Vector((hip_f.x, hip_f.y, 0.0)), Vector((0, -1, 0)))
        stance_out = safe_norm(Vector((hip_l.x, hip_l.y, 0.0)), Vector((1, 0, 0))) * (side_sign * 0.07 + side_load)

        # Thigh slightly forward (knee_flex), shin slightly back so foot stays centered under hip
        recon_ul = safe_norm(Vector((0, 0, -1)) + stance_fwd * knee_flex + stance_out, Vector((0, 0, -1)))
        recon_ll = safe_norm(Vector((0, 0, -1)) - stance_fwd * (knee_flex * 0.85) - stance_out * 0.5, Vector((0, 0, -1)))

        raw_ul = safe_norm(kne - hip, recon_ul)
        ul_dir = safe_norm(raw_ul * w_upper + recon_ul * (1.0 - w_upper), recon_ul)

        raw_ll = safe_norm(ank - kne, recon_ll)
        ll_dir = safe_norm(raw_ll * w_lower + recon_ll * (1.0 - w_lower), recon_ll)

        bend_back = ll_dir - ul_dir * ll_dir.dot(ul_dir)
        bend_w = max(0.0, min(0.45, (bend_back.length - 0.12) * 0.9)) * w_lower
        if bend_w > 1e-4 and bend_back.length > 1e-5:
            knee_f = (-bend_back).normalized()
            if knee_f.dot(hip_f) < 0.0:
                knee_f = -knee_f
            ul_z = safe_norm(knee_f * bend_w + hip_f * (1.0 - bend_w), hip_f)
        else:
            ul_z = hip_f
        r_ul = basis_from_y_and_z_hint(ul_dir, ul_z, hip_f)
        ul_z_actual = Vector((r_ul[0][2], r_ul[1][2], r_ul[2][2]))

        foot_fwd = safe_norm(toe - hee, ul_z_actual)
        if foot_fwd.dot(ul_z_actual) < 0.0:
            foot_fwd = ul_z_actual
        ll_z = safe_norm(foot_fwd * (0.4 * w_lower) + ul_z_actual * (1.0 - 0.4 * w_lower), ul_z_actual)
        r_ll = basis_from_y_and_z_hint(ll_dir, ll_z, ul_z_actual)

        # Foot sole forward direction comes from toe - heel (parallel to floor when standing!),
        # NOT toe - ankle (which points 55 deg downward into the floor!).
        flat_fwd = safe_norm(Vector((ul_z_actual.x, ul_z_actual.y, 0.0)), stance_fwd)
        raw_ft = safe_norm(toe - hee, flat_fwd)
        if raw_ft.dot(flat_fwd) < 0.25:
            raw_ft = flat_fwd
        # Clamp foot pitch so planted soles stay level while lifted feet can tilt naturally (+-15 deg)
        raw_ft_clamped = safe_norm(Vector((raw_ft.x, raw_ft.y, max(-0.24, min(0.24, raw_ft.z)))), flat_fwd)
        ft_dir = safe_norm(raw_ft_clamped * (0.60 * w_lower) + flat_fwd * (1.0 - 0.60 * w_lower), flat_fwd)
        r_ft = basis_from_y_and_z_hint(ft_dir, Vector((0, 0, 1)), Vector((0, 0, 1)))
        return r_ul, r_ll, r_ft

    r_lul, r_lll, r_lf = limb_leg(l_hip, l_kne, l_ank, l_hee, l_toe, hip_front, hip_left, vis[LM["left_knee"]], vis[LM["left_ankle"]], +1.0)
    r_rul, r_rll, r_rf = limb_leg(r_hip, r_kne, r_ank, r_hee, r_toe, hip_front, hip_left, vis[LM["right_knee"]], vis[LM["right_ankle"]], -1.0)

    return {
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


def solve_arm_clearance(arm_obj, side: str) -> None:
    """
    Minimal smooth angular clearance push on UpperArm / LowerArm ONLY when
    the hand actually penetrates the blocky R15 Head or UpperTorso volume.
    Preserves silhouette while eliminating mesh clipping!
    """
    ua_name = f"{side}UpperArm"
    la_name = f"{side}LowerArm"
    ha_name = f"{side}Hand"
    side_sign = 1.0 if side == "Left" else -1.0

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

        push_vec = Vector((0.0, 0.0, 0.0))
        # Check Head box (half-extents 0.135m including hand radius)
        head_push = Vector((0.0, 0.0, 0.0))
        for pt in pts_check:
            dh = pt - hd_m
            lx, ly, lz = dh.dot(hd_x), dh.dot(hd_y), dh.dot(hd_z)
            if abs(lx) < 0.135 and abs(ly) < 0.135 and abs(lz) < 0.135:
                # Pure lateral outward + slight forward push keeps elbows wide at reference height
                out_dir = hd_x * side_sign * 0.94 + hd_z * 0.34
                pen = min(0.135 - abs(lx), 0.135 - abs(ly), 0.135 - abs(lz))
                head_push += out_dir.normalized() * (pen + 0.012)

        # Check UpperTorso box (half-extents X=0.215, Y=0.180, Z=0.125)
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

        # Apply minimal rotation: 55% on LowerArm (keeps elbow silhouette intact) + 45% on UpperArm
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


def retarget_and_export(
    in_json: str,
    out_fbx: str,
    out_glb: str,
    out_blend: str,
    enable_clearance: bool = True,
    enable_foot_lock: bool = False,
) -> dict:
    with open(in_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    world_lms = data["world_landmarks"]
    img_lms = data["image_landmarks"]
    vis_all = data["visibility"]
    fps = float(data.get("fps", 30.0))
    frame_count = len(world_lms)

    # Extract smooth rhythmic vertical shoulder bounce & lateral hip sway from 2D image landmarks
    sh_y_raw = [0.5 * (img_lms[t][LM["left_shoulder"]][1] + img_lms[t][LM["right_shoulder"]][1]) for t in range(frame_count)]
    hip_x_raw = [0.5 * (img_lms[t][LM["left_hip"]][0] + img_lms[t][LM["right_hip"]][0]) for t in range(frame_count)]
    ref_hip_x = sum(hip_x_raw[:min(20, frame_count)]) / min(20, frame_count)

    # Detrended shoulder Y (local 25-frame moving average) gives rhythmic groove bounce even when feet are cropped!
    bounce_series = []
    for t in range(frame_count):
        lo, hi = max(0, t - 12), min(frame_count, t + 13)
        local_avg = sum(sh_y_raw[lo:hi]) / (hi - lo)
        # Positive sh_y = lower on screen = bending knees down!
        bounce_series.append(sh_y_raw[t] - local_avg)

    # Smooth lateral root sway (clamped to Roblox-safe +-0.18m, zero high-frequency jitter!)
    sway_raw = [max(-0.18, min(0.18, (hip_x_raw[t] - ref_hip_x) * 0.95)) for t in range(frame_count)]
    # 5-pass binomial smoothing on lateral root sway so root acceleration stays silky smooth
    sway_smooth = list(sway_raw)
    for _ in range(5):
        nxt = [sway_smooth[0]]
        for t in range(1, frame_count - 1):
            nxt.append(0.25 * sway_smooth[t - 1] + 0.5 * sway_smooth[t] + 0.25 * sway_smooth[t + 1])
        nxt.append(sway_smooth[-1])
        sway_smooth = nxt

    arm_obj, rest_rot = build_r15_rig()
    scene = bpy.context.scene
    scene.render.fps = int(round(fps))
    scene.render.fps_base = 1.0
    scene.frame_start = 1
    scene.frame_end = frame_count

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")

    parent_map = {name: parent for name, parent, *_ in R15_BONES}
    bone_order = [name for name, *_ in R15_BONES]
    for name in bone_order:
        arm_obj.pose.bones[name].rotation_mode = "QUATERNION"

    # Pass 1: Compute per-frame local quaternions for all 16 bones
    quats_by_bone: dict[str, list[Quaternion]] = {name: [] for name in bone_order}
    prev_quats: dict[str, Quaternion] = {}

    for t in range(frame_count):
        pts = [mp_to_blender(p) for p in world_lms[t]]
        vis = vis_all[t]
        targets = compute_frame_targets(pts, vis, img_lms[t], bounce_series[t], sway_smooth[t])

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

            # Sign continuity + generous spike cap (22 deg/frame preserves crisp accents while blocking flips)
            if name in prev_quats:
                pq = prev_quats[name]
                if pq.dot(q) < 0.0:
                    q = -q
                dot_val = max(-1.0, min(1.0, pq.dot(q)))
                step_deg = math.degrees(2.0 * math.acos(dot_val))
                max_step = 21.5
                if step_deg > max_step:
                    q = pq.slerp(q, max_step / step_deg).normalized()
            prev_quats[name] = q.copy()

            if p_name is None:
                world_rot[name] = rest_rot[name] @ q.to_matrix()
            else:
                world_rot[name] = world_rot[p_name] @ rest_rot[p_name].transposed() @ rest_rot[name] @ q.to_matrix()
            quats_by_bone[name].append(q)

    # Pass 2: Adaptive zero-phase SLERP smoothing (stronger on jittery low-motion frames, minimal on crisp hits!)
    for name in bone_order:
        qs = quats_by_bone[name]
        for _ in range(2):
            sm = [qs[0]]
            for t in range(1, frame_count - 1):
                q_mid = qs[t - 1].slerp(qs[t + 1], 0.5).normalized()
                if q_mid.dot(qs[t]) < 0.0:
                    q_mid = -q_mid
                # Measure angular velocity across neighbors: preserve sharp fast accents!
                d_nb = max(-1.0, min(1.0, abs(qs[t - 1].dot(qs[t + 1]))))
                vel_deg = math.degrees(2.0 * math.acos(d_nb))
                # High velocity (>16 deg over 2 frames) -> light smoothing (0.18), low velocity -> smoother (0.42)
                w_sm = 0.42 - 0.24 * min(1.0, vel_deg / 18.0)
                sm.append(qs[t].slerp(q_mid, w_sm).normalized())
            sm.append(qs[-1])
            for t in range(1, frame_count):
                if sm[t - 1].dot(sm[t]) < 0.0:
                    sm[t] = -sm[t]
            qs = sm
        quats_by_bone[name] = qs

    root_rest_inv = rest_rot["HumanoidRootPart"].transposed()

    # Pass 3: Optional R15 self-collision clearance solver on pose bones
    if enable_clearance:
        for t in range(frame_count):
            for name in bone_order:
                pb = arm_obj.pose.bones[name]
                pb.rotation_quaternion = quats_by_bone[name][t]
                if parent_map[name] is None:
                    pb.location = root_rest_inv @ Vector((sway_smooth[t], 0.0, 0.0))
            solve_arm_clearance(arm_obj, "Left")
            solve_arm_clearance(arm_obj, "Right")
            for name in ("LeftUpperArm", "LeftLowerArm", "RightUpperArm", "RightLowerArm"):
                q_new = arm_obj.pose.bones[name].rotation_quaternion.normalized()
                if t > 0 and quats_by_bone[name][t - 1].dot(q_new) < 0.0:
                    q_new = -q_new
                quats_by_bone[name][t] = q_new

        # Single gentle temporal smoothing pass after clearance so cleared frames blend smoothly
        for name in ("LeftUpperArm", "LeftLowerArm", "RightUpperArm", "RightLowerArm"):
            qs = quats_by_bone[name]
            sm = [qs[0]]
            for t in range(1, frame_count - 1):
                q_mid = qs[t - 1].slerp(qs[t + 1], 0.5).normalized()
                if q_mid.dot(qs[t]) < 0.0:
                    q_mid = -q_mid
                sm.append(qs[t].slerp(q_mid, 0.35).normalized())
            sm.append(qs[-1])
            for t in range(1, frame_count):
                if sm[t - 1].dot(sm[t]) < 0.0:
                    sm[t] = -sm[t]
            quats_by_bone[name] = sm

    # Pass 4: Exact World-Space FK Floor Grounding + Planted-Foot Anti-Slide Solver!
    # First evaluate exact lowest-foot world Z at world root=(sway_x, 0, 0) for every frame
    raw_root_z = []
    lf_pos_world = []
    rf_pos_world = []
    lf_sole_rel = []
    rf_sole_rel = []

    for t in range(frame_count):
        for name in bone_order:
            pb = arm_obj.pose.bones[name]
            pb.rotation_quaternion = quats_by_bone[name][t]
            if parent_map[name] is None:
                pb.location = root_rest_inv @ Vector((sway_smooth[t], 0.0, 0.0))
        bpy.context.view_layer.update()

        lf = arm_obj.pose.bones["LeftFoot"]
        rf = arm_obj.pose.bones["RightFoot"]
        lf_sole = min(lf.head.z, lf.tail.z) - FOOT_SOLE_OFFSET
        rf_sole = min(rf.head.z, rf.tail.z) - FOOT_SOLE_OFFSET
        lowest = min(lf_sole, rf_sole)
        # World Z shift required so supporting foot sole sits at exact Z = 0.000m!
        raw_root_z.append(-lowest)
        lf_sole_rel.append(lf_sole - lowest)
        rf_sole_rel.append(rf_sole - lowest)
        lf_pos_world.append(((lf.head + lf.tail) * 0.5).copy())
        rf_pos_world.append(((rf.head + rf.tail) * 0.5).copy())

    # Smooth root Z gently while enforcing exact zero floor penetration & zero floating (> 1.5cm)
    root_z = list(raw_root_z)
    for _ in range(2):
        nxt = [root_z[0]]
        for t in range(1, frame_count - 1):
            nxt.append(0.25 * root_z[t - 1] + 0.5 * root_z[t] + 0.25 * root_z[t + 1])
        nxt.append(root_z[-1])
        root_z = nxt
    for t in range(frame_count):
        # Clamp within [raw_root_z, raw_root_z + 0.012] so sole sits right in [0.000m, 0.012m]
        root_z[t] = max(raw_root_z[t], min(raw_root_z[t] + 0.012, root_z[t]))

    # Horizontal world root X/Y: stabilize planted-foot sliding while preserving natural weight shift
    root_x = list(sway_smooth)
    root_y = [0.0] * frame_count
    foot_contacts = []

    if enable_foot_lock:
        # Iteratively pin the planted supporting foot in world XY relative to a softly recentering anchor
        adj_x = [0.0] * frame_count
        adj_y = [0.0] * frame_count
        anchor_side = None
        anchor_xy = None
        cur_adj = Vector((0.0, 0.0))

        for t in range(frame_count):
            l_grounded = lf_sole_rel[t] < 0.028
            r_grounded = rf_sole_rel[t] < 0.028
            foot_contacts.append([1 if l_grounded else 0, 1 if r_grounded else 0])

            if l_grounded and not r_grounded:
                cur_side = "L"
                cur_xy = Vector((lf_pos_world[t].x, lf_pos_world[t].y))
            elif r_grounded and not l_grounded:
                cur_side = "R"
                cur_xy = Vector((rf_pos_world[t].x, rf_pos_world[t].y))
            elif l_grounded and r_grounded:
                cur_side = "BOTH"
                cur_xy = Vector((0.5 * (lf_pos_world[t].x + rf_pos_world[t].x), 0.5 * (lf_pos_world[t].y + rf_pos_world[t].y)))
            else:
                cur_side = None
                cur_xy = None

            if cur_side is not None and cur_side == anchor_side and anchor_xy is not None:
                # World foot position without adj is cur_xy; want cur_xy + adj ≈ anchor_xy
                desired_adj = anchor_xy - cur_xy
                # Smoothly follow desired_adj while keeping Roblox root bounds compact
                cur_adj = cur_adj.lerp(desired_adj, 0.72)
                cur_adj.x = max(-0.16, min(0.16, cur_adj.x))
                cur_adj.y = max(-0.14, min(0.14, cur_adj.y))
                # Very slow anchor relaxation (0.04) prevents long-term drift over 8.6s
                anchor_xy = anchor_xy.lerp(cur_xy + cur_adj, 0.04)
            else:
                anchor_side = cur_side
                if cur_xy is not None:
                    # Keep continuity from previous frame's root adjustment
                    anchor_xy = cur_xy + cur_adj
                else:
                    anchor_xy = None
                    cur_adj *= 0.90

            adj_x[t] = cur_adj.x
            adj_y[t] = cur_adj.y

        # Light zero-phase smooth on XY adjustments to eliminate any step transitions
        for arr in (adj_x, adj_y):
            for _ in range(2):
                nxt = [arr[0]]
                for t in range(1, frame_count - 1):
                    nxt.append(0.25 * arr[t - 1] + 0.5 * arr[t] + 0.25 * arr[t + 1])
                nxt.append(arr[-1])
                arr[:] = nxt

        for t in range(frame_count):
            root_x[t] = max(-0.24, min(0.24, root_x[t] + adj_x[t]))
            root_y[t] = max(-0.16, min(0.16, adj_y[t]))
    else:
        for t in range(frame_count):
            foot_contacts.append([1 if lf_sole_rel[t] < 0.028 else 0, 1 if rf_sole_rel[t] < 0.028 else 0])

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
            if parent_map[name] is None:
                pb.location = local_loc
                pb.keyframe_insert(data_path="location", frame=frame_num)
            pb.rotation_quaternion = q
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame_num)
            ang = math.degrees(q.angle)
            if ang > max_angle_deg[name]:
                max_angle_deg[name] = round(ang, 2)

    bpy.ops.object.mode_set(mode="OBJECT")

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
        "retargeter": "v2_anatomical_grounded",
        "clearance_enabled": enable_clearance,
        "foot_lock_enabled": enable_foot_lock,
        "frames": frame_count,
        "fps": scene.render.fps,
        "duration_sec": round(frame_count / scene.render.fps, 3),
        "root_translation_min": [round(root_min.x, 4), round(root_min.y, 4), round(root_min.z, 4)],
        "root_translation_max": [round(root_max.x, 4), round(root_max.y, 4), round(root_max.z, 4)],
        "max_bone_angle_deg": max_angle_deg,
        "fbx_bytes": os.path.getsize(out_fbx),
        "glb_bytes": os.path.getsize(out_glb),
        "blend_bytes": os.path.getsize(out_blend),
    }


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-json", required=True)
    parser.add_argument("--out-fbx", required=True)
    parser.add_argument("--out-glb", required=True)
    parser.add_argument("--out-blend", required=True)
    parser.add_argument("--no-clearance", action="store_true")
    parser.add_argument("--foot-lock", action="store_true")
    args = parser.parse_args(argv)

    summary = retarget_and_export(
        args.in_json,
        args.out_fbx,
        args.out_glb,
        args.out_blend,
        enable_clearance=not args.no_clearance,
        enable_foot_lock=args.foot_lock,
    )
    print("R15_EXPORT_SUMMARY_BEGIN")
    print(json.dumps(summary, indent=2))
    print("R15_EXPORT_SUMMARY_END")


if __name__ == "__main__":
    main()
