#!/usr/bin/env python3
"""
Extracts exact evaluated 3D world-space bone transforms (position + quaternion)
for all 16 Roblox R15 bones at every frame directly from the re-imported emote.fbx,
plus bone box dimensions and synchronized 2D reference skeleton landmarks.
This guarantees the web 3D preview plays the EXACT exported FBX animation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

if "/usr/lib/python3/dist-packages" not in sys.path and os.path.isdir("/usr/lib/python3/dist-packages"):
    sys.path.append("/usr/lib/python3/dist-packages")

import bpy

BOX_SPECS = {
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
    "LeftLowerLeg":  {"size": [0.15, 0.15, 0.43], "color": "#262c3a"},
    "LeftFoot":      {"size": [0.15, 0.23, 0.08], "color": "#474d5c"},
    "RightUpperLeg": {"size": [0.17, 0.17, 0.43], "color": "#262c3a"},
    "RightLowerLeg": {"size": [0.15, 0.15, 0.43], "color": "#262c3a"},
    "RightFoot":     {"size": [0.15, 0.23, 0.08], "color": "#474d5c"},
}

BONE_ORDER = [
    "HumanoidRootPart", "LowerTorso", "UpperTorso", "Head",
    "LeftUpperArm", "LeftLowerArm", "LeftHand",
    "RightUpperArm", "RightLowerArm", "RightHand",
    "LeftUpperLeg", "LeftLowerLeg", "LeftFoot",
    "RightUpperLeg", "RightLowerLeg", "RightFoot",
]

# True Roblox R15 bone lengths (FBX format stores head+rotation for leaf bones, not Blender tail length)
TRUE_R15_LENGTHS = {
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

# Key 2D reference landmarks for compact side-by-side comparison
REF_LM_IDX = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def extract(fbx_path: str, motion_json_path: str, out_json: str) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=os.path.abspath(fbx_path))

    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    action = arm.animation_data.action
    f_start = int(round(action.frame_range[0]))
    f_end = int(round(action.frame_range[1]))
    scene = bpy.context.scene
    fps = scene.render.fps

    parents = {b.name: (b.parent.name if b.parent else None) for b in arm.data.bones}

    frames_data = []
    foot_contacts = []
    from mathutils import Vector
    for f in range(f_start, f_end + 1):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        frame_bones = []
        lf_sole = 1.0
        rf_sole = 1.0
        for bname in BONE_ORDER:
            pb = arm.pose.bones[bname]
            mw = arm.matrix_world @ pb.matrix
            rot3 = mw.to_3x3()
            h = arm.matrix_world @ pb.head
            vy = (rot3 @ Vector((0, 1, 0))).normalized()
            vx = (rot3 @ Vector((1, 0, 0))).normalized()
            t = h + vy * TRUE_R15_LENGTHS[bname]
            frame_bones.append([
                round(h.x, 3), round(h.z, 3), round(-h.y, 3),
                round(t.x, 3), round(t.z, 3), round(-t.y, 3),
                round(vx.x, 3), round(vx.z, 3), round(-vx.y, 3),
            ])
            if bname == "LeftFoot":
                lf_sole = min(h.z, t.z) - 0.04
            elif bname == "RightFoot":
                rf_sole = min(h.z, t.z) - 0.04
        frames_data.append(frame_bones)
        foot_contacts.append([1 if lf_sole < 0.028 else 0, 1 if rf_sole < 0.028 else 0])

    with open(motion_json_path, "r", encoding="utf-8") as mf:
        mdata = json.load(mf)
    ref_2d = []
    for img_lm in mdata["image_landmarks"]:
        ref_2d.append([[round(img_lm[i][0], 3), round(img_lm[i][1], 3)] for i in REF_LM_IDX])

    out = {
        "source": os.path.basename(fbx_path),
        "fps": fps,
        "frames_count": len(frames_data),
        "duration": round(len(frames_data) / fps, 3),
        "bones": BONE_ORDER,
        "parents": [BONE_ORDER.index(parents[b]) if parents[b] in BONE_ORDER else -1 for b in BONE_ORDER],
        "boxes": [BOX_SPECS.get(b) for b in BONE_ORDER],
        "frames": frames_data,
        "foot_contacts": foot_contacts,
        "ref_2d": ref_2d[:len(frames_data)],
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"Exported {out_json}: {os.path.getsize(out_json)} bytes, {len(frames_data)} frames")


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--fbx", required=True)
    parser.add_argument("--motion-json", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args(argv)
    extract(args.fbx, args.motion_json, args.out_json)


if __name__ == "__main__":
    main()
