#!/usr/bin/env python3
"""
Standalone Android Interactive 3D Preview Builder for Roblox R15 Emote #23.

Injects real evaluated JSON payloads (final + optional baseline animation_data.json)
and base64-encoded downloadable binary/JSON deliverables (emote.fbx, emote.glb,
motion_data.json, optional tracking_preview.mp4) into preview/index.html to produce
the self-contained offline Android HTML artifact roblox_r15_emote23_preview.html.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

PLACEHOLDER = "/*__INJECT_PAYLOAD_HERE__*/"
DEFAULT_TEMPLATE = "/home/antigravity/r15_emote23_project/preview/index.html"
DEFAULT_OUT = (
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "81750569-8074-42b6-bff3-7f3b0860eb3c/roblox_r15_emote23_preview.html"
)
FORBIDDEN_OUT_NAME = "roblox_r15_emote_preview.html"


def _escape_js_json(obj: object) -> str:
    """Serialize JSON safely for inline <script> injection (prevents </script> breakout)."""
    return json.dumps(obj, separators=(",", ":")).replace("</", "<\\/")


def _b64_file(path: str) -> tuple[str, int]:
    raw = Path(path).read_bytes()
    return base64.b64encode(raw).decode("ascii"), len(raw)


def _verify_inline_js(html: str) -> None:
    """Extract inline <script> blocks (without src=...) and run node --check on each."""
    node_bin = shutil.which("node")
    if not node_bin:
        print("Warning: node not found; skipping inline JS syntax verification.")
        return

    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, flags=re.S | re.I)
    if not scripts:
        raise RuntimeError("No inline <script> blocks found in generated HTML.")

    for idx, js in enumerate(scripts):
        if not js.strip():
            continue
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
            tf.write(js)
            tmp_path = tf.name
        try:
            proc = subprocess.run([node_bin, "--check", tmp_path], capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"Inline script #{idx} failed node --check:\n{proc.stderr}")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    print(f"Verified {len(scripts)} inline <script> block(s) with node --check: OK")


def build_standalone(
    template_path: str,
    final_json_path: str,
    out_html_path: str,
    fbx_path: str,
    baseline_json_path: str | None = None,
    glb_path: str | None = None,
    motion_json_path: str | None = None,
    ref_video_path: str | None = None,
    embed_video: bool = False,
    verify_js: bool = True,
    write_metadata: bool = False,
) -> None:
    out_p = Path(out_html_path)
    if out_p.name == FORBIDDEN_OUT_NAME:
        raise ValueError(f"Refusing to overwrite prior project artifact {FORBIDDEN_OUT_NAME}!")

    template = Path(template_path).read_text(encoding="utf-8")
    if PLACEHOLDER not in template:
        raise RuntimeError(f"Placeholder {PLACEHOLDER!r} not found in {template_path}")

    final_data = json.loads(Path(final_json_path).read_text(encoding="utf-8"))
    if not final_data.get("frames") or final_data.get("frames_count", 0) <= 0:
        raise RuntimeError(f"{final_json_path} contains no animation frames.")

    chunks: list[str] = [
        "window.__STANDALONE__ = true;",
        f"window.__EMOTE_DATA__ = {_escape_js_json(final_data)};",
    ]
    sizes: dict[str, int] = {"final_json": os.path.getsize(final_json_path)}

    if baseline_json_path and os.path.isfile(baseline_json_path):
        base_data = json.loads(Path(baseline_json_path).read_text(encoding="utf-8"))
        chunks.append(f"window.__BASE_DATA__ = {_escape_js_json(base_data)};")
        sizes["baseline_json"] = os.path.getsize(baseline_json_path)

    fbx_b64, fbx_sz = _b64_file(fbx_path)
    chunks.append(f'window.__FBX_B64__ = "{fbx_b64}";')
    chunks.append(f'window.__FBX_NAME__ = {json.dumps(os.path.basename(fbx_path))};')
    sizes["fbx"] = fbx_sz

    if glb_path and os.path.isfile(glb_path):
        glb_b64, glb_sz = _b64_file(glb_path)
        chunks.append(f'window.__GLB_B64__ = "{glb_b64}";')
        chunks.append(f'window.__GLB_NAME__ = {json.dumps(os.path.basename(glb_path))};')
        sizes["glb"] = glb_sz

    if motion_json_path and os.path.isfile(motion_json_path):
        mot_b64, mot_sz = _b64_file(motion_json_path)
        chunks.append(f'window.__MOTION_B64__ = "{mot_b64}";')
        chunks.append(f'window.__MOTION_NAME__ = {json.dumps(os.path.basename(motion_json_path))};')
        sizes["motion_json"] = mot_sz

    if embed_video and ref_video_path and os.path.isfile(ref_video_path):
        vid_b64, vid_sz = _b64_file(ref_video_path)
        chunks.append(f'window.__REF_VIDEO_B64__ = "{vid_b64}";')
        sizes["ref_video"] = vid_sz

    injected = "\n".join(chunks)
    final_html = template.replace(PLACEHOLDER, injected, 1)

    if verify_js:
        _verify_inline_js(final_html)

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(final_html, encoding="utf-8")

    if write_metadata:
        fps = final_data.get("fps", 30)
        fc = final_data.get("frames_count", 0)
        dur = final_data.get("duration", 0)
        jumps = final_data.get("landmark_summary", {}).get("jump_count", 0)
        meta_path = Path(str(out_p) + ".metadata.json")
        meta_obj = {
            "summary": (
                f"Interactive Android-friendly 3D Studio Preview of Roblox R15 Emote #23 "
                f"({fc} frames @ {fps} FPS, {dur:.2f}s, {jumps} jump segment(s), evaluated directly from emote.fbx) "
                f"with frame-stepping (-1f/+1f), jump phase HUD, 3-state foot contact markers, "
                f"Baseline vs Final compare, synchronized reference overlay, and offline FBX/GLB/JSON downloads."
            ),
            "updatedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "userFacing": True,
        }
        meta_path.write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")
        print(f"Wrote artifact metadata: {meta_path}")

    total_sz = out_p.stat().st_size
    parts = ", ".join(f"{k}={v:,}B" for k, v in sizes.items())
    print(f"Built standalone preview: {out_p} ({total_sz:,} bytes | {parts})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build self-contained Android HTML preview artifact for Emote #23.")
    parser.add_argument("--template", default=DEFAULT_TEMPLATE, help="Path to preview/index.html.")
    parser.add_argument("--final-json", required=True, help="Path to final animation_data.json.")
    parser.add_argument("--baseline-json", default=None, help="Optional path to baseline_animation_data.json.")
    parser.add_argument("--fbx", required=True, help="Path to final output/emote.fbx.")
    parser.add_argument("--glb", default=None, help="Optional path to final output/emote.glb.")
    parser.add_argument("--motion-json", default=None, help="Optional path to output/motion_data.json.")
    parser.add_argument("--ref-video", default=None, help="Optional path to output/tracking_preview.mp4.")
    parser.add_argument("--embed-video", action="store_true", help="Base64-embed --ref-video inside standalone HTML.")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Destination standalone HTML file path.")
    parser.add_argument("--no-verify-js", action="store_true", help="Skip node --check verification.")
    parser.add_argument("--write-metadata", action="store_true", help="Also write sibling .metadata.json artifact file.")
    args = parser.parse_args()

    build_standalone(
        template_path=args.template,
        final_json_path=args.final_json,
        out_html_path=args.out,
        fbx_path=args.fbx,
        baseline_json_path=args.baseline_json,
        glb_path=args.glb,
        motion_json_path=args.motion_json,
        ref_video_path=args.ref_video,
        embed_video=args.embed_video,
        verify_js=not args.no_verify_js,
        write_metadata=args.write_metadata,
    )


if __name__ == "__main__":
    main()
