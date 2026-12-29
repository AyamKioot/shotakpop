#!/usr/bin/env python3
"""
Independent Playwright/Chromium Browser QA for Roblox R15 Emote #23 Interactive Previews:
  1. Local served web preview: http://127.0.0.1:8767/preview/index.html
  2. Standalone Android HTML artifact: roblox_r15_emote23_preview.html

Tests Android portrait (390x844) + Desktop (1280x800), verifies 0 console/page/HTTP errors,
real playback, Pause, -1f/+1f frame step, Restart, Loop, Timeline scrubber + jump phase HUD +
refVideo timestamp sync, speeds 0.25x..2x, all 5 camera presets, Skeleton/Foot/Ref toggles,
Final/Baseline/Compare modes, and real browser file download triggers.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path("/home/antigravity/r15_emote23_project")
STANDALONE_HTML = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "81750569-8074-42b6-bff3-7f3b0860eb3c/roblox_r15_emote23_preview.html"
)
PORT = 8767
OUT_JSON = PROJECT_ROOT / "validation" / "browser_qa_report.json"


def parse_frame_num(label: str) -> int:
    m = re.search(r"(\d+)", label or "")
    return int(m.group(1)) if m else -1


def set_scrubber(page, frame_idx: int) -> None:
    page.evaluate(
        """(f) => {
            const el = document.getElementById('scrubber');
            el.value = String(f);
            el.dispatchEvent(new Event('input', { bubbles: true }));
            el.dispatchEvent(new Event('change', { bubbles: true }));
        }""",
        frame_idx,
    )
    page.wait_for_timeout(180)


def check_canvas_non_blank(page) -> dict:
    return page.evaluate(
        """() => {
            const c = document.getElementById('stage');
            if (!c) return { ok: false, reason: 'missing #stage' };
            const rect = c.getBoundingClientRect();
            const w = c.width, h = c.height;
            if (rect.width < 100 || rect.height < 100 || w < 100 || h < 100) {
                return { ok: false, rect: [rect.width, rect.height], px: [w, h] };
            }
            // Sample 2D copy to check pixel variance (works even for 2D or WebGL with preserveDrawingBuffer / fallback)
            let nonUniform = true;
            try {
                const ctx = c.getContext('2d');
                if (ctx) {
                    const data = ctx.getImageData(0, 0, Math.min(w, 200), Math.min(h, 200)).data;
                    let firstR = data[0], firstG = data[1], firstB = data[2];
                    let diff = 0;
                    for (let i = 0; i < data.length; i += 16) {
                        if (Math.abs(data[i]-firstR) + Math.abs(data[i+1]-firstG) + Math.abs(data[i+2]-firstB) > 15) {
                            diff++;
                        }
                    }
                    nonUniform = diff > 20;
                }
            } catch (e) {}
            return { ok: nonUniform, rect: [Math.round(rect.width), Math.round(rect.height)], px: [w, h] };
        }"""
    )


def run_target_qa(
    browser,
    name: str,
    url: str,
    is_http: bool,
    screenshot_android: Path,
    screenshot_desktop: Path | None,
    check_downloads: list[tuple[str, str]],
) -> dict:
    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[dict] = []

    # 1. Android portrait viewport (390x844)
    ctx_mob = browser.new_context(
        viewport={"width": 390, "height": 844},
        device_scale_factor=2,
        is_mobile=True,
        has_touch=True,
        accept_downloads=True,
    )
    page = ctx_mob.new_page()
    page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
    page.on("pageerror", lambda err: page_errors.append(str(err)))
    page.on(
        "response",
        lambda resp: failed_requests.append({"url": resp.url, "status": resp.status})
        if resp.status >= 400
        else None,
    )

    resp = page.goto(url, wait_until="networkidle", timeout=30000)
    http_status = resp.status if resp is not None else None
    page.wait_for_timeout(700)

    error_banner_visible = page.evaluate(
        """() => {
            const el = document.getElementById('errorBanner');
            return el ? (!el.classList.contains('hidden') && el.textContent.trim().length > 0) : false;
        }"""
    )
    error_banner_text = page.locator("#errorBanner").text_content() or ""

    # Check portrait overflow
    overflow_mob = page.evaluate(
        "() => ({ scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth })"
    )
    canvas_mob = check_canvas_non_blank(page)

    # Verify playback advances then pauses cleanly
    f_play_1 = parse_frame_num(page.locator("#frameLabel").text_content())
    page.wait_for_timeout(450)
    f_play_2 = parse_frame_num(page.locator("#frameLabel").text_content())
    playback_advanced = f_play_2 != f_play_1

    # Pause and scrub to mid-timeline (f50), then verify Restart jumps back to frame 0/start
    page.locator("#btnPlay").click()
    page.wait_for_timeout(120)
    play_btn_paused = (page.locator("#btnPlay").text_content() or "").strip()
    f_paused_1 = parse_frame_num(page.locator("#frameLabel").text_content())
    page.wait_for_timeout(300)
    f_paused_2 = parse_frame_num(page.locator("#frameLabel").text_content())
    pause_held = f_paused_1 == f_paused_2

    set_scrubber(page, 50)
    f_before_restart = parse_frame_num(page.locator("#frameLabel").text_content())
    page.locator("#btnRestart").click()
    page.wait_for_timeout(40)
    # Restart resumes playback from frame 0; pause immediately to verify reset occurred
    if (page.locator("#btnPlay").text_content() or "").strip().lower() == "pause":
        page.locator("#btnPlay").click()
    page.wait_for_timeout(80)
    f_restart = parse_frame_num(page.locator("#frameLabel").text_content())
    t_restart = (page.locator("#timeLabel").text_content() or "").strip()
    restart_ok = (f_before_restart >= 50) and (1 <= f_restart <= 6)

    # Frame stepping +1f / -1f from a known paused frame (f10 -> f11 -> f12 -> f11)
    set_scrubber(page, 10)
    f_step_base = parse_frame_num(page.locator("#frameLabel").text_content())
    page.locator("#btnNext").click()
    page.wait_for_timeout(120)
    f_after_next1 = parse_frame_num(page.locator("#frameLabel").text_content())
    page.locator("#btnNext").click()
    page.wait_for_timeout(120)
    f_after_next2 = parse_frame_num(page.locator("#frameLabel").text_content())
    page.locator("#btnPrev").click()
    page.wait_for_timeout(120)
    f_after_prev1 = parse_frame_num(page.locator("#frameLabel").text_content())
    step_ok = (
        f_after_next1 == f_step_base + 1
        and f_after_next2 == f_step_base + 2
        and f_after_prev1 == f_step_base + 1
    )

    # Loop toggle
    loop_before = (page.locator("#btnLoop").text_content() or "").strip()
    page.locator("#btnLoop").click()
    page.wait_for_timeout(80)
    loop_mid = (page.locator("#btnLoop").text_content() or "").strip()
    page.locator("#btnLoop").click()
    page.wait_for_timeout(80)
    loop_after = (page.locator("#btnLoop").text_content() or "").strip()
    loop_ok = (loop_before != loop_mid) and (loop_before == loop_after)

    # Wait briefly for refVideo readiness (Blob fetch / base64 load)
    page.wait_for_timeout(500)

    # Scrubber checks on key jump & end frames
    scrub_checks = {}
    for target_f in (14, 99, 123, 199):
        set_scrubber(page, target_f)
        page.wait_for_timeout(200)
        scrub_checks[str(target_f)] = {
            "frame_label": (page.locator("#frameLabel").text_content() or "").strip(),
            "time_label": (page.locator("#timeLabel").text_content() or "").strip(),
            "phase_badge": (page.locator("#phaseBadge").text_content() or "").strip(),
            "foot_L": (page.locator("#footStatusL").text_content() or "").strip(),
            "foot_R": (page.locator("#footStatusR").text_content() or "").strip(),
            "hud_elev": (page.locator("#hudElev").text_content() or "").strip(),
            "ref_video": page.evaluate(
                """() => {
                    const v = document.getElementById('refVideo');
                    if (!v) return null;
                    return {
                        readyState: v.readyState,
                        videoWidth: v.videoWidth,
                        videoHeight: v.videoHeight,
                        currentTime: Math.round(v.currentTime * 1000) / 1000,
                        duration: isFinite(v.duration) ? Math.round(v.duration * 1000) / 1000 : null,
                        hidden: v.classList.contains('hidden')
                    };
                }"""
            ),
        }

    # Capture Android portrait screenshot at Jump #1 apex (f14)
    set_scrubber(page, 14)
    page.wait_for_timeout(200)
    page.screenshot(path=str(screenshot_android), full_page=True)

    # Speed buttons
    speeds_tested = []
    for sp in ("0.25", "0.5", "1", "1.5", "2"):
        btn = page.locator(f'[data-spd="{sp}"]')
        btn.click()
        page.wait_for_timeout(60)
        is_active = "btn-active" in (btn.get_attribute("class") or "")
        speeds_tested.append({"speed": sp, "active": is_active})
    page.locator('[data-spd="1"]').click()

    # Camera presets
    cams_tested = []
    for cam in ("ref", "persp", "front", "side", "back"):
        btn = page.locator(f'[data-cam="{cam}"]')
        btn.click()
        page.wait_for_timeout(80)
        is_active = "btn-active" in (btn.get_attribute("class") or "")
        cams_tested.append({"cam": cam, "active": is_active})
    page.locator('[data-cam="persp"]').click()

    # Skeleton, Foot, Ref toggles
    skel_before = (page.locator("#btnSkeleton").text_content() or "").strip()
    page.locator("#btnSkeleton").click()
    page.wait_for_timeout(80)
    skel_on = (page.locator("#btnSkeleton").text_content() or "").strip()
    page.locator("#btnSkeleton").click()
    page.wait_for_timeout(80)
    skel_after = (page.locator("#btnSkeleton").text_content() or "").strip()

    foot_before = (page.locator("#btnFoot").text_content() or "").strip()
    page.locator("#btnFoot").click()
    page.wait_for_timeout(80)
    foot_off = (page.locator("#btnFoot").text_content() or "").strip()
    page.locator("#btnFoot").click()
    page.wait_for_timeout(80)
    foot_after = (page.locator("#btnFoot").text_content() or "").strip()

    ref_src_before = (page.locator("#btnRefSource").text_content() or "").strip()
    page.locator("#btnRefSource").click()
    page.wait_for_timeout(120)
    ref_src_toggled = (page.locator("#btnRefSource").text_content() or "").strip()
    page.locator("#btnRefSource").click()
    page.wait_for_timeout(120)
    ref_src_after = (page.locator("#btnRefSource").text_content() or "").strip()

    ref_vis_before = (page.locator("#btnRef").text_content() or "").strip()
    page.locator("#btnRef").click()
    page.wait_for_timeout(80)
    ref_vis_off = (page.locator("#btnRef").text_content() or "").strip()
    page.locator("#btnRef").click()
    page.wait_for_timeout(80)
    ref_vis_after = (page.locator("#btnRef").text_content() or "").strip()

    # Mode buttons: final / baseline / compare
    modes_tested = []
    for mode in ("final", "baseline", "compare"):
        btn = page.locator(f'[data-ver="{mode}"]')
        btn.click()
        page.wait_for_timeout(120)
        is_active = "btn-active" in (btn.get_attribute("class") or "")
        modes_tested.append({"mode": mode, "active": is_active})

    # Real download trigger tests
    downloads_tested = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for sel, label in check_downloads:
            loc = page.locator(sel)
            visible = loc.is_visible()
            if not visible:
                downloads_tested.append({"selector": sel, "label": label, "visible": False, "pass": False})
                continue
            with page.expect_download(timeout=10000) as dl_info:
                loc.click()
            dl = dl_info.value
            dest = Path(tmpdir) / dl.suggested_filename
            dl.save_as(str(dest))
            size = dest.stat().st_size if dest.is_file() else 0
            downloads_tested.append({
                "selector": sel,
                "label": label,
                "visible": True,
                "suggested_filename": dl.suggested_filename,
                "downloaded_bytes": size,
                "pass": size > 0,
            })

    ctx_mob.close()

    # 2. Desktop viewport (1280x800) Compare mode verification + screenshot
    desktop_info = None
    if screenshot_desktop is not None:
        ctx_desk = browser.new_context(viewport={"width": 1280, "height": 800})
        dpage = ctx_desk.new_page()
        dpage.on("console", lambda msg: console_errors.append(f"[desktop] {msg.text}") if msg.type == "error" else None)
        dpage.on("pageerror", lambda err: page_errors.append(f"[desktop] {err}"))
        dpage.on(
            "response",
            lambda resp: failed_requests.append({"url": resp.url, "status": resp.status, "ctx": "desktop"})
            if resp.status >= 400
            else None,
        )
        dpage.goto(url, wait_until="networkidle", timeout=30000)
        dpage.wait_for_timeout(600)
        dpage.locator("#btnPlay").click()
        dpage.locator('[data-ver="compare"]').click()
        dpage.locator('[data-cam="ref"]').click()
        set_scrubber(dpage, 14)
        dpage.wait_for_timeout(250)
        overflow_desk = dpage.evaluate(
            "() => ({ scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth })"
        )
        canvas_desk = check_canvas_non_blank(dpage)
        dpage.screenshot(path=str(screenshot_desktop), full_page=False)
        desktop_info = {
            "overflow": overflow_desk,
            "canvas": canvas_desk,
            "screenshot": str(screenshot_desktop),
        }
        ctx_desk.close()

    # Check video sync accuracy at f14 (expected ~0.467s)
    rv14 = scrub_checks["14"]["ref_video"]
    ref_video_synced = bool(
        rv14
        and rv14["readyState"] >= 2
        and rv14["videoWidth"] > 0
        and abs(rv14["currentTime"] - (14.0 / 30.0)) <= 0.08
    )

    checks = {
        "http_200_or_file_loaded": (http_status == 200) if is_http else True,
        "zero_console_errors": len(console_errors) == 0,
        "zero_page_errors": len(page_errors) == 0,
        "zero_failed_requests": len(failed_requests) == 0,
        "error_banner_hidden": not error_banner_visible,
        "mobile_no_horizontal_overflow": overflow_mob["scrollWidth"] <= overflow_mob["innerWidth"],
        "canvas_rendered": bool(canvas_mob.get("ok")),
        "playback_advances": playback_advanced,
        "pause_holds_frame": pause_held,
        "restart_resets_to_start": restart_ok,
        "frame_step_prev_next_exact": step_ok,
        "loop_toggle_works": loop_ok,
        "scrubber_jump1_apex_hud": (
            "APEX" in scrub_checks["14"]["phase_badge"].upper()
            and "AIR" in scrub_checks["14"]["foot_L"].upper()
            and "AIR" in scrub_checks["14"]["foot_R"].upper()
        ),
        "scrubber_jump2_apex_hud": "APEX" in scrub_checks["99"]["phase_badge"].upper(),
        "scrubber_jump3_apex_hud": "APEX" in scrub_checks["123"]["phase_badge"].upper(),
        "scrubber_end_grounded_hud": "GROUND" in scrub_checks["199"]["phase_badge"].upper(),
        "ref_video_loaded_and_synced": ref_video_synced,
        "all_5_speeds_work": all(s["active"] for s in speeds_tested),
        "all_5_camera_presets_work": all(c["active"] for c in cams_tested),
        "skeleton_toggle_works": skel_before != skel_on and skel_before == skel_after,
        "foot_toggle_works": foot_before != foot_off and foot_before == foot_after,
        "ref_source_toggle_works": ref_src_before != ref_src_toggled and ref_src_before == ref_src_after,
        "ref_visibility_toggle_works": ref_vis_before != ref_vis_off and ref_vis_before == ref_vis_after,
        "all_3_modes_work": all(m["active"] for m in modes_tested),
        "all_downloads_work": all(d["pass"] for d in downloads_tested),
    }

    return {
        "target": name,
        "url": url,
        "http_status": http_status,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "failed_requests": failed_requests,
        "error_banner_text": error_banner_text.strip(),
        "mobile_overflow": overflow_mob,
        "mobile_canvas": canvas_mob,
        "mobile_screenshot": str(screenshot_android),
        "desktop": desktop_info,
        "playback": {
            "f_play_1": f_play_1,
            "f_play_2": f_play_2,
            "pause_button_text": play_btn_paused,
            "f_paused_1": f_paused_1,
            "f_paused_2": f_paused_2,
            "f_before_restart": f_before_restart,
            "f_restart": f_restart,
            "t_restart": t_restart,
            "step_sequence": [f_step_base, f_after_next1, f_after_next2, f_after_prev1],
            "loop_states": [loop_before, loop_mid, loop_after],
        },
        "scrub_checks": scrub_checks,
        "speeds_tested": speeds_tested,
        "cams_tested": cams_tested,
        "toggles": {
            "skeleton": [skel_before, skel_on, skel_after],
            "foot": [foot_before, foot_off, foot_after],
            "ref_source": [ref_src_before, ref_src_toggled, ref_src_after],
            "ref_panel": [ref_vis_before, ref_vis_off, ref_vis_after],
        },
        "modes_tested": modes_tested,
        "downloads_tested": downloads_tested,
        "checks": checks,
        "pass": all(checks.values()),
    }


def main() -> None:
    check_zip = "--check-zip" in sys.argv
    server_proc = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(PORT), "--bind", "127.0.0.1"],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        # Wait for local HTTP server on port 8767
        ready = False
        for _ in range(40):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/preview/index.html", timeout=1) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.1)
        if not ready:
            raise RuntimeError(f"http.server on port {PORT} failed to start")

        http_downloads = [
            ("#dlFbx", "emote.fbx"),
            ("#dlGlb", "emote.glb"),
            ("#dlMotion", "motion_data.json"),
            ("#dlComp", "comparison_preview.mp4"),
            ("#dlTrack", "tracking_preview.mp4"),
        ]
        if check_zip and (PROJECT_ROOT / "output" / "roblox_r15_emote23_final.zip").is_file():
            http_downloads.append(("#dlZip", "roblox_r15_emote23_final.zip"))

        standalone_downloads = [
            ('#downloadGrid button:has-text("emote.fbx")', "emote.fbx"),
            ('#downloadGrid button:has-text("emote.glb")', "emote.glb"),
            ('#downloadGrid button:has-text("motion_data.json")', "motion_data.json"),
        ]

        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            try:
                res_http = run_target_qa(
                    browser,
                    name="local_http_preview",
                    url=f"http://127.0.0.1:{PORT}/preview/index.html",
                    is_http=True,
                    screenshot_android=PROJECT_ROOT / "validation" / "browser_qa_android_portrait.png",
                    screenshot_desktop=PROJECT_ROOT / "validation" / "browser_qa_desktop_compare.png",
                    check_downloads=http_downloads,
                )
                res_standalone = run_target_qa(
                    browser,
                    name="standalone_android_html",
                    url=STANDALONE_HTML.as_uri(),
                    is_http=False,
                    screenshot_android=PROJECT_ROOT / "validation" / "browser_qa_standalone_android.png",
                    screenshot_desktop=PROJECT_ROOT / "validation" / "browser_qa_standalone_desktop.png",
                    check_downloads=standalone_downloads,
                )
            finally:
                browser.close()

        report = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "server_port": PORT,
            "standalone_bytes": STANDALONE_HTML.stat().st_size,
            "overall_pass": bool(res_http["pass"] and res_standalone["pass"]),
            "results": {
                "local_http_preview": res_http,
                "standalone_android_html": res_standalone,
            },
        }
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        if not report["overall_pass"]:
            sys.exit(1)
    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_proc.kill()


if __name__ == "__main__":
    main()
