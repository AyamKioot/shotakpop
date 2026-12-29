# `shotakpop` — Roblox R15 Motion Capture & Emote Pipeline

Repository publik berisi seluruh kode pipeline, rig Roblox R15, hasil animasi final (**Emote #23** & **Emote #1**), preview 3D Android offline, laporan evaluasi/validasi, skrip setup environment, serta **`HANDOFF_MEMORY.md`** untuk memindahkan seluruh konteks proyek ke akun Antigravity baru.

---

## Cara Lanjut di Akun Antigravity Baru (Copy-Paste Prompt)

1. Di akun Antigravity barumu, hubungkan GitHub lalu buat **Project baru** dan lampirkan repository **`AyamKioot/shotakpop`**.
2. Kirim pesan ini di chat baru:

```text
Baca file HANDOFF_MEMORY.md di root repository ini untuk memulihkan seluruh konteks, aturan kerja, dan status terakhir proyek Roblox R15 Emote. Jalankan bash env-setup.sh untuk menyiapkan environment (FFmpeg, Blender headless + python3-numpy, Python, OpenCV, MediaPipe Tasks + model .task, SciPy, yt-dlp), lalu simpan ringkasan pipeline ini sebagai skill agar sesi berikutnya otomatis ingat. Konfirmasi jika semua sudah siap untuk melanjutkan proyek.
```

---

## Akses Cepat Hasil Utama

### Emote #23 (`@gl_9986` — Person A baju belang hitam-putih, celana #23)
- **File ZIP Final (8.03 MB, 24 file bersih):** [`r15_emote23_project/output/roblox_r15_emote23_final.zip`](r15_emote23_project/output/roblox_r15_emote23_final.zip)
- **Animasi FBX Final (Roblox R15 16-bone, 200f @ 30 FPS = 6.67s):** [`r15_emote23_project/output/emote.fbx`](r15_emote23_project/output/emote.fbx)
- **Preview 3D Android Offline (Standalone HTML):** [`artifacts/roblox_r15_emote23_preview.html`](artifacts/roblox_r15_emote23_preview.html)
- **Video Perbandingan (`REF | BASELINE | FINAL`, tanpa audio):** [`r15_emote23_project/output/comparison_preview.mp4`](r15_emote23_project/output/comparison_preview.mp4)
- **Video Tracking Skeleton:** [`r15_emote23_project/output/tracking_preview.mp4`](r15_emote23_project/output/tracking_preview.mp4)
- **Laporan Evaluasi & Validasi:** [`evaluation_report.md`](r15_emote23_project/output/evaluation_report.md) · [`validation_report.md`](r15_emote23_project/output/validation_report.md) · [`README.md`](r15_emote23_project/output/README.md)

### Emote #1 (`@d.cidoriii`)
- **Animasi FBX Final:** [`r15_emote_project/output/emote.fbx`](r15_emote_project/output/emote.fbx)
- **Preview 3D Android Offline:** [`artifacts/roblox_r15_emote_preview.html`](artifacts/roblox_r15_emote_preview.html)

### Memori & Setup Environment
- **Full Memory Handoff:** [`HANDOFF_MEMORY.md`](HANDOFF_MEMORY.md)
- **Auto Environment Setup:** [`env-setup.sh`](env-setup.sh)
