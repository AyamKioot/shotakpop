#!/usr/bin/env bash
set -euo pipefail

# Ensure non-interactive bash shells execute ~/.bashrc cleanly
if [ -f "$HOME/.bashrc" ]; then
  sed -i '/case \$- in/,/esac/d' "$HOME/.bashrc" 2>/dev/null || true
fi

# System packages for FFmpeg, headless Blender (+ FBX exporter python3-numpy), and OpenCV/MediaPipe runtime libs
sudo DEBIAN_FRONTEND=noninteractive apt-get update -y
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
  ffmpeg \
  blender \
  python3-numpy \
  curl \
  libgl1 \
  libglib2.0-0 \
  libegl1 \
  libgles2 \
  libsm6 \
  libxext6 \
  libxrender1

# Python packages for Roblox R15 motion capture pipeline
pip3 install --no-input --upgrade pip
pip3 install --no-input opencv-python-headless mediapipe scipy yt-dlp

# Download MediaPipe Tasks PoseLandmarker models if not already present
MODEL_DIR="$HOME/r15_mocap/models"
mkdir -p "$MODEL_DIR"
if [ ! -s "$MODEL_DIR/pose_landmarker_heavy.task" ]; then
  curl -fsSL -o "$MODEL_DIR/pose_landmarker_heavy.task" \
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
fi
if [ ! -s "$MODEL_DIR/pose_landmarker_full.task" ]; then
  curl -fsSL -o "$MODEL_DIR/pose_landmarker_full.task" \
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
fi

echo "Environment setup complete. Models in $MODEL_DIR:"
ls -lh "$MODEL_DIR"
