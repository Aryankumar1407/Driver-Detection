#!/usr/bin/env bash
set -e
# Example: download recommended Kaggle datasets via kaggle CLI
# Ensure: place kaggle.json in ~/.kaggle/ and chmod 600 ~/.kaggle/kaggle.json

mkdir -p data
cd data

echo "Downloading: Driver Drowsiness Dataset (DDD)"
kaggle datasets download -d ismailnasri20/driver-drowsiness-dataset-ddd -p . --unzip || echo "skip if not available"

echo "Downloading: UTA Real-Life Drowsiness Dataset (RLDD) subset (if present)"
kaggle datasets download -d rishab260/uta-reallife-drowsiness-dataset -p . --unzip || echo "skip if not available"

echo "Downloading: State Farm Distracted Driver (if public) - may require manual download"
# State Farm dataset may not be downloadable via kaggle CLI depending on competition status.

echo "Downloading: Yawn datasets"
kaggle datasets download -d davidvazquezcic/yawn-dataset -p . --unzip || echo "skip if not available"
kaggle datasets download -d serenaraju/yawn-eye-dataset-new -p . --unzip || echo "skip if not available"

echo "Downloading: Head pose datasets"
kaggle datasets download -d khaledashrafm3wad/head-pose-estimation-data-pitch-roll-yaw -p . --unzip || echo "skip if not available"

echo 'Done. Organize datasets into folders: data/face, data/video_clips, data/audio, data/telemetry'
