# AI Smart Glasses Platform (Blind-Assist Modes)

This repository provides a share-ready smart-glasses runtime focused on blind-user assistance with clear modes, robust command routing, and real-time safety guidance.

## Core Capabilities
- Real-time object detection and classification.
- Scene understanding (`street`, `room`, `store`).
- Path guidance with lane corridor + target direction.
- OCR text reading mode.
- Color-aware nearby object warnings.
- Voice + keyboard mode control.

## Modes
- `assist` (default): balanced scene + navigation guidance.
- `navigation`: path-first concise guidance.
- `read`: OCR-focused text reading.
- `explore`: rich scene/object summary.

## Run (Recommended)
No YAML editing needed.

```bash
cd /Users/aryanmhalsank/Documents/Playground/smart_glasses_offline
python easy_run.py --preset meta --voice on --debug on
```

One-click shell launcher:
```bash
./run_smart_glasses.sh
```

Other presets:
```bash
python easy_run.py --preset fast --voice off --debug on
python easy_run.py --preset balanced --voice on --debug on
```

## Keyboard Controls
- `0` assist mode
- `1` navigation mode
- `2` read mode
- `3` explore mode
- `r` one-time OCR read
- `q` quit

## Voice Commands (Hands-Free)
- `assist mode`
- `navigation mode`
- `read mode`
- `explore mode`
- `scan text` / `read text`
- `where am i`
- `describe scene`
- `what color`
- `classify objects`
- `pause guidance` / `quiet mode`
- `resume guidance` / `normal mode`
- `repeat`
- `help`
- `exit app`

## Voice Diagnostics
```bash
python tools/voice_diagnostics.py --engine google_online --seconds 20
```

## Profiles
- `configs/profile_fast.yaml`: lowest lag demo profile.
- `configs/profile_balanced.yaml`: quality/speed balance.
- `configs/profile_accurate.yaml`: higher quality, heavier runtime.
- `configs/profile_meta_16gb.yaml`: high-accuracy 16 GB target profile.

## Model Files
Place detector models in:
- `assets/models/`

Current packaged defaults:
- `yolov8s.pt`
- `yolov8x.pt`

## Packaging for Sharing
```bash
bash tools/package_share.sh
```
Creates:
- `dist/smart_glasses_share.zip`
