#!/usr/bin/env python3

"""
Smart Glasses - Unified Launcher
All-in-one intelligent assistance system
"""

import argparse
import sys
import subprocess

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Smart Glasses - Unified System")
    p.add_argument("--config", help="Configuration file path")
    p.add_argument("--camera", type=int, default=0, help="Camera device index")
    p.add_argument("--debug", action="store_true", help="Enable debug mode")
    return p.parse_args()

def main():
    args = parse_args()
    
    print("👓 Smart Glasses - Unified System")
    print("=" * 40)
    print("✅ All features enabled by default:")
    print("   🎤 Voice Commands")
    print("   🧭 Smart Navigation") 
    print("   👁️  Vision Processing")
    print("   ⚠️  Safety Alerts")
    print("   📖 OCR Reading")
    print("=" * 40)
    
    # Launch unified system
    cmd = [sys.executable, "smart_glasses_unified.py"]
    
    if args.config:
        cmd.extend(["--config", args.config])
    
    cmd.extend(["--camera", str(args.camera)])
    
    if args.debug:
        cmd.append("--debug")
    
    try:
        print("🚀 Starting unified system...")
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n🛑 Stopped by user")
    except subprocess.CalledProcessError as e:
        print(f"❌ System error: {e}")
        sys.exit(1)
    except FileNotFoundError:
        print("❌ Unified system not found. Make sure smart_glasses_unified.py exists.")
        sys.exit(1)

if __name__ == "__main__":
    main()
