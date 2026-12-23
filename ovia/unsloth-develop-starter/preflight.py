#!/usr/bin/env python3
"""Check whether this machine can attempt the documented local path.

Documented target: Qwen4 35B A3B GGUF LoRA on 8 GB VRAM with 32 GB RAM.
This script measures and reports. It downloads nothing and trains nothing.
"""
import json, platform, shutil, subprocess

def gpu():
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        name, mib = out.stdout.strip().splitlines()[0].rsplit(",", 1)
        return {"name": name.strip(), "vram_gb": round(int(mib)/1024, 1)}
    except Exception:
        return None

def ram_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1])/1048576, 1)
    except OSError:
        pass
    return None

def main():
    g, ram = gpu(), ram_gb()
    disk = round(shutil.disk_usage(".").free/1e9, 1)
    ready = bool(g and g["vram_gb"] >= 8 and ram and ram >= 32)
    print(json.dumps({
        "platform": platform.platform(), "python": platform.python_version(),
        "gpu": g, "ram_gb": ram, "disk_free_gb": disk,
        "documented_target": "8 GB VRAM, 32 GB RAM",
        "local_path_ready": ready,
        "route": "local run" if ready else "free Colab or Kaggle notebook, or a workstation that meets the target",
    }, indent=2))

if __name__ == "__main__":
    main()
