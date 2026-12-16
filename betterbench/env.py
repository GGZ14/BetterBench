"""Best-effort environment fingerprint for reproducibility (plan §6.5)."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import time
from typing import Any


def _run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=8)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        return None
    return None


def cpu_info() -> dict[str, Any]:
    name = None
    if platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
                for line in f:
                    key, _, value = line.partition(":")
                    if key.strip() in ("model name", "Hardware") and value.strip():
                        name = value.strip()
                        break
        except OSError:
            pass
    elif platform.system() == "Darwin":
        name = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    elif platform.system() == "Windows":
        name = _run(["powershell.exe", "-NoProfile", "-Command",
                     "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"])
    return {"model": name or platform.processor() or platform.machine(),
            "logical_cpus": os.cpu_count()}


def memory_bytes() -> int | None:
    try:
        if platform.system() == "Darwin":
            total = int(_run(["sysctl", "-n", "hw.memsize"]) or 0)
        elif platform.system() == "Windows":
            total = int(_run(["powershell.exe", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"]) or 0)
        else:
            pages = os.sysconf("SC_PHYS_PAGES")
            total = pages * os.sysconf("SC_PAGE_SIZE") if pages > 0 else 0
        return total if total > 0 else None
    except (AttributeError, OSError, ValueError):
        return None


def _display_adapters() -> list[str]:
    """Fallback when vendor telemetry tools are unavailable."""
    if platform.system() == "Darwin":
        raw = _run(["system_profiler", "SPDisplaysDataType", "-json"])
        try:
            cards = json.loads(raw or "{}").get("SPDisplaysDataType", [])
            return [c["sppci_model"] for c in cards if c.get("sppci_model")]
        except (ValueError, TypeError, AttributeError):
            return []
    if platform.system() == "Windows":
        return (_run(["powershell.exe", "-NoProfile", "-Command",
                      "(Get-CimInstance Win32_VideoController).Name"]) or "").splitlines()
    if shutil.which("lspci"):
        lines = (_run(["lspci"]) or "").splitlines()
        return [line.partition(": ")[2] for line in lines
                if any(kind in line for kind in ("VGA compatible controller:", "3D controller:",
                                                  "Display controller:"))]
    return []


def gpu_info() -> dict[str, Any]:
    """Ask every vendor telemetry tool present; never stop at the first.

    A mixed-vendor host can have rocm-smi answering for an AMD card while an
    NVIDIA card serves the endpoint, so recording only the first tool hides
    the card that ran the benchmark. Never fails; returns {} if nothing found.
    """
    info: dict[str, Any] = {}
    if shutil.which("rocm-smi"):
        name = _run(["rocm-smi", "--showproductname", "--csv"])
        clk = _run(["rocm-smi", "--showsclkrange"])
        if name:
            info["rocm_smi_productname"] = name.splitlines()
        if clk:
            info["sclk_range_raw"] = clk.splitlines()[:4]
    if shutil.which("nvidia-smi"):
        q = _run(["nvidia-smi",
                  "--query-gpu=name,driver_version,clocks.sm,temperature.gpu,power.draw",
                  "--format=csv,noheader"])
        if q:
            info["nvidia_smi"] = q.splitlines()
    vendors = (["amd"] if info.get("rocm_smi_productname") else []) + \
              (["nvidia"] if info.get("nvidia_smi") else [])
    if vendors:
        info["vendor"] = "+".join(vendors)
    if not (info.get("nvidia_smi") or info.get("rocm_smi_productname")):
        adapters = _display_adapters()
        if adapters:
            info["models"] = adapters
    return info


def fingerprint(endpoint: str, model: str, extra: dict | None = None) -> dict[str, Any]:
    fp = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "endpoint": endpoint,
        "model": model,
        "cpu": cpu_info(),
        "memory_bytes": memory_bytes(),
        "gpu": gpu_info(),
    }
    if extra:
        # Never let caller-supplied metadata shadow a measured fact: --note
        # host=whatever must not overwrite the real host this ran on.
        clash = sorted(set(extra) & set(fp))
        if clash:
            raise ValueError(f"metadata keys collide with the environment "
                             f"fingerprint: {', '.join(clash)}")
        fp.update(extra)
    return fp


def content_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True,
                                     default=str).encode()).hexdigest()[:16]
