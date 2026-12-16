"""GPU capture on mixed-vendor hosts: every vendor tool present is asked, and
the report shows every recorded card instead of whichever vendor was checked
first."""
from __future__ import annotations

from betterbench import env
from betterbench.report import hardware_summary

ROCM_CSV = ("device,Card Series,Card Model,Card Vendor\n"
            "card0,AMD Radeon AI PRO R9700,0x7551,AMD\n"
            "card1,AMD Radeon Graphics,0x13c0,AMD")
NVIDIA_LINE = "NVIDIA GeForce RTX 5070 Ti, 595.112.07, 2565 MHz, 56, 39.38 W"


def _fake_tools(monkeypatch, *, rocm: bool, nvidia: bool):
    have = {name for name, on in (("rocm-smi", rocm), ("nvidia-smi", nvidia)) if on}
    monkeypatch.setattr(env.shutil, "which",
                        lambda name: f"/usr/bin/{name}" if name in have else None)
    replies = {
        ("rocm-smi", "--showproductname", "--csv"): ROCM_CSV,
        ("rocm-smi", "--showsclkrange"): "GPU[0] : 600Mhz - 2200Mhz",
        ("nvidia-smi", "--query-gpu=name,driver_version,clocks.sm,"
         "temperature.gpu,power.draw", "--format=csv,noheader"): NVIDIA_LINE,
    }
    monkeypatch.setattr(env, "_run", lambda cmd: replies.get(tuple(cmd)))


def test_mixed_host_records_both_vendors(monkeypatch):
    _fake_tools(monkeypatch, rocm=True, nvidia=True)
    info = env.gpu_info()
    assert info["rocm_smi_productname"][1].startswith("card0,AMD Radeon AI PRO R9700")
    assert info["nvidia_smi"] == [NVIDIA_LINE]
    assert info["vendor"] == "amd+nvidia"


def test_nvidia_only_host_is_unchanged(monkeypatch):
    _fake_tools(monkeypatch, rocm=False, nvidia=True)
    info = env.gpu_info()
    assert info == {"vendor": "nvidia", "nvidia_smi": [NVIDIA_LINE]}


def test_amd_only_host_is_unchanged(monkeypatch):
    _fake_tools(monkeypatch, rocm=True, nvidia=False)
    info = env.gpu_info()
    assert set(info) == {"vendor", "rocm_smi_productname", "sclk_range_raw"}
    assert info["vendor"] == "amd"


def test_mixed_host_header_lists_every_card():
    gpu = {"rocm_smi_productname": ROCM_CSV.splitlines(), "nvidia_smi": [NVIDIA_LINE],
           "vendor": "amd+nvidia"}
    assert hardware_summary({"gpu": gpu})["GPU"] == (
        "NVIDIA GeForce RTX 5070 Ti · AMD Radeon AI PRO R9700 · AMD Radeon Graphics")
