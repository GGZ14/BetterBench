"""Run fingerprint for reproducibility (plan §6.5).

Hardware is deliberately not detected: BetterBench usually runs on a different
machine from the inference server, so local CPU/GPU/memory would describe the
client, not the server. Record server hardware with ``--note`` instead.
Whatever the fingerprint does carry (host, os, python) is client-local and is
labelled as such with ``hardware_source: "client_local"`` so no reader can
mistake it for server-side provenance.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any


def fingerprint(endpoint: str, model: str, extra: dict | None = None) -> dict[str, Any]:
    fp = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "endpoint": endpoint,
        "model": model,
        # Everything above describes the machine BetterBench ran ON, not the
        # machine that served the tokens. Say so in the data, not only in docs.
        "hardware_source": "client_local",
        "revision": git_revision(),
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


def git_revision() -> str | None:
    """The git commit this package tree sits on, or None (reported, never
    guessed). A wheel install has no .git — None is the honest answer there,
    and the report warns about it instead of staying silent. The revision is
    reported only when this imported package file is actually tracked by
    that repository; an enclosing unrelated checkout must not claim it."""
    try:
        here = Path(__file__).resolve().parent
        top_out = subprocess.run(
            ["git", "-C", str(here), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, timeout=5)
        if top_out.returncode != 0:
            return None
        top = Path(top_out.stdout.strip()).resolve()
        rel = Path(__file__).resolve().relative_to(top)
        tracked = subprocess.run(
            ["git", "-C", str(top), "ls-files", "--error-unmatch", "--",
             str(rel)],
            capture_output=True, text=True, timeout=5)
        if tracked.returncode != 0:
            return None
        out = subprocess.run(["git", "-C", str(top), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        rev = out.stdout.strip() if out.returncode == 0 else ""
        if not rev:
            return None
        # Uncommitted changes are not the recorded commit: mark the tree dirty
        # instead of silently attributing a modified tree to the clean SHA.
        dirty = subprocess.run(
            ["git", "-C", str(top), "status", "--porcelain", "--",
             "betterbench", "config", "tests", "tools", "pyproject.toml"],
            capture_output=True, text=True, timeout=5)
        if dirty.returncode != 0:
            return None
        if dirty.stdout.strip():
            rev += "-dirty"
        return rev
    except Exception:
        return None


def corpus_content_hash(corpus: dict) -> str:
    """Full 64-hex SHA-256 over the corpus content actually sent: every prompt
    object (messages, caps, buckets) of every loaded category, canonically
    serialized. Not the 16-char id-list digest: two corpora can share every id
    and differ in text, and the timing claim covers the text, not the labels.
    Synthetic sources (prefill/multiturn bodies) are generated at run time from
    this package; they are listed by name in `corpus_sources` rather than
    hashed, since their content depends on nonces and depth parameters."""
    canon = json.dumps({c: [p.__dict__ if hasattr(p, "__dict__") else p
                            for p in ps] for c, ps in sorted(corpus.items())},
                       sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()
