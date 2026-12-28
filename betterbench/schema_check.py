"""Dependency-free structural validation of results.json / ab.json.

The contract lives in config/results.schema.json; this module enforces the
subset that decides archivable-vs-not without a jsonschema dependency (the
project has numpy as its only runtime dep). Returns a list of human-readable
issue strings; empty list = valid. Callers warn, they never abort a finished
measurement over a schema nit — a completed run's numbers are worth more than
a clean envelope, and silent dropping was the old failure mode.
"""
from __future__ import annotations

import re
from pathlib import Path

_HERE = Path(__file__).resolve().parent
SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")

_REQUIRED_TOP = ("schema", "betterbench_version", "corpus_version", "config", "env")
_REQUIRED_ENV = ("timestamp", "host", "endpoint", "model")
_REQUIRED_MEASUREMENT = ("timing", "tokenization", "comparability_caveat")


def schema_path() -> Path:
    for cand in (_HERE / "config" / "results.schema.json",
                 _HERE.parent / "config" / "results.schema.json"):
        if cand.is_file():
            return cand
    return _HERE.parent / "config" / "results.schema.json"


def validate_results(results) -> list[str]:
    """Issue list for one results/ab envelope (see module docstring)."""
    issues: list[str] = []
    if not isinstance(results, dict):
        return [f"envelope is {type(results).__name__}, expected object"]
    for key in _REQUIRED_TOP:
        if key not in results:
            issues.append(f"missing required top-level key: {key}")
    if not isinstance(results.get("schema"), int) or results.get("schema", 0) < 1:
        issues.append("schema must be an integer >= 1")
    env = results.get("env")
    if isinstance(env, dict):
        for key in _REQUIRED_ENV:
            if not env.get(key):
                issues.append(f"env.{key} missing or empty")
        if env.get("hardware_source") is None:
            issues.append("env.hardware_source missing — hardware facts "
                          "without a source label (expected 'client_local')")
        if env.get("revision") is None:
            issues.append("env.revision is null — run cannot be tied to a "
                          "code state; the report must warn about this")
        ch = env.get("corpus_hash")
        if ch is None:
            issues.append("env.corpus_hash missing")
        elif not SHA256_HEX.match(str(ch)):
            issues.append(f"env.corpus_hash is not a full 64-hex SHA-256: {ch!r}")
    elif "env" in results:
        issues.append("env must be an object")
    m = results.get("measurement")
    if m is None:
        if isinstance(results.get("schema"), int) and results["schema"] >= 2 \
                and "single_stream" in results:
            issues.append("measurement block missing on a schema>=2 run — "
                          "timing provenance not recorded")
    elif not isinstance(m, dict):
        issues.append("measurement must be an object")
    else:
        for key in _REQUIRED_MEASUREMENT:
            if not m.get(key):
                issues.append(f"measurement.{key} missing or empty")
        if m.get("timing") not in (None, "client_http_stream"):
            issues.append(f"measurement.timing must be 'client_http_stream', "
                          f"got {m['timing']!r}")
    return issues
