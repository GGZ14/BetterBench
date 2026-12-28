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
    schema_no = results.get("schema") if isinstance(results.get("schema"), int) else 0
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
        if ch is None and schema_no >= 3:
            issues.append("env.corpus_hash missing")
        elif schema_no >= 3 and not SHA256_HEX.match(str(ch)):
            # 64-hex content hash is a schema-3 requirement; schema <=2
            # envelopes carry short legacy digests and stay valid.
            issues.append(f"env.corpus_hash is not a full 64-hex SHA-256: {ch!r}")
    elif "env" in results:
        issues.append("env must be an object")
    if isinstance(env, dict):
        cs = env.get("corpus_sources")
        if schema_no >= 3 and not cs:
            issues.append("env.corpus_sources missing on a schema>=3 run")
        elif cs is not None and not (isinstance(cs, list)
                                     and all(isinstance(x, str) for x in cs)):
            issues.append("env.corpus_sources must be a list of strings")
    m = results.get("measurement")
    if m is None:
        if schema_no >= 3:
            issues.append("measurement block missing on a schema>=3 run — "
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
        counts = m.get("token_source_runs")
        if isinstance(counts, dict):
            if any(not isinstance(v, int) or v < 0 for v in counts.values()):
                issues.append("measurement.token_source_runs counts must be "
                              "nonnegative integers")
            measured = any(results.get(k) for k in
                           ("single_stream", "prefill", "concurrency"))
            if measured and schema_no >= 3 and not counts:
                issues.append("measurement.token_source_runs empty on a "
                              "measured schema>=3 run")
    # Paired A/B provenance, when recorded, covers exactly the counted pairs.
    if "pairs" in results and results.get("token_sources") is not None:
        ts_ab = results["token_sources"]
        seq = ts_ab.values() if isinstance(ts_ab, dict) else [ts_ab]
        n_calls = sum(len(lst or []) for lst in seq)
        if n_calls != 2 * int(results.get("pairs") or 0):
            issues.append("token_sources length does not match 2*pairs")
    return issues
