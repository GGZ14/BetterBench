"""Additive, basalt-bench-shaped views of BetterBench measurements.

The compatibility block is a derived view, not a claim that the OpenAI client
observed basalt's engine-internal decode clock.  It deliberately leaves the
results schema and all existing result fields untouched.
"""
from __future__ import annotations


def _tokens(record: dict) -> int | None:
    """Return the same positive token evidence used by BetterBench aggregates."""
    completion = record.get("completion_tokens")
    if (isinstance(completion, int) and not isinstance(completion, bool)
            and completion > 0):
        return completion
    chunks = record.get("n_chunks")
    if isinstance(chunks, int) and not isinstance(chunks, bool) and chunks > 0:
        return chunks
    return None


def _decode_ms(record: dict) -> float | None:
    value = record.get("decode_wall_ms")
    if (isinstance(value, (int, float)) and not isinstance(value, bool)
            and value > 0):
        return float(value)
    return None


def _rate(tokens: int, decode_ms: float) -> float | None:
    return tokens / (decode_ms / 1000.0) if decode_ms > 0 else None


def build_compat(results: dict) -> dict:
    """Build optional basalt-like decode rows from ``single_stream`` records.

    Only successful runs with both token evidence and a positive client decode
    wall are summed.  Thus ``tokens``, ``decode_ms`` and ``tok_s`` always describe
    the same population; runs without that evidence are not silently invented.
    """
    rows = []
    for category, records in (results.get("single_stream") or {}).items():
        eligible = []
        for record in records:
            if not record.get("ok"):
                continue
            tokens = _tokens(record)
            decode_ms = _decode_ms(record)
            if tokens is not None and decode_ms is not None:
                eligible.append((tokens, decode_ms))
        tokens = sum(item[0] for item in eligible)
        decode_ms = sum(item[1] for item in eligible)
        rows.append({
            "test": category,
            "tok_s": _rate(tokens, decode_ms),
            "tokens": tokens,
            "decode_ms": decode_ms,
            "runs": len(eligible),
        })

    total_tokens = sum(row["tokens"] for row in rows)
    total_decode_ms = sum(row["decode_ms"] for row in rows)
    env = results.get("env") or {}
    return {
        "engine": "betterbench",
        "engine_version": results.get("betterbench_version"),
        "commit": env.get("revision"),
        "timing": "client_http_stream",
        "decode_ms_basis": "client_first_to_last_delivery",
        "results": rows,
        "weighted": {
            "tok_s": _rate(total_tokens, total_decode_ms),
            "tokens": total_tokens,
            "decode_ms": total_decode_ms,
        },
    }
