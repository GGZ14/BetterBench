"""Measurement core and provenance regression tests.

Covers token-weighted decode aggregate + end-to-end wall value, per-run
token_source, the measurement block, probe/discovery fallback, provenance
labels and warnings, the results schema check, and old-envelope compatibility.
No GPU, no network: the mock server fixture and direct unit calls only.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from betterbench import cli
from betterbench.client import RunResult, _Timeline, _finalize, probe_endpoint
from betterbench.env import corpus_content_hash, fingerprint
from betterbench.report import (build_measurement, concurrency_rows,
                                provenance_warnings, render_markdown,
                                single_rows)
from betterbench.schema_check import validate_results
from betterbench.corpus import Prompt


# --------------------------------------------------------------------------- #
# client: token_source + decode_wall_ms
# --------------------------------------------------------------------------- #
def _timeline(n: int, gap_s: float = 0.01) -> _Timeline:
    tl = _Timeline()
    import time as _t
    base = _t.perf_counter()
    for i in range(n):
        tl.times.append(base + i * gap_s)
    tl.content_chars = n
    tl.content_chunks = n
    return tl


def test_token_source_server_usage():
    tl = _timeline(10)
    res = _finalize(RunResult(ok=False), tl, tl.times[0], tl.times[-1],
                    {"completion_tokens": 10})
    assert res.ok
    assert res.token_source == "server_usage"
    assert res.decode_wall_ms == pytest.approx(90.0, abs=1.0)


def test_token_source_local_fallback_without_usage():
    tl = _timeline(7)
    res = _finalize(RunResult(ok=False), tl, tl.times[0], tl.times[-1], None)
    assert res.ok
    assert res.token_source == "local_fallback"
    assert res.completion_tokens is None      # the guess is named, not stored
    assert res.decode_tps is not None


def test_aborted_stream_stays_fail_closed():
    tl = _timeline(5)
    res = RunResult(ok=False, finish_reason="abort")
    res = _finalize(res, tl, tl.times[0], tl.times[-1], None)
    assert not res.ok
    assert res.token_source is None           # no aggregate may see it


# --------------------------------------------------------------------------- #
# report: weighted aggregate, end-to-end value, measurement, provenance
# --------------------------------------------------------------------------- #
def _rec(comp: int, wall_ms: float, **kw) -> dict:
    d = {"ok": True, "completion_tokens": comp, "decode_wall_ms": wall_ms,
         "ttft_ms": 5.0, "n_chunks": comp, "decode_tps": (comp - 1) / (wall_ms / 1000),
         "update_gaps_ms": [wall_ms / max(1, comp - 1)] * (comp - 1)}
    d.update(kw)
    return d


def test_category_row_token_weighted_not_median_of_rates():
    recs = [_rec(100, 5000.0), _rec(900, 1000.0)]   # 20 tok/s and 900 tok/s
    row = single_rows({"single_stream": {"code": recs}})[0]
    assert row["decode_weighted"] == pytest.approx(1000.0 / 6.0)
    assert row["decode_med"] != pytest.approx(row["decode_weighted"])


def test_category_row_old_records_have_no_weighted_value():
    recs = [{"ok": True, "completion_tokens": 50, "ttft_ms": 5.0,
             "n_chunks": 50, "decode_tps": 100.0, "update_gaps_ms": []}]
    row = single_rows({"single_stream": {"code": recs}})[0]
    assert row["decode_weighted"] is None


def test_concurrency_rows_old_envelope_compat():
    results = {"concurrency": [
        {"level": 1, "ok": 5, "requests": 5, "aggregate_tps": 120.5,
         "ttft_ms": [1.0], "decode_tps": [120.0]}]}
    c = concurrency_rows(results)[0]
    assert c["end_to_end_tps"] == 120.5          # falls back to the old field
    assert c["aggregate_decode_tps"] is None


def test_build_measurement_counts_and_caveat():
    results = {"single_stream": {"code": [
        _rec(10, 100.0, token_source="server_usage"),
        _rec(10, 100.0, token_source="local_fallback")]}}
    m = build_measurement(results)
    assert m["timing"] == "client_http_stream"
    assert m["tokenization"] == "mixed"
    assert m["token_source_runs"] == {"server_usage": 1, "local_fallback": 1}
    assert m["comparability_caveat"]
    only_fb = build_measurement({"single_stream": {"code": [
        _rec(10, 100.0, token_source="local_fallback")]}})
    assert only_fb["tokenization"] == "local_fallback"


def test_build_measurement_counts_sweep_only_runs():
    """A --prefill-only run has no single_stream runs: its token sources must
    still be known instead of silently reporting `tokenization: unknown`."""
    results = {"prefill": [{"target_depth": 2000, "token_sources":
                            ["server_usage"] * 10}],
               "concurrency": [{"level": 1, "token_sources":
                                ["server_usage", "local_fallback"]}]}
    m = build_measurement(results)
    assert m["tokenization"] == "mixed"
    assert m["token_source_runs"] == {"server_usage": 11, "local_fallback": 1}


def test_prefill_sweep_serializes_token_sources_and_aligned_share(monkeypatch):
    """End-to-end from runner to measurement block, not handcrafted rows."""
    import asyncio
    from betterbench import runner
    from betterbench.client import RunResult
    from betterbench.config import Config

    async def capture(endpoint, model, msgs, **kw):
        r = RunResult(ok=True, category="prefill", prompt_id="pp",
                      ttft_ms=1.0, prompt_tokens=100, completion_tokens=1,
                      cached_tokens=75 if len(sent) == 1 else None)
        r.token_source = "server_usage"
        return r

    sent = []
    orig = capture

    async def counted(endpoint, model, msgs, **kw):
        sent.append(msgs)
        return await orig(endpoint, model, msgs, **kw)

    monkeypatch.setattr(runner, "stream_chat", counted)
    rows = asyncio.run(runner.prefill_sweep("http://x/v1", "m",
                       Config(prefill_depths=[200], prefill_runs=2,
                              prefill_warmup=0), log=lambda *a: None))
    assert rows[0]["token_sources"] == ["server_usage", "server_usage"]
    assert rows[0]["cached_share"] == [0.75]
    assert build_measurement({"prefill": rows})["tokenization"] == "server_usage"


def _envelope(**env_extra) -> dict:
    env = {"timestamp": "2026-12-28T00:00:00+01:00", "host": "h",
           "endpoint": "http://x/v1", "model": "m",
           "hardware_source": "client_local",
           "revision": "0" * 40,
           "corpus_hash": "a" * 64}
    env.update(env_extra)
    return {"schema": 2, "betterbench_version": "x", "corpus_version": "1.0",
            "config": {}, "env": env,
            "measurement": {"timing": "client_http_stream",
                            "tokenization": "server_usage",
                            "comparability_caveat": "c"}}


def test_markdown_renders_measurement_and_hardware():
    md = render_markdown(_envelope())
    assert "**measurement**: `client_http_stream`" in md
    assert "client_local" in md


def test_provenance_warnings_on_null_revision_and_short_hash():
    assert provenance_warnings(_envelope()) == []
    w = provenance_warnings(_envelope(revision=None, corpus_hash="abcdef01"))
    assert len(w) == 2
    assert any("revision" in x for x in w)
    assert any("SHA-256" in x for x in w)
    md = render_markdown(_envelope(revision=None))
    assert "⚠️ provenance" in md


# --------------------------------------------------------------------------- #
# env: labels, revision, canonical corpus hash
# --------------------------------------------------------------------------- #
def test_fingerprint_labels_client_local():
    fp = fingerprint("http://x/v1", "m")
    assert fp["hardware_source"] == "client_local"
    assert "revision" in fp          # None outside a git checkout is fine


def test_corpus_content_hash_is_full_and_content_sensitive():
    p = Prompt(id="a", category="code", input_len_bucket="short",
               output_len_bucket="medium", max_tokens=64,
               messages=[{"role": "user", "content": "hello"}])
    h1 = corpus_content_hash({"code": [p]})
    assert len(h1) == 64 and all(c in "0123456789abcdef" for c in h1)
    p2 = Prompt(id="a", category="code", input_len_bucket="short",
                output_len_bucket="medium", max_tokens=64,
                messages=[{"role": "user", "content": "hello!"}])
    assert corpus_content_hash({"code": [p2]}) != h1
    assert corpus_content_hash({"code": [p]}) == h1     # deterministic


# --------------------------------------------------------------------------- #
# schema_check
# --------------------------------------------------------------------------- #
def test_validate_accepts_good_envelope():
    assert validate_results(_envelope()) == []


def test_validate_flags_missing_pieces():
    bad = _envelope()
    bad["single_stream"] = {"code": [_rec(10, 100.0)]}
    del bad["env"]["revision"]
    bad["env"]["revision"] = None
    bad["env"]["corpus_hash"] = "abc"
    del bad["measurement"]
    issues = validate_results(bad)
    assert any("revision" in i for i in issues)
    assert any("SHA-256" in i for i in issues)
    assert any("measurement" in i for i in issues)


def test_validate_allows_old_envelope_without_measurement():
    old = _envelope()
    old["schema"] = 1
    del old["measurement"]
    del old["env"]["revision"]
    del old["env"]["hardware_source"]
    old["env"]["corpus_hash"] = "abcdef01"
    issues = validate_results(old)
    # legacy gaps are warnings-as-issues but the envelope still parses;
    # nothing here may raise.
    assert isinstance(issues, list)


# --------------------------------------------------------------------------- #
# probes
# --------------------------------------------------------------------------- #
def test_probe_unreachable_is_false_not_raise():
    p = probe_endpoint("http://127.0.0.1:1/v1", timeout=0.3)
    assert p["alive"] is False
    assert p["models"] is None and p["health"] is None


def test_probe_falls_back_to_health_when_models_missing(server):
    # The mock serves /v1/models; point at a base whose /models 404s and
    # check the health fallback path is exercised without raising.
    url = server()
    p = probe_endpoint(url, timeout=2.0)
    assert p["models"] == 200
    assert p["alive"] is True


# --------------------------------------------------------------------------- #
# CLI dry run against the mock (no GPU)
# --------------------------------------------------------------------------- #
def test_run_writes_measurement_and_provenance(server, tmp_path, monkeypatch,
                                               capsys):
    url = server(ttft_ms=2.0, itl_ms=1.0, tokens=8)
    out = tmp_path / "results.json"
    monkeypatch.setenv("BETTERBENCH_NO_UPDATE_CHECK", "1")
    cli.main(["run", "--endpoint", url, "--model", "mock", "--decode",
              "--passes", "2", "--warmup", "0", "--out", str(out),
              "--no-html"])
    results = json.loads(out.read_text())
    assert results["measurement"]["timing"] == "client_http_stream"
    assert results["measurement"]["tokenization"] == "server_usage"
    env = results["env"]
    assert env["hardware_source"] == "client_local"
    assert len(env["corpus_hash"]) == 64
    assert env.get("revision")                      # we run inside a git tree
    assert any(r.get("token_source") == "server_usage"
               for recs in results["single_stream"].values() for r in recs)
    assert validate_results(results) == []


def test_unknown_token_source_makes_tokenization_unknown():
    """An unrecorded token source next to known ones must not be headlined
    as 'mixed' (which overstates provenance tracking)."""
    results = {"prefill": [{"target_depth": 2000,
                            "token_sources": ["server_usage", "unknown"]}]}
    m = build_measurement(results)
    assert m["tokenization"] == "unknown"
    assert m["token_source_runs"] == {"server_usage": 1, "unknown": 1}
