"""The multi-turn prefix-cache phase, and multiturn mode for the concurrency
sweep. The mechanism under test is replay: turn k must send exactly what the
server processed on turn k-1 — the assistant messages are the server's own
streamed replies, and a fabricated history diverges the real prefix away.
"""
from __future__ import annotations

import asyncio
import json
import random

import pytest

from betterbench import multiturn
from betterbench.cli import main
from betterbench.client import RunResult
from betterbench.config import Config
from betterbench.report import cache_hits, cache_rows, render_markdown

FAST_CACHE = {"cache_sessions": 2, "cache_turns": 3, "cache_seed_tokens": 200,
              "cache_reply_max_tokens": 8}


def _run(url: str, tmp_path, *flags, cfg=None):
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({
        "warmup": 0, "runs_per_category": 1, "concurrency_levels": [2],
        "concurrency_requests": 2, "prefill_depths": [200], "prefill_runs": 1,
        "prefill_warmup": 0, **(cfg or {})}))
    out = tmp_path / "r.json"
    main(["run", "--endpoint", url, "--model", "mock",
          "--config", str(cfg_path), "--out", str(out), "--no-html", *flags])
    return json.loads(out.read_text())


def _fake_chats(monkeypatch, results):
    """Stub multiturn.stream_chat: records every message list it is sent and
    answers with `results[k]` on turn k (a RunResult, or the error string of
    one that fails)."""
    calls: list[list[dict]] = []

    async def fake(endpoint, model, messages, **kw):
        calls.append([dict(m) for m in messages])
        r = results[len(calls) - 1]
        if isinstance(r, str):
            return RunResult(ok=False, error=r)
        if kw.get("capture_text"):
            r.text = f"reply-{len(calls)}"
        return r

    monkeypatch.setattr(multiturn, "stream_chat", fake)
    return calls


def _session(monkeypatch, results, turns=3):
    cfg = Config(cache_turns=turns, cache_reply_max_tokens=8)
    asks = multiturn.make_session_turns(64, "deadbeef", turns, random.Random(1))
    calls = _fake_chats(monkeypatch, results)
    recs, stopped = asyncio.run(multiturn.run_session("http://x/v1", "m", asks, cfg))
    return calls, recs, stopped, asks


def _ok_turn(**kw):
    return RunResult(ok=True, prompt_tokens=100, completion_tokens=2,
                     ttft_ms=10.0, **kw)


def test_the_assistant_turn_is_the_servers_own_reply_verbatim(monkeypatch):
    calls, recs, stopped, asks = _session(monkeypatch, [_ok_turn()] * 3)
    assert stopped is None and len(recs) == 3
    # Turn 2 replays turn 1's user message, then the captured text, byte for
    # byte — and only then its own question.
    assert calls[1] == [asks[0], {"role": "assistant", "content": "reply-1"},
                        asks[1]]
    assert calls[2][:5] == [asks[0], {"role": "assistant", "content": "reply-1"},
                            asks[1], {"role": "assistant", "content": "reply-2"},
                            asks[2]]


def test_a_context_rejection_ends_the_session_without_an_error_row(monkeypatch):
    calls, recs, stopped, _ = _session(
        monkeypatch,
        [_ok_turn(), "HTTP 400: This model's maximum context length is 512 tokens"])
    assert len(recs) == 1 and stopped == "context limit reached"
    assert len(calls) == 2, "the sweep must stop at the rejection, not retry"


def test_any_other_failure_also_stops_the_session(monkeypatch):
    _, recs, stopped, _ = _session(monkeypatch, [_ok_turn(), "HTTP 500: boom"])
    assert len(recs) == 1 and "boom" in stopped


def test_the_transcript_stays_out_of_results_json():
    r = _ok_turn()
    r.text = "the whole streamed answer"
    assert r.as_dict()["prompt_tokens"] == 100
    assert "text" not in r.as_dict()


def test_cache_rows_pools_sessions_per_turn():
    turns = [{"turn": 0, "prompt_tokens": 100, "cached_tokens": 0,
              "hit_pct": 0.0, "ttft_ms": 100.0, "noncached_tps": 1000.0},
             {"turn": 1, "prompt_tokens": 120, "cached_tokens": 100,
              "hit_pct": 100 / 120, "ttft_ms": 20.0, "noncached_tps": 1000.0}]
    results = {"cache": {"turns": 2, "sessions": [
        {"session": 0, "turns": turns, "stopped": None},
        {"session": 1, "turns": turns, "stopped": None}]}}
    rows = cache_rows(results)
    assert [r["turn"] for r in rows] == [1, 2]
    assert rows[1]["hit_med"] == pytest.approx(100 / 120)
    assert rows[0]["n"] == 2 and rows[0]["cached_med"] == 0
    # A server that reports nothing leaves Nones, never a column of zeroes.
    blind = json.loads(json.dumps(results))
    for s in blind["cache"]["sessions"]:
        for t in s["turns"]:
            t["cached_tokens"] = t["hit_pct"] = t["noncached_tps"] = None
    blind_rows = cache_rows(blind)
    assert blind_rows[1]["cached_med"] is None
    assert not blind_rows[1]["reported"]


def test_by_design_hits_are_not_reported_as_cold_cache_contamination():
    warm = {"config": {"unique_nonce": True},
            "cache": {"sessions": [{"turns": [{"cached_tokens": 90}]}]},
            "concurrency": [{"cached_tokens": [50]}]}
    # The cache section never counts — its hits are the measurement itself —
    # but a *plain* single-shot concurrency sweep keeps its contamination
    # warning; only multiturn mode, which replays history by design, is exempt.
    assert cache_hits({**warm, "single_stream": {}}) == 1
    assert cache_hits({**warm, "config": {"unique_nonce": True,
                                          "concurrency_multiturn": True}}) == 0


def test_cache_phase_runs_only_itself_and_the_mock_cache_shows(server, tmp_path):
    """End to end against a mock that reports cached_tokens: turn 1 is cold,
    turn 2 hits on the replayed seed, and both reports render the section."""
    from betterbench.html_report import render_html
    res = _run(server(prefix_cache=True), tmp_path, "--cache", cfg=FAST_CACHE)
    assert [s for s in ("single_stream", "prefill", "concurrency", "cache")
            if s in res] == ["cache"]
    sess = res["cache"]["sessions"]
    assert len(sess) == 2 and all(len(s["turns"]) == 3 for s in sess)
    assert all(t["turns"][0]["cached_tokens"] == 0 for t in sess)  # cold seed
    assert all(t["turns"][1]["cached_tokens"] > 0 for t in sess)   # replay hit
    assert all(t["turns"][1]["hit_pct"] > 0.5 for t in sess)
    assert all(t["turns"][2]["cached_tokens"] >= t["turns"][1]["cached_tokens"]
               for t in sess)             # history only grows the prefix
    md = render_markdown(res)
    assert "Multi-turn prefix cache" in md
    page = render_html(res)
    assert "Multi-turn prefix cache" in page
    # Dual-axis chart: TTFT (turn 1 left off the line) + hit rate (right axis,
    # turn 1 kept at 0%).
    assert 'id="cb-cache"' in page
    assert "Time to first token and cache hit rate by turn" in page
    assert '"ttft50"' in page and '"turns": [1, 2, 3]' in page
    assert "offFirst" in page and "axis: 2" in page and "yTitle2" in page
    # ...and the prompt-composition stack (cached vs newly prefilled).
    assert 'id="cb-cache-stack"' in page and "Prompt composition by turn" in page
    # The two cache charts sit side by side (neither spans the full row) when
    # the server reports cached_tokens and both figures exist; the stack is
    # classed `pair` so the odd-last-child full-width rule can't strand it.
    assert 'class="wide"' not in page and 'class="pair"' in page
    # No transcript landed in the file, and no cache warning for by-design hits.
    text = json.dumps(res)
    assert '"text"' not in text
    assert "not cold" not in md


def test_sweep_skips_when_the_seed_cannot_fit(server, tmp_path):
    """Default seed 4096 tok (+ 128 reply + 256 margin = 4480) against a
    1000-tok model: skipped up front, the same way an over-deep prefill depth
    is, instead of HTTP 400s mid-sweep — and both reports explain why."""
    from betterbench.html_report import render_html
    res = _run(server(max_ctx=1000), tmp_path, "--cache",
               cfg={"cache_sessions": 1, "cache_turns": 2})
    assert "4480" in res["cache"]["skipped"]
    assert res["cache"]["sessions"] == []
    md = render_markdown(res)
    assert "*Skipped — seed context exceeds max context 1000" in md
    assert "| turn |" not in md                # no empty 0-row markdown table
    page = render_html(res)
    assert "Multi-turn prefix cache · skipped" in page
    assert "<em>skipped</em>" in page


def test_unreported_cache_chart_omits_hit_legend_and_title(server, tmp_path):
    """When cached_tokens is absent, the hit line isn't drawn, so neither the
    card title nor the legend claims a hit-rate series."""
    from betterbench.html_report import render_html
    res = _run(server(prefix_cache=False), tmp_path, "--cache", cfg=FAST_CACHE)
    page = render_html(res)
    assert "Time to first token by turn" in page
    assert "Time to first token and cache hit rate by turn" not in page
    assert "cache hit %" not in page
    assert "~97%" not in page


def test_with_cache_appends_cache_to_default_phases_and_keeps_phase_chip(
        server, tmp_path):
    from betterbench.html_report import render_html
    res = _run(server(prefix_cache=True, tokens=4), tmp_path,
               "--categories", "chat", "--with-cache", cfg=FAST_CACHE)
    assert [s for s in ("single_stream", "prefill", "concurrency", "cache")
            if s in res] == ["single_stream", "prefill", "concurrency", "cache"]
    assert "**phases**: decode, prefill, concurrency, cache" in render_markdown(res)
    # A partial 2-phase + cache run (3 sections total) still gets the phases chip.
    partial = dict(res)
    del partial["concurrency"]
    assert "**phases**: decode, prefill, cache" in render_markdown(partial)
    assert "phases: decode, prefill, cache" in render_html(partial)


def test_sweep_stops_early_once_every_seed_is_rejected(monkeypatch):
    """Every session replays the same seed size, so once one is rejected at
    turn 1 the rest would be too — they are marked, not requested."""
    attempts: list[int] = []

    async def fake_session(endpoint, model, asks, cfg, **kw):
        attempts.append(len(asks))
        return [], "context limit reached"

    monkeypatch.setattr(multiturn, "run_session", fake_session)
    cfg = Config(cache_sessions=3, cache_turns=2)
    out = asyncio.run(multiturn.cache_sweep("http://x/v1", "m", cfg,
                                            log=lambda *_: None))
    assert attempts == [2]                     # the rest were never sent
    assert [s["stopped"] for s in out["sessions"]] == ["context limit reached"] * 3
    assert all(s["turns"] == [] for s in out["sessions"])


def test_concurrency_multiturn_runs_one_session_per_slot(server, tmp_path):
    empty_corpus = tmp_path / "empty-corpus"
    empty_corpus.mkdir()
    res = _run(server(prefix_cache=True), tmp_path, "--concurrency",
               "--corpus", str(empty_corpus),
               cfg={**FAST_CACHE, "concurrency_multiturn": True})
    level = res["concurrency"][0]
    assert level["requests"] == 2 * 3      # level slots × turns, replayed
    assert level["ok"] == level["requests"]
    assert level["sessions_ok"] == 2
    assert any(c for c in level["cached_tokens"]), "replayed turns must hit"
    md = render_markdown(res)
    assert "simultaneous multi-turn" in md
    # Seed and replay turns are recorded separately: pooling them made TTFT
    # p99 a cold-seed queueing number. 2 sessions -> 2 seeds, 4 replays.
    assert level["sessions"] == 2
    assert len(level["seed_ttft_ms"]) == 2
    assert len(level["replay_ttft_ms"]) == 4
    assert level["replay_hit_pct"] and all(h > 0.5 for h in level["replay_hit_pct"])
    assert "seed TTFT p50" in md and "replay hit (med)" in md


def test_concurrency_multiturn_counts_and_logs_failed_sessions(monkeypatch):
    from betterbench import runner
    calls = 0

    async def fake_session(endpoint, model, asks, cfg, **kw):
        nonlocal calls
        calls += 1
        if calls == 1:
            return [_ok_turn()], "turn 2 failed: HTTP 503: overloaded"
        return [_ok_turn(), _ok_turn(), _ok_turn()], None

    monkeypatch.setattr(runner, "run_session", fake_session)
    cfg = Config(concurrency_levels=[2], concurrency_multiturn=True,
                 cache_turns=3, cache_seed_tokens=64)
    logs: list[str] = []
    [row] = asyncio.run(runner.concurrency_sweep("http://x/v1", "m", {}, cfg,
                                                 log=logs.append))
    assert row["requests"] == 6
    assert row["ok"] == 4                      # 1 + 3, never reported as 4/4
    assert row["sessions_ok"] == 1
    assert any("503" in line for line in logs)


def test_concurrency_multiturn_skips_when_seed_exceeds_max_ctx():
    from betterbench import runner
    cfg = Config(concurrency_levels=[2, 4], concurrency_multiturn=True,
                 cache_turns=3, cache_seed_tokens=4096)
    logs: list[str] = []
    rows = asyncio.run(runner.concurrency_sweep("http://x/v1", "m", {}, cfg,
                                                log=logs.append, max_ctx=1000))
    assert [r["ok"] for r in rows] == [0, 0]
    assert [r["requests"] for r in rows] == [6, 12]
    assert all(r.get("skipped") for r in rows)
    assert any("skip multiturn sweep" in line for line in logs)


def test_gallery_and_mismatch_chips_track_multiturn_concurrency(tmp_path):
    from betterbench.gallery import mismatch_chips, render_gallery
    for slug, mt in (("20261221-010000-single", False),
                     ("20261221-020000-multi", True)):
        d = tmp_path / slug
        d.mkdir()
        (d / "results.json").write_text(json.dumps({
            "schema": 2, "corpus_version": "1.0",
            "env": {"model": "m", "endpoint": "e", "host": "h"},
            "config": {"greedy": True, "unique_nonce": True,
                       "concurrency_multiturn": mt},
            "concurrency": [{"level": 2, "ok": 4, "requests": 4,
                             "aggregate_tps": 100.0, "ttft_ms": [20.0],
                             "decode_tps": [50.0]}],
        }))
    assert "multiturn concurrency" in render_gallery(tmp_path)
    a = json.loads((tmp_path / "20261221-010000-single/results.json").read_text())
    b = json.loads((tmp_path / "20261221-020000-multi/results.json").read_text())
    assert mismatch_chips(a, b) == ["concurrency: single-shot vs multiturn"]


def test_concurrency_rows_prefers_replay_turns_for_ttft_in_multiturn_mode():
    from betterbench.report import concurrency_rows
    row = {"level": 4, "ok": 32, "requests": 32, "aggregate_tps": 200.0,
           "ttft_ms": [50.0, 60.0, 1500.0], "decode_tps": [80.0],
           "seed_ttft_ms": [1500.0, 1400.0],
           "replay_ttft_ms": [50.0, 60.0, 70.0],
           "replay_hit_pct": [0.9, 1.0]}
    [r] = concurrency_rows({"concurrency": [row]})
    assert r["multiturn"] and r["ttft_p50"] == 60.0 and r["ttft_n"] == 3
    assert r["seed_ttft_p50"] == 1450.0
    assert r["replay_hit_med"] == pytest.approx(0.95)
    # Single-shot rows keep the pooled columns and no multiturn extras.
    plain = {k: v for k, v in row.items()
             if k not in ("seed_ttft_ms", "replay_ttft_ms", "replay_hit_pct")}
    [p] = concurrency_rows({"concurrency": [plain]})
    assert not p["multiturn"] and p["ttft_p50"] == 60.0 and p["ttft_n"] == 3
    assert p["seed_ttft_p50"] is None and p["replay_hit_med"] is None
