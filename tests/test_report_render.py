"""Both table shapes render, and the batched one never shows a per-token number."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from betterbench.html_report import render_html
from betterbench.report import render_markdown

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "data" / "report_golden.html"


def _results(tok_per_update, n=200):
    """A synthetic single-stream result with a known tokens-per-update."""
    chunks = n
    comp = int(n * tok_per_update)
    rec = {"ok": True, "category": "prose", "ttft_ms": 50.0, "decode_tps": 100.0,
           "update_gaps_ms": [20.0] * (chunks - 1), "completion_tokens": comp,
           "n_chunks": chunks, "tokens_per_update": comp / chunks,
           "chunking": "batched" if tok_per_update > 1.1 else "per_token",
           "pp_tps": 1500.0, "finish_reason": "length"}
    return {"schema": 2, "corpus_version": "1.0", "env": {}, "config": {},
            "single_stream": {"prose": [rec]}}


def test_batched_markdown_has_no_itl_columns():
    md = render_markdown(_results(4.0))
    assert "update p50 (ms)" in md and "tok/update" in md
    assert "ITL 1% low" not in md
    assert "1 of 1 runs delivered several tokens per update" in md


def test_per_token_markdown_keeps_the_itl_columns():
    md = render_markdown(_results(1.0))
    assert "ITL 1% low" in md
    assert "update p50 (ms)" not in md


def test_batched_html_switches_table_tile_and_chart():
    html = render_html(_results(4.0))
    assert "update p50 (ms)" in html
    assert "ITL 1% low" not in html
    assert "Combined update p99" in html
    assert '"batched": true' in html or '"batched":true' in html
    assert "Stream-update gap by category" in html


def test_per_token_html_is_unchanged_in_shape():
    html = render_html(_results(1.0))
    assert "ITL 1% low" in html
    assert "Combined ITL 1% low" in html
    assert "Inter-token latency range by category" in html


def _thinking_results(known, unknown, share=0.6):
    recs = []
    for _ in range(known):
        recs.append({"ok": True, "category": "prose", "ttft_ms": 20.0,
                     "ttfa_ms": 800.0, "decode_tps": 100.0,
                     "update_gaps_ms": [10.0] * 99, "completion_tokens": 100,
                     "n_chunks": 100, "reasoning_source": "channel",
                     "reasoning_tokens_est": int(100 * share),
                     "answer_tokens_est": 100 - int(100 * share),
                     "finish_reason": "length"})
    for _ in range(unknown):
        recs.append({"ok": True, "category": "prose", "ttft_ms": 20.0,
                     "decode_tps": 100.0, "update_gaps_ms": [10.0] * 99,
                     "completion_tokens": 100, "n_chunks": 100,
                     "reasoning_source": "unknown", "finish_reason": "length"})
    return {"schema": 2, "env": {}, "config": {}, "single_stream": {"prose": recs}}


def test_split_table_appears_with_the_denominator():
    md = render_markdown(_thinking_results(known=8, unknown=2))
    assert "Reasoning / answer split" in md
    assert "8/10" in md and "60%" in md
    assert "2/10" in md                       # never reached answer


def test_mostly_unknown_category_shows_a_dash_not_a_guess():
    """84% of real runs are truncated, so this is the normal case."""
    md = render_markdown(_thinking_results(known=2, unknown=18))
    assert "Reasoning / answer split" in md   # there *is* evidence, so show it
    assert "2/20" in md
    assert "| — |" in md                      # share and TTFA withheld


def test_no_reasoning_evidence_means_no_extra_noise():
    md = render_markdown(_thinking_results(known=0, unknown=6))
    assert "Reasoning / answer split" not in md
    assert "Stopped at `max_tokens`: **6/6**" in md


def _wide_results():
    """Single-stream + concurrency + prefill in one fixture; drives every
    section builder, both table shapes' inputs, and every chart."""
    a = _results(4.0)   # batched
    b = _results(1.0)   # per-token
    return {
        "schema": 2,
        "corpus_version": "1.0",
        "env": {
            "model": "fixture-model", "endpoint": "http://127.0.0.1:0/v1",
            "host": "fixture-host", "timestamp": "2025-01-01T00:00:00",
            "max_model_len": 8192,
            "corpus_hash": "abcdef0123",
            "notes": {"kernel": "fixture"},
        },
        "config": {"greedy": True, "runs_per_category": 3, "unique_nonce": True,
                   "weights": {"prose": 0.5, "code": 0.5}},
        "single_stream": {
            "prose": a["single_stream"]["prose"],
            "code": b["single_stream"]["prose"],
        },
        "concurrency": [
            {"level": 1, "ok": 5, "requests": 5, "aggregate_tps": 120.5,
             "ttft_ms": [40.0, 41.0, 39.0], "decode_tps": [120.5, 119.8, 121.2]},
            {"level": 4, "ok": 4, "requests": 4, "aggregate_tps": 410.25,
             "ttft_ms": [120.0, 118.0, 122.0], "decode_tps": [102.5, 101.9, 103.1]},
            {"level": 8, "ok": 7, "requests": 8, "aggregate_tps": 733.9,
             "ttft_ms": [310.0, 297.0, 324.0], "decode_tps": [91.7, 90.2, 93.5]},
        ],
        "prefill": [
            {"target_depth": 1024, "prompt_tokens": [1023.0, 1021.0],
             "ttft_ms": [9.0, 9.4], "pp_tps": [113.6, 108.7]},
            {"target_depth": 4096, "prompt_tokens": [4091.0, 4087.0],
             "ttft_ms": [38.0, 37.2], "pp_tps": [107.7, 109.9]},
            {"target_depth": 16384, "prompt_tokens": [16379.0, 16371.0],
             "ttft_ms": [151.0, 150.2], "pp_tps": [108.5, 109.0]},
            {"target_depth": 32768, "skipped": True},
        ],
    }


def test_render_html_is_byte_identical_to_golden():
    assert render_html(_wide_results()) == GOLDEN.read_text()


def test_render_sections_and_render_document_compose_to_the_document():
    from betterbench.html_report import (render_document, render_sections)
    fixture = _wide_results()
    sections = render_sections(fixture)
    assert set(sections) == {"title", "header", "tiles", "figures",
                           "tables", "footer", "data"}
    document = render_document(sections)
    assert document == render_html(fixture)
    assert document == GOLDEN.read_text()
    assert isinstance(sections["data"], dict)
    golden = GOLDEN.read_text()
    start = golden.index('"use strict";\nconst D = ')
    end = golden.index(";\nconst NS", start)
    snippet = golden[start + len('"use strict";\nconst D = '):end]
    assert json.dumps(sections["data"]) == snippet


def test_spread_strips_render_server_side_for_every_table():
    """The per-pass range strips are inline SVG in the tables, so they read
    with JS off, and each one names its observation count for screen readers."""
    html = render_html(_wide_results())
    tables = html[html.index("<details open>"):]
    assert tables.count('<svg class="spark"') == 2 + 3 + 3   # single, conc, live prefill
    assert 'aria-label="3 requests: min 119.8, median 120.5, max 121.2 t/s"' in tables
    assert 'aria-label="1 pass: min 100.0, median 100.0, max 100.0 t/s"' in tables


def test_chart_data_carries_the_raw_passes_behind_each_row():
    from betterbench.html_report import render_sections
    d = render_sections(_wide_results())["data"]
    assert d["decodePasses"] == [[100.0], [100.0]]
    assert d["conc"]["perPasses"][0] == [119.8, 120.5, 121.2]
    assert d["pre"]["passes"] == [[108.7, 113.6], [107.7, 109.9], [108.5, 109.0]]


def test_cards_always_emit_four_rows_for_the_subgrid():
    from betterbench.html_report import _figure
    bare = _figure("x", "t", "d")
    assert '<div class="legend"></div>' in bare and '<p class="note"></p>' in bare
    assert '<figure class="wide">' in _figure("x", "t", "d", wide=True)


def test_fingerprint_records_no_local_hardware():
    """The client usually isn't the server, so local hardware is never captured."""
    from betterbench import env
    fp = env.fingerprint("remote", "model")
    assert not {"cpu", "gpu", "memory_bytes"} & set(fp)


def test_report_ignores_hardware_in_old_results():
    run = _results(1)
    run["env"] = {"cpu": {"model": "Old CPU", "logical_cpus": 16},
                  "memory_bytes": 24 * 2**30,
                  "gpu": {"nvidia_smi": ["Old GPU, 555, 900 MHz, 40, 50 W"]}}
    html, md = render_html(run), render_markdown(run)
    for text in ("Old CPU", "Old GPU", "24 GiB", "Not recorded"):
        assert text not in html and text not in md


def test_report_summary_uses_peak_load_and_escapes_category_names():
    from betterbench.html_report import render_sections
    run = _wide_results()
    run["concurrency"][1]["aggregate_tps"] = 900
    run["single_stream"]["<fast>"] = run["single_stream"].pop("code")
    run["single_stream"]["<fast>"][0]["decode_tps"] = 250
    sections = render_sections(run)
    assert "&lt;fast&gt;" in sections["header"]
    assert "900.0 tok/s</strong> with <strong>4</strong>" in sections["header"]
    assert "Total at 8 concurrent" in sections["tiles"]
    assert "Concurrency 4: 900.0 tok/s" in sections["tiles"]


def test_report_summary_skips_ties_and_incomplete_series():
    from betterbench.html_report import render_sections
    run = _wide_results()
    del run["concurrency"], run["prefill"]
    sections = render_sections(run)
    assert 'class="finding"' not in sections["header"]
    assert "Total at" not in sections["tiles"]
    assert 'class="profile"' not in render_sections(_results(1))["tiles"]


def _bursty_results():
    """A 26.12.1.1-era run from a server that sends single-token SSE messages
    three at a time: stored as per_token, gaps of ~9 µs, ~9 µs, then a pause."""
    gaps = []
    for i in range(247):
        gaps.append(0.009 if i % 3 < 2 else 9.0 + (i % 11))
    rec = {"ok": True, "category": "chat", "ttft_ms": 50.0, "decode_tps": 255.0,
           "update_gaps_ms": gaps, "completion_tokens": 248, "n_chunks": 248,
           "tokens_per_update": 1.0, "chunking": "per_token", "finish_reason": "stop"}
    return {"schema": 2, "corpus_version": "1.0", "env": {},
            "config": {"weights": {"chat": 1.0}}, "single_stream": {"chat": [rec] * 10}}


def test_bursty_single_token_stream_renders_the_gap_view():
    from betterbench.html_report import render_sections
    from betterbench.report import report_is_batched, single_rows
    run = _bursty_results()
    rows = single_rows(run)
    assert report_is_batched(rows)
    r = rows[0]
    assert r["tok_per_update"] == pytest.approx(3.0, rel=0.02)
    assert r["update_p50"] > 9.0                  # a delivery gap, not parse time
    assert 18.0 < r["update_p99"] < 20.0
    assert r["itl_med"] is None                   # no 111k tok/s "ITL"
    sections = render_sections(run)
    assert "Combined update p99" in sections["tiles"]
    assert "ITL" not in sections["tiles"]
    md = render_markdown(run)
    assert "update p99 (ms)" in md and "ITL 1% low" not in md


def test_footer_keeps_combined_weights_when_provenance_warns():
    """A provenance warning must not overwrite the combined-score weights."""
    from betterbench.html_report import _footer
    html = _footer({"corpus_version": "1"},
                   {"corpus_hash": "a" * 64, "revision": ""},
                   {"weights": {"code": 0.7, "prose": 0.3}})
    assert "Combined-score weights" in html and "code 0.7" in html
    assert "Provenance warning" in html


def test_concurrency_table_shows_end_to_end_and_weighted_decode():
    from betterbench.html_report import _tables
    conc = [{"level": 1, "ok": 12, "requests": 12, "multiturn": False,
             "end_to_end_tps": 50.7, "aggregate_decode_tps": 120.4,
             "ttft_p50": 100.0, "ttft_p99": 150.0, "ttft_p99_ok": False,
             "decode_med": 95.0}]
    html = "".join(_tables([], conc, [], {}, cfg={"unique_nonce": True}))
    assert "end-to-end t/s" in html and "decode t/s (weighted)" in html
    assert "120.4" in html and "50.7" in html


def test_html_parity_weighted_decode_and_prefill_cache_columns():
    from betterbench.html_report import _tables
    rows = [{"category": "chat", "runs": 3, "ttft_p50": 100.0, "ttft_p99": 150.0,
             "ttft_p99_ok": False, "itl_low1": 5.0, "itl_med": 6.0,
             "itl_high99": 9.0, "tail_ok": False, "decode_med": 90.0,
             "decode_weighted": 111.8, "decode_iqr": 4.0, "decode_cv": 0.04}]
    pre = [{"target_depth": 8000, "skipped": False, "prompt_tokens_med": 8000,
            "ttft_p50": 40.0, "pp_low1": 190.0, "pp_med": 200.0, "pp_p99": 210.0,
            "pp_n": 1, "cached_share_med": 0.9875, "cacheable": False,
            "pp_tail_ok": False}]
    html = "".join(_tables(rows, [], pre, {}, cfg={"unique_nonce": False,
                                                   "prefill_cacheable": False}))
    assert "decode weighted" in html and "111.8" in html
    assert "prefix-cache hit (med)" in html and "99%" in html
    assert "⚠️ At ~8,000 tokens" in html
    assert "measure cache reuse" in html


def test_ab_markdown_flattens_mapping_token_sources():
    from betterbench.report import render_ab_markdown
    ab = {"endpoint_a": "http://a/v1", "endpoint_b": "http://b/v1", "model": "m",
          "pairs": 1, "paired_cv": 0.0, "pairs_needed_for_mde": 1,
          "target_mde_pct": 1.0, "decode_tps": {}, "gap_median": {},
          "token_sources": {"a": ["server_usage"], "b": ["local_fallback"]},
          "measurement": {"timing": "client_http_stream",
                          "tokenization": "mixed"}}
    md = render_ab_markdown(ab)
    assert "server_usage=1" in md and "local_fallback=1" in md
    assert "tokenization mixed" in md


def test_footer_preserves_dirty_revision_suffix():
    from betterbench.html_report import _footer
    html = _footer({"corpus_version": "1"},
                   {"corpus_hash": "a" * 64, "revision": "b" * 40 + "-dirty"}, {})
    assert "bbbbbbbbbbbb-dirty" in html
