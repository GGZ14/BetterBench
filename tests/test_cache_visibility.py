"""A prefix-cache hit must be visible in the result.

A lane that keeps a prefix cache warm across runs — and one that persists it to
disk, where it survives a restart — answers a repeated prompt from cache. The
result is a legitimate-looking number that measured a cache lookup. The server
already reports how much it reused (`usage.prompt_tokens_details.cached_tokens`);
this records it, so a warm run is distinguishable from a cold one after the fact
rather than only in hindsight.

Measured on a live RDNA4 lane with a persistent disk prefix tier: a replayed
48k-token prompt went 6.72 s cold -> 0.43 s warm, `cached_tokens` 47104.
"""
from __future__ import annotations

from betterbench.client import RunResult, _Timeline, _finalize
from betterbench.report import cache_hits


def _finalized(usage):
    tl = _Timeline()
    tl.times = [0.0, 0.01]
    return _finalize(RunResult(ok=True), tl, 0.0, 0.02, usage)


def test_cached_tokens_is_recorded_from_usage_details():
    r = _finalized({"prompt_tokens": 48063, "completion_tokens": 2,
                    "prompt_tokens_details": {"cached_tokens": 47104}})
    assert r.cached_tokens == 47104


def test_a_server_that_reports_nothing_leaves_it_none():
    """None is "not reported", never 0 — a 0 would claim a verified cold cache."""
    assert _finalized({"prompt_tokens": 10, "completion_tokens": 2}).cached_tokens is None


def test_report_counts_hits_across_phases():
    results = {"single_stream": {"code": [{"cached_tokens": 5}, {"cached_tokens": 0}]},
               "prefill": [{"cached_tokens": [0, 47104]}],
               "concurrency": [{"cached_tokens": []}]}
    assert cache_hits(results) == 2
    assert cache_hits({}) == 0


def test_html_header_carries_the_warning_too():
    """The HTML report is the artifact people screenshot; the markdown warning
    alone would miss it."""
    from betterbench.html_report import _header
    html = _header({"corpus_version": "1",
                    "single_stream": {"code": [{"cached_tokens": 9}]}},
                   {"unique_nonce": True}, {})
    assert "prefix cache" in html and "not cold" in html
    assert "not cold" not in _header({"single_stream": {}}, {"unique_nonce": True}, {})


def test_markdown_header_warns_only_on_a_hit():
    from betterbench.report import render_markdown
    base = {"corpus_version": "1", "config": {"unique_nonce": True, "temperature": 0.7}}
    warm = render_markdown({**base, "single_stream": {"code": [{"cached_tokens": 9}]}})
    assert "not cold" in warm
    assert "not cold" not in render_markdown({**base, "single_stream": {"code": [{"cached_tokens": 0}]}})


def test_prefill_shows_cached_share_and_warns_on_a_warm_sweep():
    """A prefill row served mostly from the prefix cache times lookups, not
    prompt processing: report the share per depth and call it out."""
    from betterbench.report import render_markdown
    base = {"corpus_version": "1", "config": {"unique_nonce": False, "temperature": 0.7}}
    warm = {**base, "prefill": [{"target_depth": 8000, "prompt_tokens": [8000, 8000],
                                 "ttft_ms": [40, 42], "pp_tps": [200, 190],
                                 "cached_tokens": [7900, 7900],
                                 "cached_share": [0.9875, 0.9875], "cacheable": False}]}
    md = render_markdown(warm)
    assert "prefix-cache hit (med)" in md and "99%" in md
    assert "measure cache reuse" in md
    cold = {**base, "prefill": [{"target_depth": 8000, "prompt_tokens": [8000, 8000],
                                 "ttft_ms": [400, 420], "pp_tps": [20, 19],
                                 "cached_tokens": [0, 0], "cached_share": [0.0, 0.0],
                                 "cacheable": False}]}
    assert "measure cache reuse" not in render_markdown(cold)


def test_prefill_share_does_not_mispair_missing_cached_values():
    """cached_tokens can be absent on some runs; never zip it positionally with
    a different-length prompt_tokens list."""
    from betterbench.report import prefill_rows
    rows = prefill_rows({"prefill": [{
        "target_depth": 8000, "prompt_tokens": [8000, 8000, 8000],
        "cached_tokens": [7900], "ttft_ms": [40, 41, 42], "pp_tps": [200] * 3,
    }]})
    assert rows[0]["cached_share_med"] is None
    # The runner's aligned per-run share is preferred when present.
    rows2 = prefill_rows({"prefill": [{
        "target_depth": 8000, "prompt_tokens": [8000, 8000, 8000],
        "cached_tokens": [7900], "cached_share": [0.9875],
        "ttft_ms": [40, 41, 42], "pp_tps": [200] * 3,
    }]})
    assert rows2[0]["cached_share_med"] == 0.9875


def test_legacy_no_nonce_config_is_not_labelled_cold_per_pass():
    """Legacy results with unique_nonce=False and no prefill_cacheable field used
    identical prefill prompts; the new renderer must say so."""
    from betterbench.report import render_markdown
    legacy = render_markdown({"corpus_version": "1",
                              "config": {"unique_nonce": False},
                              "prefill": [{"target_depth": 8000,
                                           "prompt_tokens": [8000, 8000],
                                           "cached_tokens": [7900, 7900],
                                           "cached_share": [0.9875, 0.9875],
                                           "ttft_ms": [40, 42], "pp_tps": [200, 190]}]})
    assert "legacy run" in legacy
    assert "intended cold (fresh nonce per pass" not in legacy
    assert "measure cache reuse" in legacy
    explicit = render_markdown({"corpus_version": "1",
                                "config": {"unique_nonce": False,
                                           "prefill_cacheable": False},
                                "prefill": [{"target_depth": 8000,
                                             "prompt_tokens": [8000, 8000],
                                             "cached_tokens": [0, 0],
                                             "cached_share": [0.0, 0.0],
                                             "ttft_ms": [400, 420],
                                             "pp_tps": [20, 19]}]})
    assert "intended cold (fresh nonce per pass" in explicit
    assert "legacy run" not in explicit


def test_warm_prefill_is_never_labelled_cold():
    """prefill_cacheable=true is a deliberate warm measurement; markdown must
    say warm even though the decode corpus still uses a nonce."""
    from betterbench.report import render_markdown
    warm = render_markdown({"corpus_version": "1",
                            "config": {"unique_nonce": True,
                                       "prefill_cacheable": True},
                            "prefill": [{"target_depth": 8000,
                                         "prompt_tokens": [8000],
                                         "cached_tokens": [7900],
                                         "ttft_ms": [40], "pp_tps": [200]}]})
    assert "warm (deliberately cacheable" in warm
    assert "intended cold (fresh nonce per pass" not in warm
    assert "corpus prefix-cache: cold (nonce)" in warm


def test_legacy_without_unique_nonce_field_is_not_labelled_cold():
    """A legacy envelope with an empty config cannot prove cold prefill."""
    from betterbench.report import render_markdown
    legacy = render_markdown({"corpus_version": "1", "config": {}, "prefill": []})
    assert "unproven (legacy envelope, no field)" in legacy
    assert "intended cold (fresh nonce per pass" not in legacy


def test_legacy_unique_nonce_run_was_cold_not_legacy():
    """In legacy envelopes, unique_nonce=True already sent a fresh nonce per prefill
    pass; those runs are cold, not legacy."""
    from betterbench.report import render_markdown
    md = render_markdown({"corpus_version": "1",
                          "config": {"unique_nonce": True},
                          "prefill": [{"target_depth": 8000,
                                       "prompt_tokens": [8000],
                                       "cached_tokens": [0],
                                       "cached_share": [0.0],
                                       "ttft_ms": [400], "pp_tps": [20]}]})
    assert "intended cold (fresh nonce per pass" in md
    assert "legacy run" not in md


def test_html_prefill_caption_and_chip_follow_cacheable_state():
    from betterbench.html_report import _tables, _header
    pre = [{"target_depth": 8000, "skipped": False, "prompt_tokens_med": 8000,
            "ttft_p50": 40, "pp_low1": 190, "pp_med": 200, "pp_p99": 210,
            "pp_n": 1, "cached_share_med": 0.98, "cacheable": True,
            "pp_tail_ok": False}]
    warm = "".join(_tables([], [], pre, {}, cfg={"prefill_cacheable": True,
                                                 "unique_nonce": True}))
    assert "warm (deliberately cacheable)" in warm
    assert "cold prefix cache" not in warm
    legacy = "".join(_tables([], [], pre, {}, cfg={}))
    assert "legacy" in legacy
    cold = "".join(_tables([], [], pre, {}, cfg={"prefill_cacheable": False,
                                                 "unique_nonce": True}))
    assert "intended cold" in cold
    header = _header({"prefill": [{}]},
                     {"prefill_cacheable": True, "unique_nonce": True}, {})
    assert "prefill: warm (deliberately cacheable)" in header
    assert "corpus prefix cache: cold (nonce)" in header


def test_legacy_equal_length_lists_do_not_prove_alignment():
    """Equal length of independently filtered lists is not per-run alignment;
    legacy rows without cached_share leave the share unknown."""
    from betterbench.report import prefill_rows
    rows = prefill_rows({"prefill": [{"target_depth": 8000,
                                      "prompt_tokens": [8000, 8000],
                                      "cached_tokens": [7900],
                                      "ttft_ms": [40, 41], "pp_tps": [200, 200]}]})
    assert rows[0]["cached_share_med"] is None


def test_legacy_cache_warning_does_not_claim_fresh_nonce():
    from betterbench.report import render_markdown
    legacy = render_markdown({"corpus_version": "1",
                              "config": {"unique_nonce": False},
                              "prefill": [{"target_depth": 8000,
                                           "prompt_tokens": [8000],
                                           "cached_tokens": [7900],
                                           "cached_share": [0.9875],
                                           "ttft_ms": [40], "pp_tps": [200]}]})
    assert "may have sent byte-identical prompts" in legacy
    assert "Each pass should already carry a fresh nonce" not in legacy


def test_sampling_header_exposes_per_prompt_temperature_overrides():
    from betterbench.report import render_markdown
    md = render_markdown({"corpus_version": "1",
                          "config": {"unique_nonce": True, "temperature": 0.6},
                          "single_stream": {"conv": [{"ok": True, "temperature": 0.6}],
                                            "struct": [{"ok": True, "temperature": 0.0}]}})
    assert "per-prompt temperature overrides" in md
    assert "0.0" in md


def test_single_delivery_burst_has_no_decode_rate():
    """One delivery flush has no inter-token gap: decode_tps/decode_wall must
    stay unset instead of fabricating a huge rate from a tiny wall."""
    tl = _Timeline()
    tl.times = [0.0]
    r = _finalize(RunResult(ok=True), tl, 0.0, 0.02,
                  {"prompt_tokens": 100, "completion_tokens": 685})
    assert r.decode_tps is None
    assert r.decode_wall_ms is None
