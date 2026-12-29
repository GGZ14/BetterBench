"""Turn a results.json into a human-readable markdown report."""
from __future__ import annotations

import numpy as np

from .client import classify_chunking, delivery_gaps
from .metrics import (Dist, enough_samples_for_percentile, itl_to_rate_samples,
                      summarize)


def run_gaps_ms(r: dict) -> list[float]:
    """Wall-clock gaps between stream updates for one run.

    Schema 2 records them directly. Schema 1 stored `itl_ms`, which was the same
    gaps multiplied by a single per-run scalar `n_chunks / completion_tokens` —
    so the measured series is exactly recoverable, and old results re-render
    under the honest columns instead of being refused.
    """
    gaps = r.get("update_gaps_ms")
    if gaps is not None:
        return gaps
    itl = r.get("itl_ms") or []
    _ct = r.get("completion_tokens")
    comp = (_ct if isinstance(_ct, int) and not isinstance(_ct, bool)
            and _ct > 0 else None)
    n = r.get("n_chunks")
    if itl and comp and isinstance(n, int) and not isinstance(n, bool) and n > 0:
        return [x * comp / n for x in itl]
    return list(itl)


def run_delivery_gaps(r: dict) -> list[float]:
    """Gaps between deliveries: SSE messages that arrived together merged.

    Derived from the stored message gaps at render time, so results recorded
    before deliveries existed re-render with the same rule as fresh ones.
    """
    return delivery_gaps(run_gaps_ms(r))


def run_deliveries(r: dict) -> int:
    """How many separate deliveries the run's stream arrived in: the message
    count less every message that joined the delivery before it."""
    gaps = run_gaps_ms(r)
    n = r.get("n_chunks")
    if not n:
        return len(delivery_gaps(gaps)) + 1 if gaps else 0
    return n - (len(gaps) - len(delivery_gaps(gaps)))


def run_chunking(r: dict) -> str:
    """"per_token" | "batched" | "unknown" for one run.

    Re-derived from the recorded counts rather than trusting the stored
    `chunk_token_mismatch`, so a schema-1 file written under the old 10%
    tolerance — or a file written before bursts of messages were merged into
    deliveries — is judged by exactly the same rule as a fresh one. The stored
    flag is only a fallback for a record that has no usage counts at all.
    """
    _ct = r.get("completion_tokens")
    comp = (_ct if isinstance(_ct, int) and not isinstance(_ct, bool)
            and _ct > 0 else None)
    n = run_deliveries(r)
    if comp and n:
        return classify_chunking(comp, n)[0]
    if r.get("chunk_token_mismatch"):
        return "batched"
    return "unknown"


def run_is_batched(r: dict) -> bool:
    """Did several tokens arrive in one stream update (one delivery)?"""
    return run_chunking(r) == "batched"


def _valid_tokens(r: dict) -> int:
    """Validated token count for aggregates: positive-int completion_tokens,
    else the chunk count. Bool/string usage values are ignored, never
    counted as one token or crashed on."""
    ct = r.get("completion_tokens")
    if isinstance(ct, int) and not isinstance(ct, bool) and ct > 0:
        return ct
    n = r.get("n_chunks")
    return n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else 0


def _collect(recs: list[dict]):
    ok = [r for r in recs if r.get("ok")]
    ttft = [r["ttft_ms"] for r in ok if r.get("ttft_ms")]
    dtps = [r["decode_tps"] for r in ok if r.get("decode_tps")]
    gaps = [x for r in ok for x in run_delivery_gaps(r)]
    comp = [_valid_tokens(r) for r in ok]
    chunks = [run_deliveries(r) for r in ok]
    batched = sum(1 for r in ok if run_is_batched(r))
    return ttft, dtps, gaps, comp, chunks, batched


def _fmt(x, unit=""):
    return f"{x:.1f}{unit}" if x is not None else "—"


def _fmt0(x, unit=""):
    return f"{x:.0f}{unit}" if x is not None else "—"


def _fmt2(x, unit=""):
    return f"{x:.2f}{unit}" if x is not None else "—"


def _category_row(cat: str, recs: list[dict]) -> dict:
    ttft, dtps, gaps, comp, chunks, batched = _collect(recs)
    ttft_d = summarize(ttft)
    dtps_d = summarize(dtps)
    gap_d = summarize(gaps)
    ok = [r for r in recs if r.get("ok")]
    n_ok = len(ok)
    tot_chunks = int(np.sum(chunks)) if chunks else 0
    # Token-weighted decode aggregate over the eligible runs, with the same
    # token definition as per-run decode_tps in client.py
    # (completion_tokens or n_chunks, minus the first token): median-of-rates
    # answers "typical run", this answers "decode tokens per decode second
    # across the category". Mirroring the client expression keeps a
    # zero-token usage record with chunks in both populations.
    def _eff_tokens(r):
        return _valid_tokens(r)
    # Same population and token definition as per-run decode_tps
    # ((tokens - 1) / decode_wall): eligible runs have a decode wall and more
    # than one token; the first token belongs to TTFT.
    _elig = [r for r in ok if r.get("decode_wall_ms") and _eff_tokens(r) > 1]
    w_tok = sum(_eff_tokens(r) - 1 for r in _elig)
    w_wall = sum(r["decode_wall_ms"] for r in _elig) / 1000.0
    row = {
        # Sample counts behind each tail, so the reader (and the gate) can see
        # what a percentile actually rests on.
        "ttft_n": ttft_d.n, "gap_n": gap_d.n,
        "ttft_p99_ok": enough_samples_for_percentile(ttft_d.n, 99),
        "tail_ok": enough_samples_for_percentile(gap_d.n, 99),
        "category": cat,
        "runs": n_ok,
        "tokens": int(np.sum(comp)) if comp else 0,
        "ttft_p50": ttft_d.median, "ttft_p99": ttft_d.p99,
        # Measured, always present: the wall-clock gap between stream updates.
        "update_p50": gap_d.median if gaps else None,
        "update_p99": gap_d.p99 if gaps else None,
        "tok_per_update": (float(np.sum(comp)) / tot_chunks) if tot_chunks else None,
        "batched_runs": batched,
        "batched": batched > 0,
        "decode_med": dtps_d.median, "decode_iqr": dtps_d.iqr, "decode_cv": dtps_d.cv,
        "decode_weighted": (w_tok / w_wall) if w_wall > 0 else None,
        "decode_weighted_n": len(_elig),
    }
    # Per-token ITL exists only when the server delivers one token per update.
    # When several tokens land in one update they arrived together, so there is
    # no "time between" them to report — and inventing one wrecks both tails.
    if batched or not gaps:
        row.update(itl_low1=None, itl_med=None, itl_high99=None)
    else:
        rate_d = summarize(itl_to_rate_samples(gaps), rate_like=True)
        row.update(itl_low1=rate_d.low_1pct, itl_med=rate_d.median,
                   itl_high99=rate_d.p99)
    return row


# A split is only reported over runs that actually produced one, and only when
# enough of them did. On a thinking model with a tight max_tokens most runs stop
# mid-thought, so "we don't know" is the common answer, not the edge case.
SPLIT_MIN_RUNS = 5
SPLIT_MIN_SHARE = 0.5


def reasoning_rows(results: dict) -> list[dict]:
    """Per-category thinking/answering split. Shared by both reports."""
    rows = []
    for cat, recs in results.get("single_stream", {}).items():
        ok = [r for r in recs if r.get("ok")]

        def _split(r):
            # Exact server split (usage reasoning_tokens) beats the
            # character-apportioned estimate; both feed the same share.
            if (isinstance(r.get("reasoning_tokens"), int)
                    and isinstance(r.get("answer_tokens"), int)
                    and r.get("reasoning_tokens_source")):
                return r["reasoning_tokens"], r["answer_tokens"]
            if (r.get("reasoning_source") in ("channel", "inline_marker")
                    and r.get("reasoning_tokens_est") is not None):
                return r["reasoning_tokens_est"], r.get("answer_tokens_est") or 0
            return None

        known = [r for r in ok if _split(r) is not None]
        exact_n = sum(1 for r in known
                      if isinstance(r.get("reasoning_tokens"), int)
                      and isinstance(r.get("answer_tokens"), int)
                      and r.get("reasoning_tokens_source"))
        # TTFA population is independent of the token split: any run that
        # produced an answer token has a TTFA, split-known or not.
        answered = [r for r in ok if r.get("ttfa_ms") is not None]
        never = sum(1 for r in ok if r.get("truncated_in_reasoning")
                    or (r.get("reasoning_source") == "unknown"
                        and r.get("ttfa_ms") is None)
                    or (_split(r) is not None and _split(r)[1] == 0))
        r_tok = sum(_split(r)[0] for r in known)
        tot_tok = r_tok + sum(_split(r)[1] for r in known)
        enough = len(known) >= SPLIT_MIN_RUNS and (
            len(known) / len(ok) >= SPLIT_MIN_SHARE if ok else False)
        rows.append({
            "category": cat,
            "runs": len(ok),
            "known": len(known),
            "exact_n": exact_n,
            "ttfa_n": len(answered),
            "answered": len(answered),
            "never_answered": never,
            "reasoning_share": (r_tok / tot_tok) if (enough and tot_tok) else None,
            "ttfa_p50": (summarize([r["ttfa_ms"] for r in answered]).median
                         if len(answered) >= SPLIT_MIN_RUNS else None),
        })
    return rows


def has_reasoning_evidence(rows: list[dict]) -> bool:
    return any(r["known"] for r in rows)


def truncation_summary(results: dict) -> tuple[int, int]:
    """(runs stopped at max_tokens, total ok runs) across the single-stream set."""
    ok = [r for recs in results.get("single_stream", {}).values() for r in recs
          if r.get("ok")]
    return sum(1 for r in ok if r.get("finish_reason") == "length"), len(ok)


def _gate(x, ok, fmt=None) -> str:
    """Render a percentile, daggered when it rests on too few samples."""
    fmt = fmt or _fmt
    txt = fmt(x)
    return txt if (ok or txt == "—") else txt + "†"


GATE_NOTE = (
    "† this percentile rests on fewer samples than `n · tail ≥ 5` requires — a "
    "p99 needs 500 observations, and 20 passes give 20. Read it as \"roughly the "
    "worst observed\", not as a percentile. The full list is under `sample_gate` "
    "in `results.json`.")


def sample_gate(results: dict) -> dict:
    """Which percentiles in this report are under-sampled, and by how much.

    `enough_samples_for_percentile` has existed since 0.1 and was imported by
    this module without ever being called, while three documents claimed
    under-sampled percentiles were flagged. This is the thing that makes the
    claim true, and it is persisted so the claim is checkable after the fact.
    """
    under = []

    def check(section, key, metric, n, pct=99):
        if not enough_samples_for_percentile(n, pct):
            tail = min(pct, 100 - pct) / 100.0
            under.append({"section": section, "key": key, "metric": metric,
                          "n": int(n), "need": int(np.ceil(5 / tail))})

    for r in single_rows(results):
        check("single_stream", r["category"], "ttft_p99", r["ttft_n"])
        check("single_stream", r["category"],
              "update_p99" if r["batched"] else "itl_high99", r["gap_n"])
    for c in concurrency_rows(results):
        check("concurrency", c["level"], "ttft_p99", c["ttft_n"])
    for d in prefill_rows(results):
        if not d["skipped"]:
            check("prefill", d["target_depth"], "pp_p99", d["pp_n"])
    return {"rule": "n * min(pct, 100-pct) / 100 >= 5", "under_sampled": under}


def report_is_batched(rows: list[dict]) -> bool:
    """Does this report need the stream-update columns instead of ITL?"""
    return any(r.get("batched") for r in rows)


def single_rows(results: dict) -> list[dict]:
    """Per-category single-stream rows. Shared by the markdown and HTML reports."""
    return [_category_row(c, r) for c, r in results.get("single_stream", {}).items()]


def concurrency_rows(results: dict) -> list[dict]:
    """Per-level concurrency rows. Shared by the markdown and HTML reports.

    In multiturn mode the TTFT columns describe the replay turns only: the
    cold seed turn of each session is a different population (full prefill,
    and queued behind the other sessions' seeds), recorded separately as
    `seed_ttft_p50`. Pooling them made p99 a seed-queueing artifact. The
    seed list is empty only when every session failed its first turn, in
    which case there are no replay turns to prefer and the pool stands."""
    rows = []
    for s in results.get("concurrency", []):
        multiturn = "replay_ttft_ms" in s
        ttfts = s.get("replay_ttft_ms") if multiturn and s.get("replay_ttft_ms") \
            else s.get("ttft_ms", [])
        td = summarize(ttfts)
        dd = summarize(s.get("decode_tps", []))
        sd = summarize(s.get("seed_ttft_ms", []))
        hd = summarize(s.get("replay_hit_pct", []))
        shd = summarize(s.get("cached_share") or [])
        rows.append({
            "level": s["level"], "ok": s["ok"], "requests": s["requests"],
            "cached_share_med": shd.median if shd.n else None,
            "aggregate_tps": s["aggregate_tps"],
            "end_to_end_tps": s.get("end_to_end_tps", s["aggregate_tps"]),
            "aggregate_decode_tps": s.get("aggregate_decode_tps"),
            "decode_wall_s": s.get("decode_wall_s"),
            "ttft_p50": td.median, "ttft_p99": td.p99, "decode_med": dd.median,
            "ttft_n": td.n,
            "ttft_p99_ok": enough_samples_for_percentile(td.n, 99),
            "multiturn": multiturn, "sessions": s.get("sessions"),
            "seed_ttft_p50": sd.median if sd.n else None,
            "replay_hit_med": hd.median if hd.n else None,
        })
    return rows


def temperature_overrides(results: dict, cfg: dict) -> list[float]:
    """Distinct per-prompt temperatures recorded on single-stream runs that
    differ from the run-level sampling label (e.g. basalt-bench fixtures)."""
    temps = sorted({float(r["temperature"])
                    for recs in results.get("single_stream", {}).values()
                    for r in recs if r.get("temperature") is not None})
    run_temp = 0.0 if cfg.get("greedy") else cfg.get("temperature")
    if run_temp is not None:
        # The inherited run temperature is not an override.
        temps = [t for t in temps if t != float(run_temp)]
    return temps


def temperature_by_category(results: dict) -> dict[str, list[float]]:
    """Recorded per-prompt temperatures grouped by category: {cat: [temps]}.
    Comparing assignments per category catches reassignment (conv 0.6/struct
    0.0 vs conv 0.0/struct 0.6) that a set of distinct values would miss."""
    out: dict[str, list[float]] = {}
    for cat, recs in (results.get("single_stream") or {}).items():
        temps = sorted({float(r["temperature"]) for r in recs
                        if r.get("temperature") is not None})
        if temps:
            out[cat] = temps
    return out


def prefill_hot_note(cfg: dict) -> str:
    """One shared explanation for a hot (>=50% cached) prefill depth, so the
    markdown and HTML warnings cannot drift apart."""
    if prefill_cache_state(cfg) == "legacy":
        return ("Those legacy passes may have sent byte-identical prompts "
                "(no per-pass nonce was recorded).")
    return ("Each pass should already carry a fresh nonce (only "
            "`--prefill-cacheable` sends a cacheable prompt); a persistent "
            "KV tier (RAM/SSD) can still serve a warm prefix across passes.")


def prefill_cache_state(cfg: dict) -> str:
    """'warm' | 'cold' | 'legacy': how a prefill sweep was sent, based only on
    what the envelope proves. Envelopes predating the `prefill_cacheable`
    field followed `unique_nonce`; nonce=True already meant a fresh nonce
    per pass, so those runs are cold, not legacy."""
    if cfg.get("prefill_cacheable"):
        return "warm"
    if "prefill_cacheable" in cfg:
        return "cold"
    if cfg.get("unique_nonce") is True:
        return "cold"
    return "legacy"


def prefill_rows(results: dict) -> list[dict]:
    """Per-depth prefill rows. Shared by the markdown and HTML reports."""
    rows = []
    for d in results.get("prefill", []):
        if d.get("skipped"):
            rows.append({"target_depth": d["target_depth"], "skipped": True})
            continue
        pt = summarize(d.get("prompt_tokens", []))
        td = summarize(d.get("ttft_ms", []))
        pp = summarize(d.get("pp_tps", []), rate_like=True)
        # Only the runner's per-run share is trustworthy. Equal length of two
        # independently filtered lists does not prove per-run alignment (a
        # single missing prompt or cached value shifts every pair), so legacy
        # files without `cached_share` leave the share unknown.
        shares = d.get("cached_share") or []
        sh = summarize(shares)
        rows.append({
            "target_depth": d["target_depth"], "skipped": False,
            "prompt_tokens_med": pt.median, "ttft_p50": td.median,
            "pp_low1": pp.low_1pct, "pp_med": pp.median, "pp_p99": pp.p99,
            "pp_n": pp.n,
            "cached_share_med": sh.median if sh.n else None,
            "cacheable": d.get("cacheable"),   # None = legacy result (field absent)
            "pp_tail_ok": enough_samples_for_percentile(pp.n, 99),
        })
    return rows


def cache_rows(results: dict) -> list[dict]:
    """Per-turn rows of the multi-turn prefix-cache sweep, pooled across
    sessions. Turn 1 is the cold seed; every later turn replays the history,
    so its `hit_med` is the server's reuse and `noncached_med` — (prompt −
    cached) ÷ TTFT — the prefill it actually did. `reported` is False when no
    turn carried `cached_tokens`: the server does not say, and the honest
    answer is None across the board, not a column of zeroes."""
    sec = results.get("cache") or {}
    by_turn: dict[int, list[dict]] = {}
    for s in sec.get("sessions", []):
        for t in s.get("turns", []):
            by_turn.setdefault(t["turn"], []).append(t)
    rows = []
    for turn in sorted(by_turn):
        ts = by_turn[turn]
        pt = summarize([t["prompt_tokens"] for t in ts if t.get("prompt_tokens")])
        ct = summarize([t["cached_tokens"] for t in ts
                        if t.get("cached_tokens") is not None])
        hit = summarize([t["hit_pct"] for t in ts if t.get("hit_pct") is not None])
        tt = summarize([t["ttft_ms"] for t in ts if t.get("ttft_ms")])
        nc = summarize([t["noncached_tps"] for t in ts
                        if t.get("noncached_tps") is not None],
                       rate_like=True)
        ttfts = [t["ttft_ms"] for t in ts if t.get("ttft_ms")]
        rows.append({
            "turn": turn + 1, "n": len(ts),
            "prompt_med": pt.median, "cached_med": ct.median if ct.n else None,
            "hit_med": hit.median if hit.n else None, "reported": ct.n > 0,
            "ttft_p50": tt.median,
            "ttft_lo": min(ttfts) if ttfts else None,
            "ttft_hi": max(ttfts) if ttfts else None,
            "noncached_med": nc.median if nc.n else None,
        })
    return rows


def combined_score(results: dict, rows: list[dict] | None = None) -> dict | None:
    """Weighted combined single-stream score, or None if there are no rows."""
    rows = single_rows(results) if rows is None else rows
    return _combined(rows, results.get("config", {}).get("weights", {}))


PHASE_SECTIONS = (("single_stream", "decode"), ("prefill", "prefill"),
                  ("concurrency", "concurrency"))
DEFAULT_PHASES = tuple(label for _, label in PHASE_SECTIONS)


def phases_present(results: dict) -> list[str]:
    """Which measured phases this result actually carries.

    Read off the sections themselves, not the config, so a file written before
    phase selection existed reports what is in it. `cache` rides along when
    present but is not in `PHASE_SECTIONS`: it is opt-in, so its absence is
    the ordinary complete run, not a partial one worth a caveat chip.
    """
    out = [label for key, label in PHASE_SECTIONS if results.get(key)]
    if results.get("cache"):
        out.append("cache")
    return out


def cache_hits(results: dict) -> int:
    """Requests the server says it served partly from its own prefix cache.

    A nonzero count on a run that claims a cold cache means the numbers are cache
    lookups, not prompt processing — the one thing that silently fakes a benchmark
    on a lane with a persistent prefix-cache tier. Zero, or the server not
    reporting it at all, is the honest result.

    Two exclusions, both by-design-warm: the multi-turn `cache` section is a
    prefix-cache probe (warning about its hits would warn about its own
    purpose), and so are the concurrency rows in multiturn mode, which replay
    conversation history on every turn."""
    n = sum(1 for recs in results.get("single_stream", {}).values()
            for r in recs if r.get("cached_tokens"))
    keys = ["prefill"] if results.get("config", {}).get("concurrency_multiturn") \
        else ["concurrency", "prefill"]
    for key in keys:
        n += sum(1 for row in results.get(key, [])
                 for c in row.get("cached_tokens", []) if c)
    return n


def cache_hits_by_phase(results: dict) -> dict[str, int]:
    """Prefix-cache hit counts split by phase, so a deliberately warm
    prefill sweep cannot mask unexpected hits in the decode corpus."""
    out: dict[str, int] = {}
    for r in (results.get("single_stream") or {}).values():
        out["single_stream"] = out.get("single_stream", 0) + sum(
            1 for x in r if x.get("cached_tokens"))
    out["prefill"] = sum(1 for d in results.get("prefill", [])
                         for c in d.get("cached_tokens", []) if c)
    # Multiturn replay hits are the designed measurement, not an unexpected
    # cold-cache violation; seed-turn hits still count as unexpected.
    conc = 0
    for row in results.get("concurrency", []):
        if "replay_ttft_ms" in row:
            conc += sum(1 for c in row.get("seed_cached_tokens", []) if c)
        else:
            conc += sum(1 for c in row.get("cached_tokens", []) if c)
    out["concurrency"] = conc
    return out


def build_measurement(results: dict) -> dict:
    """The mandatory measurement block: what was timed, where
    token counts came from, and what that makes the numbers comparable to.
    Written into results.json by the CLI; renderers read it, never recompute."""
    counts: dict[str, int] = {}
    for recs in results.get("single_stream", {}).values():
        for r in recs:
            if r.get("ok"):
                ts = r.get("token_source") or "unknown"
                counts[ts] = counts.get(ts, 0) + 1
    # Prefill-only and concurrency-only runs have no single_stream runs; their
    # per-call token sources are recorded alongside each sweep row so the
    # measurement block still says where the token counts came from.
    for key in ("prefill", "concurrency"):
        for row in results.get(key, []):
            if row.get("skipped"):
                continue
            ts_list = row.get("token_sources")
            if ts_list:
                for ts in ts_list:
                    counts[ts] = counts.get(ts, 0) + 1
            else:
                # A measured legacy row without provenance is unknown, never
                # silently absorbed into a known headline. Count runs, not
                # rows: a legacy row with 48 successful requests is 48 unknown
                # runs, and a row with zero successful runs adds nothing.
                if key == "prefill":
                    runs = len(row.get("prompt_tokens") or [])
                else:
                    runs = int(row.get("ok") or 0)
                if runs:
                    counts["unknown"] = counts.get("unknown", 0) + runs
    # Cache phase (multiturn): per-turn token sources when recorded; legacy
    # turns without the field are unknown, never silently dropped.
    cache = results.get("cache")
    if isinstance(cache, dict):
        for sess in cache.get("sessions", []) or []:
            # Every recorded turn is a measured call (cache_sweep only appends
            # successful turns); a legacy turn without token_source — even one
            # whose prompt_tokens the server never reported — is unknown.
            for turn in sess.get("turns", []) or []:
                ts = turn.get("token_source") or "unknown"
                counts[ts] = counts.get(ts, 0) + 1
    # Paired A/B envelopes: per-call sources when recorded; legacy files only
    # know the pair count (two calls per pair), counted as unknown calls.
    if "pairs" in results:
        ts_ab = results.get("token_sources")
        if ts_ab:
            seq = ts_ab.values() if isinstance(ts_ab, dict) else [ts_ab]
            for lst in seq:
                for ts in lst:
                    counts[ts] = counts.get(ts, 0) + 1
        elif int(results.get("pairs") or 0):
            counts["unknown"] = counts.get("unknown", 0) + 2 * int(results["pairs"])
    known_sources = {"server_usage", "server_tokenize", "local_fallback", "mixed"}
    if not counts:
        tokenization = "unknown"
    elif set(counts) == {"server_usage"}:
        tokenization = "server_usage"
    elif set(counts) == {"server_tokenize"}:
        tokenization = "server_tokenize"
    elif set(counts) == {"local_fallback"}:
        tokenization = "local_fallback"
    elif set(counts) <= known_sources:
        tokenization = "mixed"
    elif "unknown" in counts:
        # Any unrecorded token source makes the headline unknown; "mixed"
        # would overstate how well the rates are provenance-tracked.
        tokenization = "unknown"
    else:
        tokenization = "mixed"
    return {
        "timing": "client_http_stream",
        "tokenization": tokenization,
        "token_source_runs": counts,
        "comparability_caveat": (
            "Timings are client-side wall clock around the HTTP stream (network "
            "and client parsing included); token counts come from server usage, "
            "an optional server count_tokens or /tokenize probe, or chunk "
            "counting. Rates are "
            "not comparable across runs with different token_source mixes, "
            "chunking modes, or prefix-cache states."),
    }


def provenance_warnings(results: dict) -> list[str]:
    """Missing provenance, said out loud instead of left as silent nulls."""
    fp = results.get("env", {})
    out = []
    if not fp.get("revision"):
        out.append("run revision unknown (not a git checkout, or git "
                   "unavailable) — results cannot be tied to a code state")
    ch = fp.get("corpus_hash") or ""
    if len(ch) != 64:
        out.append(f"corpus hash is not a full SHA-256 ({ch or 'missing'}) — "
                   "corpus identity cannot be verified")
    return out


def render_markdown(results: dict) -> str:
    L = []
    fp = results.get("env", {})
    cfg = results.get("config", {})
    phases = phases_present(results)
    L.append(f"# BetterBench report\n")
    L.append(f"- **endpoint**: `{fp.get('endpoint','?')}`  ·  **model**: "
             f"`{fp.get('model','?')}`  ·  **host**: {fp.get('host','?')}")
    bits = [f"- **corpus**: v{results.get('corpus_version','?')}",
            f"**sampling**: {'greedy' if cfg.get('greedy') else 'temp '+str(cfg.get('temperature'))}"]
    overrides = temperature_overrides(results, cfg)
    if overrides:
        bits.append("**per-prompt temperature overrides**: " +
                    ", ".join(str(t) for t in overrides))
    if cfg.get("reasoning_effort") is not None:
        bits.append(f"**requested reasoning effort**: {cfg['reasoning_effort']}")
    # passes/cat describes the single-stream phase; on a prefill- or
    # concurrency-only run it would be a number nothing was measured with.
    if results.get("single_stream"):
        bits.append(f"**passes/cat**: {cfg.get('runs_per_category')}")
    if "unique_nonce" not in cfg:
        bits.append("**corpus prefix-cache**: unproven (legacy envelope, no field)")
    else:
        bits.append(f"corpus prefix-cache: {'cold (nonce)' if cfg.get('unique_nonce') else 'warm'}")
    if results.get("prefill"):
        # Only claim a prefill state when a prefill section was measured.
        state = prefill_cache_state(cfg)
        if state == "warm":
            # Deliberately warm: never call this cold. The cache-hit warning
            # below still applies, and the prefill table caption says warm too.
            bits.append("**prefill**: warm (deliberately cacheable — prefix-cache "
                        "reuse is the measurement target)")
        elif state == "legacy":
            # Warmth is not provable and "cold" would be a false claim.
            bits.append("**prefill**: legacy run (warmth not provable; with "
                        "unique_nonce=false or absent the corpus nonce also applied "
                        "to prefill — prefix-cache hits possible)")
        else:
            bits.append("**prefill**: intended cold (fresh nonce per pass, independent of the corpus nonce; hit share reported per depth)")
    hits = cache_hits_by_phase(results)
    total_hits = sum(hits.values())
    warm_expected = hits.get("prefill", 0) if (
        prefill_cache_state(cfg) == "warm" and results.get("prefill")) else 0
    unexpected = total_hits - warm_expected
    if warm_expected:
        bits.append(f"{warm_expected} prefill requests served from the prefix "
                    f"cache (expected with --prefill-cacheable)")
    if unexpected:
        bits.append(f"**⚠️ {unexpected} requests served from the server's "
                    f"prefix cache — these numbers are not cold**")
    if tuple(phases) != DEFAULT_PHASES:
        bits.append(f"**phases**: {', '.join(phases) or 'none'}")
    L.append("  ·  ".join(bits))
    notes = fp.get("notes") or {}
    if notes:
        L.append("- **notes**: " + "  ·  ".join(f"`{k}={v}`" for k, v in notes.items()))
    L.append(f"- **hardware**: {fp.get('hardware_source', 'unlabelled')} "
             "(client machine; server hardware only via --note)")
    m = results.get("measurement")
    if m:
        tsr = m.get("token_source_runs") or {}
        ts_txt = (", ".join(f"{k}={v}" for k, v in sorted(tsr.items()))
                  if tsr else "not recorded per run")
        L.append(f"- **measurement**: `{m.get('timing', '?')}` · tokenization: "
                 f"{m.get('tokenization', '?')} · token_source runs: {ts_txt}")
        if m.get("comparability_caveat"):
            L.append(f"  - caveat: {m['comparability_caveat']}")
    for w in provenance_warnings(results):
        L.append(f"- **⚠️ provenance**: {w}")
    L.append("")

    single = results.get("single_stream", {})
    if single:
        rows = single_rows(results)
        batched = report_is_batched(rows)
        L.append("## Single-stream (batch = 1)\n")
        if batched:
            L.append("This server delivers several tokens per stream update "
                     "(speculative decoding, or several messages flushed together), "
                     "so there is no per-token latency to report — the tokens in an "
                     "update arrive together. **update "
                     "p50/p99** is the measured wall-clock gap between updates "
                     "(p99 is the stutter); **tok/update** is how many tokens land "
                     "per update. TTFT in ms; decode (med) = median per-run tok/s; "
                     "**decode (wght)** = token-weighted decode, "
                     "Σ(tokens−1)/Σ(decode wall) over runs with a decode wall and "
                     ">1 token (same definition as per-run decode).\n")
            L.append("| category | passes | TTFT p50 | TTFT p99 | update p50 (ms) | update p99 (ms) | tok/update | decode t/s (med) | decode t/s (wght) | ±IQR | CV |")
            L.append("|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
            for r in rows:
                L.append(f"| {r['category']} | {r['runs']} | {_fmt(r['ttft_p50'])} | "
                         f"{_gate(r['ttft_p99'], r['ttft_p99_ok'])} | "
                         f"{_fmt(r['update_p50'])} | {_gate(r['update_p99'], r['tail_ok'])} | "
                         f"{_fmt2(r['tok_per_update'])} | {_fmt(r['decode_med'])} | "
                         f"{_fmt(r['decode_weighted'])} | "
                         f"{_fmt(r['decode_iqr'])} | {r['decode_cv']*100:.1f}% |")
        else:
            L.append("ITL columns are tokens/sec: **1% low** = slowest tokens (stutter), "
                     "**median**, **99% high** = fastest. This server delivers one token "
                     "per update, so the update gap *is* the inter-token latency. "
                     "TTFT in ms; decode (med) = median per-run tok/s; "
                     "**decode (wght)** = token-weighted decode, "
                     "Σ(tokens−1)/Σ(decode wall) over runs with a decode wall and "
                     ">1 token (same definition as per-run decode).\n")
            L.append("| category | passes | TTFT p50 | TTFT p99 | ITL 1% low | ITL median | ITL 99% high | decode t/s (med) | decode t/s (wght) | ±IQR | CV |")
            L.append("|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
            for r in rows:
                L.append(f"| {r['category']} | {r['runs']} | {_fmt(r['ttft_p50'])} | "
                         f"{_gate(r['ttft_p99'], r['ttft_p99_ok'])} | "
                         f"{_gate(r['itl_low1'], r['tail_ok'])} | {_fmt(r['itl_med'])} | "
                         f"{_gate(r['itl_high99'], r['tail_ok'])} | {_fmt(r['decode_med'])} | "
                         f"{_fmt(r['decode_weighted'])} | "
                         f"{_fmt(r['decode_iqr'])} | {r['decode_cv']*100:.1f}% |")
        # combined weighted
        weights = cfg.get("weights", {})
        comb = _combined(rows, weights)
        if comb:
            lead = (f"update p99 ≈ **{_fmt(comb['update_p99'])} ms**" if batched
                    else f"ITL 1%-low ≈ **{_fmt(comb['itl_low1'])} t/s**")
            L.append(f"\n**Combined (weighted {', '.join(f'{k}:{v}' for k,v in weights.items() if k in single)})** "
                     f"— decode t/s (weighted) ≈ **{_fmt(comb['decode'])}**, {lead}, "
                     f"TTFT p50 ≈ **{_fmt0(comb['ttft_p50'])} ms**")
        n_batched = sum(r["batched_runs"] for r in rows)
        n_runs = sum(r["runs"] for r in rows)
        if n_batched:
            L.append(f"\n*{n_batched} of {n_runs} runs delivered several tokens per "
                     f"update (`chunk_token_mismatch`). Per-token ITL is not reported "
                     f"for them — see METHODOLOGY.md §chunk-token.*")
        L.append("")

    rrows = reasoning_rows(results)
    if has_reasoning_evidence(rrows):
        L.append("## Reasoning / answer split\n")
        L.append("A per-token rate cannot see how much of a run was spent "
                 "thinking. Two configs with identical decode t/s can take very "
                 "different times to reach an answer. **TTFA** is time to the "
                 "first *answer* token — the wait a reader actually feels.\n")
        L.append("| category | runs w/ split | reasoning share (est) | TTFA p50 (ms) | never reached answer |")
        L.append("|---|--:|--:|--:|--:|")
        for r in rrows:
            share = (f"{r['reasoning_share']*100:.0f}%"
                     if r["reasoning_share"] is not None else "—")
            L.append(f"| {r['category']} | {r['known']}/{r['runs']} | {share} | "
                     f"{_fmt(r['ttfa_p50'])} | {r['never_answered']}/{r['runs']} |")
        _exact = sum(r.get("exact_n", 0) for r in rrows)
        _known = sum(r["known"] for r in rrows)
        if _exact and _exact >= _known:
            _split_src = "Split from server-reported reasoning token counts (exact)."
        elif _exact:
            _split_src = ("Split mixes exact server counts with character-apportioned "
                          "estimates on runs without them.")
        else:
            _split_src = ("Token counts are apportioned by character count, so the "
                          "share is an estimate — punctuation-dense answers (json, "
                          "code) are under-counted.")
        L.append(f"\n*A `—` means too few runs reached an answer to say "
                 f"(fewer than {SPLIT_MIN_RUNS}, or under half the passes). Runs "
                 f"cut off before any answer began are counted, not folded in: "
                 f"crediting their output as an answer would flatter the result. "
                 f"{_split_src}*")
        L.append("")

    trunc, tot = truncation_summary(results)
    if tot and trunc:
        L.append(f"*Stopped at `max_tokens`: **{trunc}/{tot}** runs "
                 f"({trunc/tot*100:.0f}%). On a thinking model a truncated run "
                 f"measures the thinking phase, not a complete answer.*\n")

    sweep = results.get("concurrency", [])
    if sweep:
        crows = concurrency_rows(results)
        mt_mode = any(c["multiturn"] for c in crows)
        L.append("## Concurrency sweep\n")
        if mt_mode:
            L.append("*Multiturn mode: `req` counts the turns of `level` "
                     "simultaneous multi-turn conversations (one session per "
                     "level slot), replaying history every turn. TTFT columns "
                     "are the replay turns only; each session's cold seed "
                     "turn is reported separately — pooling them made p99 a "
                     "seed-queueing number.*\n")
            L.append("| level | ok/req | end-to-end t/s | decode t/s (wght) | cache hit (med) | replay TTFT p50 | replay TTFT p99 | seed TTFT p50 | replay hit (med) | per-req decode t/s (med) |")
            L.append("|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
            for c in crows:
                hit = f"{c['replay_hit_med'] * 100:.0f}%" \
                    if c["replay_hit_med"] is not None else "—"
                share = (f"{c['cached_share_med']*100:.0f}%"
                         if c.get("cached_share_med") is not None else "—")
                L.append(f"| {c['level']} | {c['ok']}/{c['requests']} | "
                         f"{c['end_to_end_tps']:.1f} | {_fmt(c['aggregate_decode_tps'])} | "
                         f"{share} | "
                         f"{_fmt(c['ttft_p50'])} | "
                         f"{_gate(c['ttft_p99'], c['ttft_p99_ok'])} | "
                         f"{_fmt(c['seed_ttft_p50'])} | {hit} | {_fmt(c['decode_med'])} |")
        else:
            L.append("| level | ok/req | end-to-end t/s | decode t/s (wght) | cache hit (med) | TTFT p50 | TTFT p99 | per-req decode t/s (med) |")
            L.append("|--:|--:|--:|--:|--:|--:|--:|")
            for c in crows:
                share = (f"{c['cached_share_med']*100:.0f}%"
                         if c.get("cached_share_med") is not None else "—")
                L.append(f"| {c['level']} | {c['ok']}/{c['requests']} | "
                         f"{c['end_to_end_tps']:.1f} | {_fmt(c['aggregate_decode_tps'])} | "
                         f"{share} | "
                         f"{_fmt(c['ttft_p50'])} | "
                         f"{_gate(c['ttft_p99'], c['ttft_p99_ok'])} | {_fmt(c['decode_med'])} |")
        L.append("*decode t/s (wght)* = token-weighted decode, "
                 "Σ(tokens−1)/Σ(decode wall) over eligible runs (same definition "
                 "as single-stream decode (wght)); *end-to-end t/s* divides all "
                 "completed tokens by the level's wall time.\n")

    prefill = results.get("prefill", [])
    if prefill:
        L.append("## Prompt processing (prefill) sweep\n")
        L.append("Prefill throughput = prompt tokens ÷ TTFT, at increasing input depth "
                 "(tiny decode). PP t/s columns: 1% low / median / 99% high. "
                 "`prefix-cache hit` is the share of prompt tokens the server served "
                 "from its prefix cache — a high share means the row times cache "
                 "lookups, not prompt processing.\n")
        L.append("| target depth | prompt tokens (med) | TTFT p50 (ms) | PP t/s 1% low | PP t/s median | PP t/s 99% high | prefix-cache hit (med) |")
        L.append("|--:|--:|--:|--:|--:|--:|--:|")
        hot: list[tuple[int, float]] = []
        for d in prefill_rows(results):
            if d["skipped"]:
                L.append(f"| {d['target_depth']} | — | — | — | _skipped_ | — | — |")
                continue
            pt_med = f"{d['prompt_tokens_med']:.0f}" if d["prompt_tokens_med"] is not None else "—"
            share = d["cached_share_med"]
            share_txt = "—" if share is None else f"{share * 100:.0f}%"
            if share is not None and share >= 0.5 and d["cacheable"] is not True:
                hot.append((d["target_depth"], share))
            L.append(f"| {d['target_depth']} | {pt_med} | {_fmt(d['ttft_p50'])} | "
                     f"{_gate(d['pp_low1'], d['pp_tail_ok'])} | {_fmt(d['pp_med'])} | "
                     f"{_gate(d['pp_p99'], d['pp_tail_ok'])} | {share_txt} |")
        if hot:
            depths = ", ".join(f"~{d}" for d, _ in hot)
            nonce_txt = prefill_hot_note(cfg)
            L.append(f"\n*⚠️ At {depths} tokens the server reported ≥50% of prompt "
                     f"tokens as prefix-cache hits: those rows measure cache reuse, "
                     f"not prompt processing. {nonce_txt}*")
        skipped = [str(d["target_depth"]) for d in prefill if d.get("skipped")]
        if skipped:
            ctx = results.get("env", {}).get("max_model_len")
            ctx_txt = f" (model context {ctx} tokens)" if ctx else ""
            L.append(f"\n*Skipped {', '.join(skipped)} — input depth exceeds the model's "
                     f"context window{ctx_txt}; raise it or pass `--max-model-len` to bench "
                     f"deeper.*")
        L.append("")

    cache = results.get("cache") or {}
    if cache:
        mt = cache_rows(results)
        L.append("## Multi-turn prefix cache\n")
        if cache.get("skipped") and not mt:
            L.append(f"*Skipped — {cache['skipped']}.*\n")
        else:
            n_sess = len(cache.get("sessions") or [])
            L.append(f"{n_sess} conversations of up to {cache.get('turns')} turns, each "
                     f"on ~{cache.get('seed_tokens')} tokens of fresh context. Every "
                     "turn replays the full history — including the server's own "
                     "replies — so from turn 2 on the request is a prefix-cache "
                     "probe. **hit** is the share of prompt tokens the server "
                     "reused; **noncached PP t/s** is (prompt − cached) ÷ TTFT "
                     "(on warm turns with small uncached deltas, fixed per-turn "
                     "overhead dominates TTFT).\n")
            reported = any(r["reported"] for r in mt)
            if mt:
                L.append("| turn | sessions | prompt tok (med) | cached tok (med) | hit | TTFT p50 (ms) | noncached PP t/s |")
                L.append("|--:|--:|--:|--:|--:|--:|--:|")
                for r in mt:
                    cached = _fmt0(r["cached_med"]) if reported else "—"
                    hit = f"{r['hit_med'] * 100:.0f}%" if reported and r["hit_med"] is not None else "—"
                    L.append(f"| {r['turn']} | {r['n']} | {_fmt0(r['prompt_med'])} | {cached} | "
                             f"{hit} | {_fmt(r['ttft_p50'])} | {_fmt(r['noncached_med'])} |")
            if cache.get("skipped"):
                L.append(f"\n*Skipped — {cache['skipped']}.*")
            if not reported and mt:
                L.append("\n*This server does not report `cached_tokens`, so reuse "
                         "cannot be attributed per turn — read the TTFT column instead: "
                         "turns that keep replaying a cached prefix stop growing much "
                         "slower than the cold turn-1 rate predicts.*")
            stopped = [s for s in cache.get("sessions", []) if s.get("stopped")]
            if stopped:
                L.append(f"\n*{len(stopped)} of {len(cache.get('sessions', []))} "
                         f"conversations ended early — first stop: "
                         f"{stopped[0]['stopped']}.*")
            L.append("")

    L.append("---")
    if sample_gate(results)["under_sampled"]:
        L.append(f"*{GATE_NOTE}*\n")
    L.append("*Generated by BetterBench. See METHODOLOGY.md §sample-size.*")
    return "\n".join(L)


def _combined(rows, weights):
    if not rows:
        return None
    tot = sum(weights.get(r["category"], 0) for r in rows)
    if tot <= 0:
        tot = len(rows)
        w = {r["category"]: 1 for r in rows}
    else:
        w = weights
    def wavg(key):
        vals = [(w.get(r["category"], 0), r[key]) for r in rows if r[key] is not None]
        s = sum(wt for wt, _ in vals)
        return sum(wt * v for wt, v in vals) / s if s else None
    def wavg_decode():
        vals = []
        for r in rows:
            v = r.get("decode_weighted")
            if v is None:
                v = r.get("decode_med")
            if v is not None:
                vals.append((w.get(r["category"], 0), v))
        sw = sum(wt for wt, _ in vals)
        return sum(wt * v for wt, v in vals) / sw if sw else None

    return {"decode": wavg_decode(), "itl_low1": wavg("itl_low1"),
            "update_p50": wavg("update_p50"), "update_p99": wavg("update_p99"),
            "ttft_p50": wavg("ttft_p50")}


def render_ab_markdown(ab: dict) -> str:
    L = ["# BetterBench — paired A/B\n"]
    L.append(f"- **A**: `{ab['endpoint_a']}`  vs  **B**: `{ab['endpoint_b']}`  ·  "
             f"model `{ab['model']}`  ·  **{ab['pairs']}** interleaved pairs")
    effort = (ab.get("config") or {}).get("reasoning_effort")
    if effort is not None:
        L.append(f"- **requested reasoning effort**: {effort}")
    temps = sorted({float(x) for x in (ab.get("temperatures") or []) if x is not None})
    by_cat = ab.get("temperatures_by_category") or {}
    if by_cat:
        L.append("- **per-prompt temperatures**: " + ", ".join(
            f"{c}={','.join(str(float(x)) for x in by_cat[c])}"
            for c in sorted(by_cat)))
    elif temps:
        L.append("- **per-prompt temperatures**: " + ", ".join(str(x) for x in temps))
    meas = ab.get("measurement") or {}
    if meas.get("tokenization"):
        L.append(f"- **measurement**: {meas.get('timing', '?')} · "
                 f"tokenization {meas['tokenization']}")
    srcs = ab.get("token_sources") or []
    if isinstance(srcs, dict):
        srcs = [x for lst in srcs.values() for x in (lst or [])]
    if srcs:
        from collections import Counter
        counts = Counter(srcs)
        L.append("- **token sources**: " + ", ".join(
            f"{k}={v}" for k, v in sorted(counts.items())))
    mde = ab.get("target_mde_pct", 1.0)
    _pn = ab.get("pairs_needed_for_mde")
    L.append(f"- paired CV of decode diff: {ab['paired_cv']*100:.2f}%  ·  "
             f"pairs needed for {mde}% MDE: "
             f"{('~' + str(_pn)) if _pn else 'insufficient data'}\n")
    _w = ab.get("weighted") or {}
    if _w.get("pct_diff") is not None:
        L.append(f"- token-weighted decode: A {_fmt(_w['a_tps'])} t/s vs "
                 f"B {_fmt(_w['b_tps'])} t/s (Δ {_w['pct_diff']:+.2f}%)")
    _sides = ab.get("sources_by_side") or {}
    _sa = sorted(set(_sides.get("a") or []))
    _sb = sorted(set(_sides.get("b") or []))
    _mismatch = bool(ab.get("pair_source_mismatch")) or bool(_sa and _sb and _sa != _sb)
    if _mismatch:
        L.append(f"- **token sources differ per side (A: {', '.join(_sa)}; "
                 f"B: {', '.join(_sb)}) — decode verdict withheld, the two "
                 f"sides were not counted the same way**")
    gap = ab.get("gap_median") or ab.get("itl_median") or {}
    gap_label = ("Stream-update gap, median (B vs A)" if gap.get("batched")
                 else "ITL median smoothness (B vs A)")
    for key, label, d in (("decode_tps", "Decode throughput (B vs A)", ab["decode_tps"]),
                          ("gap_median", gap_label, gap)):
        if not d:
            continue
        conf = int(round(d.get("conf", 0.95) * 100))
        L.append(f"### {label}")
        direction = "" if d.get("higher_is_better", True) else "  ·  lower is better"
        L.append(f"- Δ = **{d['pct_diff']:+.2f}%**  ({conf}% CI [{d['ci_low_pct']:+.2f}%, "
                 f"{d['ci_high_pct']:+.2f}%]){direction}")
        if _mismatch and key == "decode_tps":
            L.append("- **inconclusive — token sources differ per side**\n")
        else:
            L.append(f"- **{d['verdict']}**\n")
    return "\n".join(L)
