"""Orchestration: single-stream, concurrency sweep, and interleaved paired A/B.

Uses the stdlib streaming client wrapped in threads (asyncio.to_thread) for
real parallelism under the concurrency sweep.
"""
from __future__ import annotations

import asyncio
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .client import RunResult, delivery_gaps, is_context_length_error, stream_chat
from .config import Config
from .corpus import Prompt, nonce, with_nonce
from .metrics import (paired_ci_halfwidth_pct, paired_compare,
                      required_pairs_for_mde)
from .multiturn import make_session_turns, run_session
from .prefill import make_prefill_messages


def _reasoning_body(cfg: Config) -> dict | None:
    if cfg.reasoning_effort is None:
        return None
    return {"reasoning_effort": cfg.reasoning_effort}


def _extra_body(cfg: Config) -> dict | None:
    """One request-body overlay for every call site: reasoning effort plus any
    explicit chat_template_kwargs. Both are top-level OpenAI body fields, so a
    plain merge is correct; None keeps the server default body unchanged."""
    body: dict = {}
    body.update(cfg.extra_body() or {})
    body.update(_reasoning_body(cfg) or {})
    return body or None


def _prompt_temp(cfg: Config, p: Prompt) -> float:
    """Effective sampling temperature for one prompt: an explicit --greedy
    run wins over per-prompt temperatures; otherwise the corpus override
    wins over the run-level temperature."""
    if cfg.greedy:
        return 0.0
    return p.temperature if p.temperature is not None else cfg.effective_temp()


def _effective_tokens(r) -> int:
    """Validated token count: a positive int completion_tokens, else the
    chunk count. Bool/string usage values never reach the aggregates."""
    ct = getattr(r, "completion_tokens", None)
    if isinstance(ct, int) and not isinstance(ct, bool) and ct > 0:
        return ct
    n = getattr(r, "n_chunks", None)
    return n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else 0


async def _one(endpoint: str, model: str, p: Prompt, cfg: Config,
               rng: random.Random, api_key: str | None = None) -> RunResult:
    msgs = with_nonce(p.messages, nonce(rng)) if cfg.unique_nonce else p.messages
    temp = _prompt_temp(cfg, p)
    res = await stream_chat(
        endpoint, model, msgs,
        max_tokens=p.max_tokens,
        temperature=temp,
        top_p=cfg.top_p, top_k=cfg.top_k,
        seed=p.seed if p.seed is not None else cfg.seed,
        category=p.category, prompt_id=p.id, timeout=cfg.timeout_s,
        api_key=api_key, extra_body=_extra_body(cfg))
    res.temperature = temp
    return res


# --------------------------------------------------------------------------- #
# Single stream (batch = 1)
# --------------------------------------------------------------------------- #
async def single_stream(endpoint: str, model: str,
                        corpus: dict[str, list[Prompt]], cfg: Config,
                        log=print, api_key: str | None = None) -> dict[str, list[dict]]:
    results: dict[str, list[dict]] = {}
    rng = random.Random()
    for cat, prompts in corpus.items():
        log(f"[single] {cat}: warmup {cfg.warmup} + {cfg.runs_per_category} runs")
        for i in range(cfg.warmup):
            await _one(endpoint, model, prompts[i % len(prompts)], cfg, rng,
                       api_key)
        recs = []
        for i in range(cfg.runs_per_category):
            p = prompts[i % len(prompts)]
            r = await _one(endpoint, model, p, cfg, rng, api_key)
            if not r.ok:
                log(f"  ! {cat}/{p.id}: {r.error}")
            recs.append(r.as_dict())
        results[cat] = recs
    return results


# --------------------------------------------------------------------------- #
# Concurrency sweep
# --------------------------------------------------------------------------- #
async def concurrency_sweep(endpoint: str, model: str,
                            corpus: dict[str, list[Prompt]], cfg: Config,
                            log=print, max_ctx: int | None = None,
                            api_key: str | None = None) -> list[dict]:
    # Blocking HTTP streams run one thread each (client.stream_chat ->
    # asyncio.to_thread), so the loop-owned executor must hold the whole
    # requested concurrency, not the CPU-sized default. asyncio.run() shuts
    # this loop's executor down after the sweep.
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=max(cfg.concurrency_levels, default=1)))
    flat = [p for ps in corpus.values() for p in ps]
    rng = random.Random()
    out = []
    multiturn = cfg.concurrency_multiturn
    need = (cfg.cache_seed_tokens + cfg.cache_reply_max_tokens
            + cfg.prefill_ctx_margin)
    ctx_skip = (f"seed context exceeds max context {max_ctx} (needs ~{need} tok)"
                if multiturn and max_ctx is not None and need > max_ctx else None)
    if ctx_skip:
        log(f"[concurrency] skip multiturn sweep: {ctx_skip}")
    for level in cfg.concurrency_levels:
        # Multiturn mode counts conversations, not requests: `level` sessions
        # converse at once, each advancing its own history sequentially. That
        # is what an agent fleet does to a prefix cache, and the pressure the
        # sessions put on each other's cache is part of what gets measured.
        n_tasks = level if multiturn else cfg.concurrency_requests
        planned = level * cfg.cache_turns if multiturn else n_tasks
        if ctx_skip:
            out.append({
                "level": level, "requests": planned, "ok": 0, "wall_s": 0.0,
                "aggregate_tps": 0.0, "end_to_end_tps": 0.0,
                "aggregate_decode_tps": None, "decode_wall_s": 0.0,
                "ttft_ms": [], "decode_tps": [],
                "tokens_per_update": [], "cached_tokens": [], "batched_runs": 0,
                "sessions": level, "sessions_ok": 0, "skipped": ctx_skip,
                "seed_ttft_ms": [], "replay_ttft_ms": [], "replay_hit_pct": [],
            })
            continue
        log(f"[concurrency] level {level}: {n_tasks} "
            f"{'sessions' if multiturn else 'requests'}")
        sem = asyncio.Semaphore(level)
        recs: list[RunResult] = []
        # Multiturn splits by turn role within the session: the cold seed
        # (turn 1 of every session) and the replay turns are different
        # populations — pooling them makes TTFT p99 a seed-queueing number
        # wearing a warm-latency label.
        seeds: list[RunResult] = []
        replays: list[RunResult] = []
        sessions_ok = 0
        t0 = time.perf_counter()

        async def worker(idx: int):
            nonlocal sessions_ok
            async with sem:
                if multiturn:
                    rs, stopped = await run_session(
                        endpoint, model,
                        make_session_turns(cfg.cache_seed_tokens, nonce(rng),
                                           cfg.cache_turns, rng),
                        cfg, api_key=api_key, prompt_id_prefix=f"c{idx}")
                    if stopped:
                        log(f"  ! concurrency level {level} session {idx + 1}: "
                            f"{stopped}")
                    else:
                        sessions_ok += 1
                    recs.extend(rs)
                    if rs:
                        seeds.append(rs[0])
                        replays.extend(rs[1:])
                else:
                    recs.append(await _one(endpoint, model, flat[idx % len(flat)],
                                          cfg, rng, api_key))

        await asyncio.gather(*(worker(i) for i in range(n_tasks)))
        wall = time.perf_counter() - t0
        ok = [r for r in recs if r.ok]
        comp = sum(_effective_tokens(r) for r in ok)
        # Numerator and denominator of the weighted decode rate must cover the
        # same runs and the same token definition as per-run decode_tps
        # ((tokens - 1) / decode_wall; the first token belongs to TTFT): a run
        # without decode_wall_ms, or with <=1 token, contributes neither.
        _elig = [r for r in ok if (getattr(r, "decode_wall_ms", None) or 0.0) > 0
                 and _effective_tokens(r) > 1]
        comp_decode = sum(_effective_tokens(r) - 1 for r in _elig)
        # Two aggregates, deliberately separate: the token-weighted
        # decode rate sum((tokens-1))/sum(decode_wall) over eligible runs —
        # queueing and inter-request pauses excluded, comparable across levels —
        # and the end-to-end wall value comp/wall, which includes them. aggregate_tps
        # keeps its historical name/value for old readers; end_to_end_tps is
        # the explicit label.
        decode_wall_s = sum((getattr(r, "decode_wall_ms", None) or 0.0)
                            for r in _elig) / 1000.0
        row = {
            "level": level,
            "requests": planned if multiturn else len(recs),
            "ok": len(ok), "wall_s": wall,
            "aggregate_tps": (comp / wall) if wall else 0.0,
            "end_to_end_tps": (comp / wall) if wall else 0.0,
            "aggregate_decode_tps": (comp_decode / decode_wall_s) if decode_wall_s > 0
                                    else None,
            "decode_tokens": comp_decode,
            "decode_wall_s": decode_wall_s,
            "cached_share": [r.cached_tokens / r.prompt_tokens for r in ok
                             if getattr(r, "prompt_tokens", None)
                             and getattr(r, "cached_tokens", None) is not None],
            "ttft_ms": [r.ttft_ms for r in ok if r.ttft_ms],
            "decode_tps": [r.decode_tps for r in ok if r.decode_tps],
            # Per-request gap series would dwarf the rest of the file at this
            # request count; the ratio is what the report needs to know whether
            # the level was streaming one token per update.
            "tokens_per_update": [r.tokens_per_update for r in ok
                                  if r.tokens_per_update],
            "cached_tokens": [r.cached_tokens for r in ok
                              if r.cached_tokens is not None],
            "batched_runs": sum(1 for r in ok if r.chunk_token_mismatch),
            "token_sources": [getattr(r, "token_source", None) or "unknown" for r in ok],
        }
        if multiturn:
            # Hit needs the prompt denominator the pooled row never stored;
            # precompute it per replay turn (None when unreported, dropped).
            row.update({
                "sessions": level,
                "sessions_ok": sessions_ok,
                "seed_cached_tokens": [r.cached_tokens for r in seeds
                                       if r.ok and r.cached_tokens is not None],
                "seed_ttft_ms": [r.ttft_ms for r in seeds
                                 if r.ok and r.ttft_ms],
                "replay_ttft_ms": [r.ttft_ms for r in replays
                                   if r.ok and r.ttft_ms],
                "replay_hit_pct": [r.cached_tokens / r.prompt_tokens
                                   for r in replays
                                   if r.ok and r.cached_tokens is not None
                                   and r.prompt_tokens],
            })
        out.append(row)
    return out


# --------------------------------------------------------------------------- #
# Prompt-processing (prefill) sweep — throughput vs input depth
# --------------------------------------------------------------------------- #
async def prefill_sweep(endpoint: str, model: str, cfg: Config, log=print,
                        max_ctx: int | None = None,
                        api_key: str | None = None) -> list[dict]:
    """Sweep prefill throughput vs input depth.

    Depths that can't fit the model's context window are skipped rather than
    run, so a limited-context server doesn't return HTTP 400s mid-sweep:
      * if `max_ctx` is known, a depth needing more than it (plus the tiny
        decode and a small margin) is skipped up front;
      * regardless, if the server rejects a depth at runtime with a
        context-length error, that depth is marked skipped and abandoned.

    The nonce RNG is seeded from OS entropy, so no two invocations send the
    same prompt: a lane that keeps its cache warm between runs (a RAM/SSD KV
    tier) has nothing from a previous run to serve back. This is independent of
    `unique_nonce`, which decorates only the decode corpus: the prefill sweep
    stays honest even with `--no-unique-nonce`. `prefill_cacheable` is the one
    deliberate exception and sends the identical prompt every pass.
    """
    # Entropy-seeded on purpose: a fixed seed replays the same nonces, hence the
    # same prompts, on every run, and a persistent KV tier (RAM/SSD) would serve
    # them back from the previous run.
    rng = random.Random()
    out = []

    def skip_row(depth: int, reason: str) -> dict:
        return {"target_depth": depth, "skipped": True, "reason": reason,
                "prompt_tokens": [], "ttft_ms": [], "pp_tps": [],
                "tokens_per_update": [], "batched_runs": 0}

    for depth in cfg.prefill_depths:
        need = depth + cfg.prefill_max_tokens + cfg.prefill_ctx_margin
        if max_ctx is not None and need > max_ctx:
            log(f"[prefill] skip depth ~{depth}: needs ~{need} tok > model context {max_ctx}")
            out.append(skip_row(depth, f"exceeds max context {max_ctx} (needs ~{need} tok)"))
            continue

        log(f"[prefill] depth ~{depth} tok: warmup {cfg.prefill_warmup} + {cfg.prefill_runs}")

        async def one():
            # A fresh nonce per pass reseeds the body as well as tagging the
            # front, so no block of this prompt has been seen before. Only
            # `prefill_cacheable` asks for the identical, cacheable prompt.
            msgs = make_prefill_messages(
                depth, None if cfg.prefill_cacheable else nonce(rng))
            return await stream_chat(endpoint, model, msgs,
                                     max_tokens=cfg.prefill_max_tokens, temperature=0.0,
                                     top_p=cfg.top_p, top_k=cfg.top_k, seed=cfg.seed,
                                     category="prefill", prompt_id=f"pp{depth}",
                                     extra_body=_extra_body(cfg),
                                     timeout=cfg.timeout_s, api_key=api_key)

        rejected = False
        recs = []
        for _ in range(cfg.prefill_warmup + cfg.prefill_runs):
            r = await one()
            if is_context_length_error(r.error):
                rejected = True
                break
            recs.append(r)
        if rejected:
            log(f"[prefill] skip depth ~{depth}: server rejected (context length "
                f"exceeded){'' if max_ctx else '; consider --max-model-len'}")
            out.append(skip_row(depth, "server rejected: exceeds context length"))
            continue

        measured = recs[cfg.prefill_warmup:]          # drop warmup
        for r in measured:
            if not r.ok:
                log(f"  ! prefill depth {depth}: {r.error}")
        ok = [r for r in measured if r.ok]
        out.append({
            "target_depth": depth,
            "prompt_tokens": [r.prompt_tokens for r in ok if r.prompt_tokens],
            "ttft_ms": [r.ttft_ms for r in ok if r.ttft_ms],
            "pp_tps": [r.pp_tps for r in ok if r.pp_tps],
            "tokens_per_update": [r.tokens_per_update for r in ok
                                  if r.tokens_per_update],
            "cached_tokens": [r.cached_tokens for r in ok
                              if r.cached_tokens is not None],
            # Per-run share, aligned by run rather than by position: cached_tokens
            # can be absent on individual runs, so zipping the two filtered lists
            # would pair values from different runs.
            "cached_share": [r.cached_tokens / r.prompt_tokens for r in ok
                             if r.prompt_tokens and r.cached_tokens is not None],
            "batched_runs": sum(1 for r in ok if r.chunk_token_mismatch),
            "cacheable": cfg.prefill_cacheable,
            "token_sources": [getattr(r, "token_source", None) or "unknown" for r in ok],
        })
    return out


# --------------------------------------------------------------------------- #
# Interleaved paired A/B (repeatability path, plan §7)
# --------------------------------------------------------------------------- #
async def paired_ab(endpoint_a: str, endpoint_b: str, model: str,
                    corpus: dict[str, list[Prompt]], cfg: Config,
                    log=print, api_key_a: str | None = None,
                    api_key_b: str | None = None) -> dict:
    flat = [p for ps in corpus.values() for p in ps]
    rng = random.Random()
    a_tps: list[float] = []; b_tps: list[float] = []
    a_itl: list[float] = []; b_itl: list[float] = []
    batched = False
    n_failed = 0
    call_temps: list[float] = []
    call_sources: list[str] = []
    temps_by_cat: dict[str, list[float]] = {}
    sources_a: list[str] = []
    sources_b: list[str] = []
    attempted = {"a": 0, "b": 0}
    failed = {"a": 0, "b": 0}
    pair_mismatch = False
    wtok_a = wtok_b = 0
    wwall_a = wwall_b = 0.0

    def med(samples):
        return float(np.median(samples)) if samples else None

    async def call(ep, p, msgs):
        # A null A/B (same endpoint for a and b) gets a's key for both calls —
        # correct when the box is one server, and the keys are equal when they
        # are not.
        side = "a" if ep == endpoint_a else "b"
        attempted[side] += 1
        key = api_key_a if ep == endpoint_a else api_key_b
        temp = _prompt_temp(cfg, p)
        r = await stream_chat(ep, model, msgs, max_tokens=p.max_tokens,
                             temperature=temp,
                             top_p=cfg.top_p,
                             top_k=cfg.top_k,
                             seed=p.seed if p.seed is not None else cfg.seed,
                             timeout=cfg.timeout_s,
                             api_key=key, extra_body=_extra_body(cfg))
        r.temperature = temp
        if not r.ok:
            # A pair only counts when BOTH calls succeed, so a mis-keyed
            # endpoint 401s every call and the sweep would otherwise end as a
            # silent "pairs: 0". Surface each failure like the sibling phases.
            nonlocal n_failed
            n_failed += 1
            failed[side] += 1
            log(f"  ! {ep}: {r.error}")
        return r

    for i in range(cfg.warmup):
        p = flat[i % len(flat)]
        await call(endpoint_a, p, p.messages); await call(endpoint_b, p, p.messages)

    for i in range(cfg.ab_max_pairs):
        p = flat[i % len(flat)]
        msgs = with_nonce(p.messages, nonce(rng)) if cfg.unique_nonce else p.messages
        first_is_a = (i % 2 == 0)             # counterbalance order
        if first_is_a:
            ra = await call(endpoint_a, p, msgs); rb = await call(endpoint_b, p, msgs)
        else:
            rb = await call(endpoint_b, p, msgs); ra = await call(endpoint_a, p, msgs)
        # Median *stream-update* gap, not per-token ITL: on a speculative server
        # itl_ms is empty by construction, and pairing on it would drop every
        # pair (and used to raise TypeError on the None it left behind).
        ma = med(delivery_gaps(ra.update_gaps_ms))
        mb = med(delivery_gaps(rb.update_gaps_ms))
        if ra.ok and rb.ok and ra.decode_tps and rb.decode_tps \
                and ma is not None and mb is not None:
            a_tps.append(ra.decode_tps); b_tps.append(rb.decode_tps)
            a_itl.append(ma); b_itl.append(mb)
            # Provenance covers measured pairs only: warmup and unpaired calls
            # are not measurement runs and must not enter the counts.
            call_temps += [ra.temperature, rb.temperature]
            _sa = getattr(ra, "token_source", None) or "unknown"
            _sb = getattr(rb, "token_source", None) or "unknown"
            if _sa != _sb:
                pair_mismatch = True
            sources_a.append(_sa)
            sources_b.append(_sb)
            wtok_a += _effective_tokens(ra) - 1
            wtok_b += _effective_tokens(rb) - 1
            wwall_a += (ra.decode_wall_ms or 0.0) / 1000.0
            wwall_b += (rb.decode_wall_ms or 0.0) / 1000.0
            temps_by_cat.setdefault(p.category, []).extend(
                [ra.temperature, rb.temperature])
            call_sources += [getattr(ra, "token_source", None) or "unknown",
                             getattr(rb, "token_source", None) or "unknown"]
            if ra.chunking == "batched" or rb.chunking == "batched":
                batched = True
        if len(a_tps) >= cfg.ab_min_pairs:
            hw = paired_ci_halfwidth_pct(a_tps, b_tps, cfg.conf)
            if hw <= cfg.target_mde_pct:
                log(f"[ab] CI half-width {hw:.2f}% <= {cfg.target_mde_pct}% "
                    f"after {len(a_tps)} pairs — stopping")
                break

    tps = paired_compare(a_tps, b_tps, "decode_tps", cfg.conf, higher_is_better=True)
    tps_dict = tps.as_dict()
    if pair_mismatch:
        # Never serialize a winner computed from mismatched token counters.
        tps_dict["significant"] = False
        tps_dict["verdict"] = "inconclusive — token sources differ per pair"
    if not a_tps and n_failed:
        log(f"[ab] no pairs survived: {n_failed} failed calls "
            f"(a pair counts only when both succeed) — see errors above")
    # Distinct corner: every call 200d but none had pairable data (e.g. a
    # server that emits one-chunk/batched updates) — pairs: 0 with zero
    # failures above only said "pairs: 0".
    if not a_tps and not n_failed and cfg.ab_max_pairs > 0:
        log("[ab] no pairs survived: all calls succeeded but none had "
            "pairable gap/throughput data (check the server's streaming "
            "shape — e.g. batched updates)")
    gap_metric = "update_gap_median_ms" if batched else "itl_median_ms"
    itl = paired_compare(a_itl, b_itl, gap_metric, cfg.conf,
                         higher_is_better=False)
    paired_cv = (float(np.std(np.array(b_tps) - np.array(a_tps), ddof=1) / np.mean(a_tps))
                 if len(a_tps) > 1 else 0.0)
    return {
        "endpoint_a": endpoint_a, "endpoint_b": endpoint_b, "model": model,
        "token_sources": call_sources, "temperatures": call_temps,
        "sources_by_side": {"a": sources_a, "b": sources_b},
        "attempted_calls": attempted, "failed_calls": failed,
        "weighted": {
            "a_tps": (wtok_a / wwall_a) if wwall_a > 0 else None,
            "b_tps": (wtok_b / wwall_b) if wwall_b > 0 else None,
            "pct_diff": ((wtok_b / wwall_b) / (wtok_a / wwall_a) - 1) * 100
                        if wwall_a > 0 and wwall_b > 0 and wtok_a > 0 else None},
        "temperatures_by_category": {c: sorted(set(v))
                                       for c, v in temps_by_cat.items()},
        "pairs": len(a_tps), "decode_tps": tps_dict,
        "pair_source_mismatch": pair_mismatch,
        "gap_median": {**itl.as_dict(), "batched": batched},
        "conf": cfg.conf, "target_mde_pct": cfg.target_mde_pct,
        "paired_cv": paired_cv,
        "pairs_needed_for_mde": required_pairs_for_mde(paired_cv, cfg.target_mde_pct, cfg.conf),
        "raw": {"a_tps": a_tps, "b_tps": b_tps, "a_itl": a_itl, "b_itl": b_itl},
    }
