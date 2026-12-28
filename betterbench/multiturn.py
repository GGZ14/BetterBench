"""Multi-turn conversations for the prefix-cache (agent-workload) phase.

Every other phase sends one prompt and throws the answer away. That measures
a cold cache honestly (`unique_nonce`) but cannot measure a warm one the way a
real agent stresses it: a long context that stays fixed while short follow-ups
stack up turn after turn. The mechanism that matters is *replay*: the history
sent on turn k must be byte-identical to what the server already processed on
turn k-1 — including the assistant messages, which are the server's own
streamed replies, not our invention. A fabricated assistant turn still shares
the seed with the cached prefix, but diverges the moment the real reply
follows it, and every token after that divergence is re-prefilled. So the
session replays `res.text` verbatim (the client only captures it on request —
see `capture_text` in client.py).

What a turn records: prompt tokens, cached tokens (when the server reports
them), the hit ratio, TTFT, and `noncached_tps` — (prompt − cached) ÷ TTFT,
the prefill work the server actually did. A server that does not report
`cached_tokens` leaves those fields None, never zero, same doctrine as the
cold-cache warning: "not reported" is not "verified cold".

`cache_sweep` runs sessions one after another; `run_session` is also the
concurrency sweep's multiturn worker, where one session per level slot runs
them in parallel — the shape that stresses cache eviction, not just reuse.
"""
from __future__ import annotations

import random

from .client import RunResult, is_context_length_error, stream_chat
from .config import Config
from .corpus import nonce
from .prefill import _filler, filler_descriptor, format_nonce_tag, nonce_descriptor

# Bump when the seed/follow-up templates or their generation algorithm changes.
MULTITURN_SOURCE_VERSION = 1
_SEED_PREFIX = ("Read the following context; answer every question from it "
                "alone.\n\n")
_SEED_SUFFIX = "\n\nAcknowledge that you have read it."

# Short follow-ups: the turn being measured is the prefill of the *replayed*
# history, so the question's own length only dilutes the hit ratio.
_FOLLOWUPS = (
    "Give me a one-line recap of the context so far.",
    "List three distinct terms that appear in the context.",
    "Which design trade-off does the context weigh most? One sentence.",
    "Restate the context's main point in your own words, one sentence.",
    "What does the context say about the cost of a stale read? One sentence.",
    "Summarise only the last few sentences, in one line.",
    "Name one tool the context mentions and say what it is for.",
    "Which property does the context say a quorum protects? One sentence.",
)


def make_session_turns(seed_tokens: int, nonce_tag: str | None, turns: int,
                       rng: random.Random) -> list[dict]:
    """The user side of a session: one seed message carrying ~`seed_tokens` of
    context, then `turns`-1 short follow-ups. The runner interleaves the
    server's replies between them."""
    body = _filler(max(64, seed_tokens * 4), nonce_tag)
    seed = f"{format_nonce_tag(nonce_tag)}{_SEED_PREFIX}{body}{_SEED_SUFFIX}"
    return [{"role": "user", "content": seed}] + [
        {"role": "user", "content": ask}
        for ask in rng.choices(_FOLLOWUPS, k=max(0, turns - 1))]


def multiturn_descriptor(cfg, *, concurrency: bool = False) -> dict:
    """Describe the synthetic seed/follow-up source for one active phase.

    Cache sessions and concurrency slots are different workloads. Keeping them
    in separate descriptors prevents two runs with different session counts from
    receiving the same fixture hash.
    """
    config = {
        "seed_tokens": cfg.cache_seed_tokens,
        "turns": cfg.cache_turns,
        "reply_max_tokens": cfg.cache_reply_max_tokens,
    }
    if concurrency:
        config["levels"] = list(cfg.concurrency_levels)
    else:
        config["sessions"] = cfg.cache_sessions
    return {
        "source": "multiturn",
        "mode": "concurrency" if concurrency else "cache",
        "version": MULTITURN_SOURCE_VERSION,
        "filler": filler_descriptor(),
        "nonce": nonce_descriptor(),
        "seed": {"prefix": _SEED_PREFIX, "suffix": _SEED_SUFFIX},
        "followups": list(_FOLLOWUPS),
        "config": config,
    }


async def run_session(endpoint: str, model: str, asks: list[dict],
                      cfg: Config, api_key: str | None = None,
                      prompt_id_prefix: str = "mt"
                      ) -> tuple[list[RunResult], str | None]:
    """Walk one conversation turn by turn, replaying the server's own replies.
    Returns (ok results, stop reason): the session ends at a context-length
    rejection, any other request error, or the last turn."""
    msgs: list[dict] = []
    out: list[RunResult] = []
    extra: dict = {}
    if cfg.reasoning_effort is not None:
        extra["reasoning_effort"] = cfg.reasoning_effort
    extra.update(cfg.extra_body() or {})
    extra = extra or None
    for k, ask in enumerate(asks):
        msgs = msgs + [ask]
        # Greedy like the prefill sweep: the turn measures replayed-prefix
        # prefill, not the sampler, and identical replies keep replay stable.
        r = await stream_chat(endpoint, model, msgs,
                              max_tokens=cfg.cache_reply_max_tokens,
                              temperature=0.0, top_p=cfg.top_p, top_k=cfg.top_k,
                              seed=cfg.seed, category="cache",
                              prompt_id=f"{prompt_id_prefix}t{k}",
                              extra_body=extra, capture_text=True,
                              timeout=cfg.timeout_s, api_key=api_key)
        if not r.ok:
            if is_context_length_error(r.error):
                return out, "context limit reached"
            return out, f"turn {k + 1} failed: {r.error}"
        out.append(r)
        msgs = msgs + [{"role": "assistant", "content": getattr(r, "text", "")}]
    return out, None


async def cache_sweep(endpoint: str, model: str, cfg: Config, log=print,
                      max_ctx: int | None = None,
                      api_key: str | None = None) -> dict:
    """Sequential multi-turn sessions, each on its own fresh long context.

    Session nonces come from OS entropy, so no two runs share a prefix and the
    numbers cannot be somebody else's warm cache. A session whose seed cannot
    fit the declared context stops at turn 1; since every session uses the same
    seed size, once one is rejected that way the rest would be too, and the
    sweep stops rather than repeat the rejection.
    """
    rng = random.Random()
    out: dict = {"turns": cfg.cache_turns, "seed_tokens": cfg.cache_seed_tokens,
                 "reply_max_tokens": cfg.cache_reply_max_tokens, "sessions": []}
    need = (cfg.cache_seed_tokens + cfg.cache_reply_max_tokens
            + cfg.prefill_ctx_margin)
    if max_ctx is not None and need > max_ctx:
        out["skipped"] = (f"seed context exceeds max context {max_ctx} "
                          f"(needs ~{need} tok)")
        log(f"[cache] skipped: {out['skipped']}")
        return out
    for s in range(cfg.cache_sessions):
        asks = make_session_turns(cfg.cache_seed_tokens, nonce(rng),
                                  cfg.cache_turns, rng)
        log(f"[cache] session {s + 1}/{cfg.cache_sessions}: {cfg.cache_turns} "
            f"turns on ~{cfg.cache_seed_tokens} tok of context")
        recs, stopped = await run_session(endpoint, model, asks, cfg,
                                          api_key=api_key,
                                          prompt_id_prefix=f"mt{s}")
        turns = []
        for k, r in enumerate(recs):
            pt, ct = r.prompt_tokens, r.cached_tokens
            turns.append({
                "turn": k, "prompt_tokens": pt, "cached_tokens": ct,
                "hit_pct": (ct / pt) if pt and ct is not None else None,
                "ttft_ms": r.ttft_ms, "pp_tps": r.pp_tps,
                "noncached_tps": (max(0, pt - ct) / (r.ttft_ms / 1000.0)
                                  if pt and ct is not None and r.ttft_ms else None),
                "completion_tokens": r.completion_tokens, "decode_tps": r.decode_tps,
                "token_source": getattr(r, "token_source", None),
            })
        out["sessions"].append({"session": s, "turns": turns, "stopped": stopped})
        if stopped:
            log(f"[cache] session {s + 1} stopped: {stopped}"
                f"{'' if max_ctx else '; consider --max-model-len'}")
            if stopped == "context limit reached" and not turns:
                for s2 in range(s + 1, cfg.cache_sessions):
                    out["sessions"].append({"session": s2, "turns": [],
                                            "stopped": stopped})
                break
    return out
