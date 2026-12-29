"""OpenAI-compatible streaming client with high-resolution timing.

Stdlib-only (http.client) so BetterBench needs no HTTP dependency; concurrency
is provided by wrapping the blocking request in asyncio.to_thread, which gives
real parallelism for I/O-bound token streaming.

Captures, per request:
  * TTFT             — time from send to the first content-bearing chunk (ms)
  * update gaps      — wall-clock gaps between stream updates (ms), as measured
  * ITL              — per-token latency (ms), only when the server streams one
                       token per chunk; otherwise there is nothing to report
  * decode / total tokens-per-second
  * prompt / completion token counts (reasoning tokens included)

A note on ITL and speculative decoding. Most servers stream one token per SSE
chunk, and then the gap between chunks *is* the inter-token latency. Servers
doing speculative decoding (MTP, EAGLE, Medusa, n-gram, ...) verify several
tokens in a single forward pass and write all the accepted ones into one chunk.
Those tokens did not arrive at different times — they arrived together, in the
same network write — so for tokens inside a chunk "time between tokens" has no
answer. BetterBench does not invent one: it reports the measured update gap and
the tokens per update instead, and leaves `itl_ms` empty.

One token per SSE message is not enough on its own. Some servers flush two or
three single-token messages in one write and then pause; the client reads them
in one go and timestamps them microseconds apart — parse time, not token time.
So messages that arrive within DELIVERY_GAP_MS of each other count as one
*update* (one delivery), and every update-level number is built on deliveries.
"""
from __future__ import annotations

import asyncio
import hashlib
import http.client
import json
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any


# How far usage.completion_tokens may exceed the chunk count before we stop
# calling a stream one-token-per-chunk. Both a ratio and an absolute slack:
# `usage` counts tokens that never carried a delta (EOS, and on some servers a
# role-only opening chunk), so a genuinely 1:1 stream lands one or two tokens
# above its chunk count regardless of length — 15 of 40 records in a real
# non-speculative reference run are exactly comp == n_chunks + 1. A ratio alone
# would pass that on a 900-token generation and fail it on a 16-token prefill
# probe. The ratio is deliberately tight: whatever it admits is the worst-case
# error in any per-token latency we then report, so the 10% BetterBench used
# through 0.2.3 was ten times too loose.
CHUNK_TOKEN_TOL = 0.02
CHUNK_TOKEN_SLACK = 2

# Explicit abort signals are not normal completions. BetterBench 0.6.0 counted
# streams with partial content plus finish_reason abort/server_interrupted as
# ok=True; fail closed so partial/aborted output cannot enter an aggregate.
ABORT_FINISH_REASONS = {
    "abort": "aborted_finish",
    "server_interrupted": "server_interrupted_finish",
}
EXACT_REASONING_SOURCE = "usage.completion_tokens_details.reasoning_tokens"


# SSE messages closer together than this arrived in the same delivery. A gap
# this small would be 1,000+ tok/s on one stream, which no decoder sustains;
# what it actually measures is the client parsing a burst of messages that came
# off the socket together.
DELIVERY_GAP_MS = 1.0

# Optional server-side prompt counting, cached per endpoint/model and
# authentication session. The historical _TOKENIZE_CACHE name covers both
# routes. On Basalt/Anthropic-compatible endpoints count_tokens is preferred
# because its message semantics match chat usage; /tokenize remains a fallback.
# The lock also prevents concurrent fallback calls from probing an unsupported
# endpoint once per worker thread.
_TOKENIZE_CACHE: dict[tuple[str, str, str | None], dict] = {}
_TOKENIZE_CACHE_LOCK = threading.Lock()
_PERMANENT_TOKENIZE_STATUSES = {404, 405, 501}
_TOKENIZE_PROBE_STATUS = threading.local()
_COUNT_TOKENS_PROBE_STATUS = threading.local()


def delivery_gaps(gaps_ms: list[float]) -> list[float]:
    """Gaps between deliveries, from the gaps between SSE messages.

    Messages less than DELIVERY_GAP_MS after the previous one join its
    delivery. Each returned gap runs from the start of one delivery to the
    start of the next, so the series still sums to the same wall time. A stream
    with no bursts comes back unchanged.
    """
    out: list[float] = []
    acc = 0.0
    for g in gaps_ms:
        acc += g
        if g >= DELIVERY_GAP_MS:
            out.append(acc)
            acc = 0.0
    return out


# Servers expose the thinking phase one of two ways: a separate delta field
# (`reasoning_content` / `reasoning`), where the channel switch is unambiguous;
# or inline in `content` between literal markers.
_OPEN_MARKERS = ("<think>", "<thinking>")
_CLOSE_MARKERS = ("</think>", "</thinking>")
_CARRY = max(len(m) for m in _OPEN_MARKERS + _CLOSE_MARKERS) - 1


def _find_marker(carry: str, text: str, markers) -> tuple[int, int] | None:
    """Locate the earliest marker spanning `carry + text`.

    Returns (end_of_before, start_of_after) as offsets into `text`, clamped to
    zero for the part of the marker that landed in the previous chunk. The carry
    is why a marker split across two SSE deltas is still found.
    """
    buf = carry + text
    best = None
    for m in markers:
        i = buf.find(m)
        if i >= 0 and (best is None or i < best[0]):
            best = (i, i + len(m))
    if best is None:
        return None
    off = len(carry)
    return max(0, best[0] - off), max(0, best[1] - off)


@dataclass
class _Timeline:
    """Per-chunk bookkeeping gathered while the stream is still arriving.

    It only *counts*: which channel carried text, how much, and when the answer
    first appeared. Interpreting those counts is deferred to `_resolve_split`,
    because until the stream ends we do not know whether unmarked content was
    thinking or answering. Deliberately tiny — no transcript, one short carry
    buffer for a marker that straddles two updates.
    """
    times: list[float] = field(default_factory=list)
    # reasoning arriving on its own delta field
    chan_chars: int = 0
    chan_chunks: int = 0
    # everything arriving on `content`
    content_chars: int = 0
    content_chunks: int = 0
    first_content_at: int | None = None
    # inline <think>...</think> bookkeeping
    saw_open_marker: bool = False
    closed: bool = False
    pre_marker_chars: int = 0
    pre_marker_chunks: int = 0
    post_marker_at: int | None = None
    carry: str = ""

    @property
    def saw_reasoning_channel(self) -> bool:
        return self.chan_chunks > 0

    def add(self, content: str | None, reasoning: str | None) -> None:
        idx = len(self.times)
        self.times.append(time.perf_counter())
        if reasoning:
            self.chan_chars += len(reasoning)
            self.chan_chunks += 1
        if not content:
            return
        self.content_chars += len(content)
        self.content_chunks += 1
        if self.first_content_at is None:
            self.first_content_at = idx
        if self.saw_reasoning_channel or self.closed:
            return                      # the channel already told us where we are
        if not self.saw_open_marker and _find_marker(self.carry, content,
                                                     _OPEN_MARKERS):
            self.saw_open_marker = True
        hit = _find_marker(self.carry, content, _CLOSE_MARKERS)
        if hit is None:
            self.pre_marker_chars += len(content)
            self.pre_marker_chunks += 1
            self.carry = (self.carry + content)[-_CARRY:]
            return
        end, start = hit
        self.closed = True
        self.carry = ""
        if end:
            self.pre_marker_chars += end
            self.pre_marker_chunks += 1
        if len(content) - start > 0:
            self.post_marker_at = idx
        elif self.post_marker_at is None:
            self.post_marker_at = idx + 1   # answer begins with the next update


def classify_chunking(completion_tokens: int | None,
                     n_chunks: int) -> tuple[str, float | None]:
    """Did the server stream one token per update, or several?

    Returns (chunking, tokens_per_update) where chunking is one of
    "per_token", "batched" or "unknown". "unknown" means we have no trustworthy
    token count to divide by — we do not guess 1:1, because assuming a ratio we
    cannot see is the same mistake as scaling by one.
    """
    if not completion_tokens or n_chunks <= 1:
        return "unknown", None
    tpu = completion_tokens / n_chunks
    if tpu < 0.90:                # fewer tokens than chunks: usage is unreliable
        return "unknown", tpu
    if (completion_tokens - n_chunks) <= max(CHUNK_TOKEN_SLACK,
                                             CHUNK_TOKEN_TOL * n_chunks):
        return "per_token", tpu
    return "batched", tpu


@dataclass
class RunResult:
    ok: bool
    category: str = ""
    prompt_id: str = ""
    ttft_ms: float | None = None
    update_gaps_ms: list[float] = field(default_factory=list)  # measured, per SSE message
    tokens_per_update: float | None = None              # completion_tokens / n_deliveries
    chunking: str = "unknown"                           # per_token | batched | unknown
    decode_tps: float | None = None
    decode_wall_ms: float | None = None     # first-to-last chunk wall, measured
    # Where the completion token count came from: "server_usage" (the stream's
    # usage.completion_tokens) or "local_fallback" (chunk count standing in
    # because the server sent no usage). A successful optional prompt-token
    # probe labels a usage-backed run ``server_tokenize``; if completion tokens
    # also fell back, ``mixed`` keeps both provenance dimensions visible.
    # ``prompt_token_source`` separately records the prompt-token source.
    token_source: str | None = None
    prompt_token_source: str | None = None
    temperature: float | None = None        # effective per-run sampling temperature
    total_tps: float | None = None
    pp_tps: float | None = None                          # prompt-processing (prefill) t/s
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    # Prompt tokens the server says it served from its prefix cache. None = the
    # server does not report it; a non-zero on a run that claims a cold cache
    # means the numbers are cache lookups, not prompt processing.
    cached_tokens: int | None = None
    n_chunks: int = 0
    chunk_token_mismatch: bool = False
    finish_reason: str | None = None
    # Thinking vs answering. `reasoning_source` says how (or whether) the split
    # was established; a None split means "we could not tell", never zero.
    ttfa_ms: float | None = None                 # time to first ANSWER token
    reasoning_source: str = "none"               # channel|inline_marker|none|unknown
    reasoning_chars: int | None = None
    answer_chars: int | None = None
    reasoning_chunks: int | None = None
    answer_chunks: int | None = None
    reasoning_tokens_est: int | None = None
    answer_tokens_est: int | None = None
    # Exact server-reported split when usage.completion_tokens_details carries
    # a valid reasoning_tokens count; independent of the character-proportion
    # `_est` fields, which stay unchanged for existing report readers.
    reasoning_tokens: int | None = None
    answer_tokens: int | None = None
    reasoning_tokens_source: str | None = None
    truncated_in_reasoning: bool = False
    wall_ms: float | None = None
    error: str | None = None

    @property
    def itl_ms(self) -> list[float]:
        """Per-token inter-token latency, in ms.

        Only meaningful when the server delivers one token per update, in which
        case the gap between deliveries *is* the inter-token latency. Empty otherwise —
        never synthesised by scaling a batched gap down. Being a property, it
        also stays out of `as_dict()`, so results.json carries the measured
        series once rather than twice.
        """
        return (delivery_gaps(self.update_gaps_ms) if self.chunking == "per_token"
                else [])

    def as_dict(self) -> dict:
        d = dict(self.__dict__)
        # `text` is the streamed answer, kept only when the caller asked for
        # it (`capture_text`, for replaying multi-turn history). It is the one
        # thing here the caller never wants archived: the benchmark records
        # timings, not transcripts.
        d.pop("text", None)
        return d


def _resolve_split(res: RunResult, tl: _Timeline, t0: float, comp: int) -> None:
    """Decide what, if anything, we can say about thinking vs answering.

    The case that matters: Qwen3-style templates open `<think>` in the *prompt*,
    so a generation cut off at max_tokens emits no marker at all — it is
    genuinely indistinguishable from a non-thinking model that got truncated.
    Recording `reasoning_tokens=0, answer_tokens=everything` there credits an
    answer that never arrived, and the error flatters. So: "unknown", and the
    split stays None.
    """
    truncated = res.finish_reason == "length"
    if tl.saw_reasoning_channel:
        # Unambiguous: reasoning came on its own field, so all `content` is answer.
        res.reasoning_source = "channel"
        r_chars, r_chunks = tl.chan_chars, tl.chan_chunks
        a_chars, a_chunks = tl.content_chars, tl.content_chunks
        answer_at = tl.first_content_at
    elif tl.closed:
        res.reasoning_source = "inline_marker"
        r_chars, r_chunks = tl.pre_marker_chars, tl.pre_marker_chunks
        a_chars = tl.content_chars - tl.pre_marker_chars
        a_chunks = tl.content_chunks - tl.pre_marker_chunks
        answer_at = tl.post_marker_at
    elif tl.saw_open_marker:
        # Opened a think block and never closed it: all thinking, no answer.
        res.reasoning_source = "inline_marker"
        res.truncated_in_reasoning = True
        r_chars, r_chunks = tl.content_chars, tl.content_chunks
        a_chars = a_chunks = 0
        answer_at = None
    elif truncated:
        # No channel, no marker, and cut off — we cannot tell. Say so.
        res.reasoning_source = "unknown"
        return
    else:
        res.reasoning_source = "none"
        r_chars = r_chunks = 0
        a_chars, a_chunks = tl.content_chars, tl.content_chunks
        answer_at = tl.first_content_at

    if tl.saw_reasoning_channel and not a_chunks and truncated:
        res.truncated_in_reasoning = True

    res.reasoning_chars, res.answer_chars = r_chars, a_chars
    res.reasoning_chunks, res.answer_chunks = r_chunks, a_chunks
    if answer_at is not None and answer_at < len(tl.times):
        res.ttfa_ms = (tl.times[answer_at] - t0) * 1000.0

    # The server reports one total, so the split is apportioned by character
    # count. Chars-per-token is not constant across phases — a JSON or code
    # answer is punctuation-dense where chain-of-thought is ordinary prose — so
    # these are estimates, named `_est`, with the raw char and chunk counts kept
    # so an exact tokenizer-based split can be computed later without re-running.
    total = r_chars + a_chars
    if comp and total:
        res.reasoning_tokens_est = round(comp * r_chars / total)
        res.answer_tokens_est = comp - res.reasoning_tokens_est


def _finalize(res: RunResult, tl: _Timeline, t0: float, t_end: float,
              usage: dict | None) -> RunResult:
    chunk_times = tl.times
    res.wall_ms = (t_end - t0) * 1000.0
    res.n_chunks = len(chunk_times)
    if usage:
        res.prompt_tokens = usage.get("prompt_tokens")
        res.completion_tokens = usage.get("completion_tokens")
        prompt_count = res.prompt_tokens
        res.prompt_token_source = (
            "server_usage"
            if isinstance(prompt_count, int) and not isinstance(prompt_count, bool)
            and prompt_count >= 0 else None)
        det = usage.get("prompt_tokens_details") or {}
        res.cached_tokens = det.get("cached_tokens")
    if res.n_chunks == 0:
        res.error = res.error or "no content chunks received"
        return res
    if res.finish_reason in ABORT_FINISH_REASONS:
        res.ok = False
        res.error = (
            f"non-normal finish_reason={res.finish_reason} "
            f"({ABORT_FINISH_REASONS[res.finish_reason]})"
        )
        return res

    # Provenance must match the token population actually aggregated
    # (comp = completion_tokens or n_chunks below): a zero-token usage record
    # with chunks is counted from chunks, i.e. a local fallback.
    res.token_source = ("server_usage"
                        if isinstance(res.completion_tokens, int)
                        and not isinstance(res.completion_tokens, bool)
                        and res.completion_tokens > 0
                        else "local_fallback")
    res.ttft_ms = (chunk_times[0] - t0) * 1000.0
    # Prompt-processing throughput: prompt tokens / TTFT. TTFT includes a small
    # first-token decode + network term, negligible for large prompts; this is
    # the standard prefill-throughput approximation.
    if res.prompt_tokens and res.ttft_ms and res.ttft_ms > 0:
        res.pp_tps = res.prompt_tokens / (res.ttft_ms / 1000.0)
    # The measured series: wall-clock time between stream updates. Never derived.
    res.update_gaps_ms = [(chunk_times[i] - chunk_times[i - 1]) * 1000.0
                          for i in range(1, len(chunk_times))]

    # One normalized token count for classification, split and rates: a
    # truthy-but-invalid usage count (e.g. JSON true) must not leak through.
    comp = (res.completion_tokens
            if isinstance(res.completion_tokens, int)
            and not isinstance(res.completion_tokens, bool)
            and res.completion_tokens > 0
            else res.n_chunks)
    # Classify on deliveries, not SSE messages: a burst of single-token
    # messages that arrived together is several tokens per update.
    n_deliveries = res.n_chunks - (len(res.update_gaps_ms)
                                   - len(delivery_gaps(res.update_gaps_ms)))
    # Classification keeps the upstream rule: without a trustworthy usage
    # count the chunking stays "unknown" instead of guessing from chunks.
    _valid = (res.completion_tokens
              if isinstance(res.completion_tokens, int)
              and not isinstance(res.completion_tokens, bool)
              and res.completion_tokens > 0 else None)
    res.chunking, res.tokens_per_update = classify_chunking(_valid,
                                                            n_deliveries)
    res.chunk_token_mismatch = (res.chunking == "batched")   # kept for old readers
    _resolve_split(res, tl, t0, comp)
    details = usage.get("completion_tokens_details") if usage else None
    if isinstance(details, dict):
        rt = details.get("reasoning_tokens")
        comp_tok = _valid
        if (
            isinstance(rt, int) and not isinstance(rt, bool)
            and isinstance(comp_tok, int) and not isinstance(comp_tok, bool)
            and 0 <= rt <= comp_tok
        ):
            res.reasoning_tokens = rt
            res.answer_tokens = comp_tok - rt
            res.reasoning_tokens_source = EXACT_REASONING_SOURCE

    # Decode wall is first-to-last DELIVERY. With a single delivery (one
    # burst flush) there is no inter-token gap to measure, and the tiny wall
    # would fabricate an implausible decode rate; such runs keep total_tps.
    if n_deliveries > 1:
        decode_wall = chunk_times[-1] - chunk_times[0]
        if decode_wall > 0:
            res.decode_wall_ms = decode_wall * 1000.0
        if decode_wall > 0 and comp > 1:
            res.decode_tps = (comp - 1) / decode_wall  # first token belongs to TTFT
    total_wall = t_end - t0
    if total_wall > 0 and comp:
        res.total_tps = comp / total_wall
    res.ok = True
    return res


def _build_payload(model, messages, *, max_tokens, temperature, top_p, top_k,
                   seed, extra_body):
    p: dict[str, Any] = {
        "model": model, "messages": messages, "max_tokens": max_tokens,
        "temperature": temperature, "top_p": top_p, "stream": True,
        "stream_options": {"include_usage": True},
    }
    if top_k is not None:
        p["top_k"] = top_k
    if seed is not None:
        p["seed"] = seed
    if extra_body:
        p.update(extra_body)
    return p


def _auth_headers(api_key: str | None) -> dict[str, str]:
    """The credential alone, when there is one — nothing about content type.

    A key travels on the wire only and is never recorded in any result this
    tool writes (the endpoint IS recorded, and a gateway behind it does not
    change when the key does). Kept separate from content negotiation because
    the two GET probes below want `Accept: application/json`, not the streaming
    POST's `text/event-stream`: a gateway strict enough to enforce Accept —
    exactly the deployment a Bearer key implies — would answer those 406, and
    `get_model_context` reads any non-200 as "context window unknown".
    """
    return {"Authorization": "Bearer " + api_key} if api_key else {}


def _stream_headers(api_key: str | None) -> dict[str, str]:
    return {"Content-Type": "application/json", "Accept": "text/event-stream",
            **_auth_headers(api_key)}


def _json_headers(api_key: str | None) -> dict[str, str]:
    return {"Accept": "application/json", **_auth_headers(api_key)}


def stream_chat_sync(base_url: str, model: str, messages: list[dict], *,
                     max_tokens: int, temperature: float, top_p: float = 0.95,
                     top_k: int | None = 20, seed: int | None = None,
                     category: str = "", prompt_id: str = "",
                     extra_body: dict | None = None,
                     timeout: float = 600.0, api_key: str | None = None,
                     capture_text: bool = False) -> RunResult:
    """One streamed request, timed. With `capture_text` the streamed *content*
    (never the reasoning deltas — an agent replays messages, not thoughts)
    arrives as `res.text` for the caller to replay; see RunResult.as_dict."""
    url = base_url.rstrip("/") + "/chat/completions"
    u = urllib.parse.urlparse(url)
    payload = _build_payload(model, messages, max_tokens=max_tokens,
                             temperature=temperature, top_p=top_p, top_k=top_k,
                             seed=seed, extra_body=extra_body)
    res = RunResult(ok=False, category=category, prompt_id=prompt_id)
    ConnCls = (http.client.HTTPSConnection if u.scheme == "https"
               else http.client.HTTPConnection)
    conn = ConnCls(u.hostname, u.port or (443 if u.scheme == "https" else 80),
                   timeout=timeout)
    tl = _Timeline()
    text_parts: list[str] = []
    usage: dict | None = None
    t0 = time.perf_counter()
    try:
        path = u.path + (("?" + u.query) if u.query else "")
        conn.request("POST", path, json.dumps(payload),
                     _stream_headers(api_key))
        resp = conn.getresponse()
        if resp.status != 200:
            res.error = f"HTTP {resp.status}: {resp.read()[:300].decode('utf-8','replace')}"
            return res
        for raw in resp:                       # yields dechunked lines
            line = raw.decode("utf-8", "replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("error") is not None:
                err = obj["error"]
                if isinstance(err, dict):
                    etype = err.get("type")
                    emsg = err.get("message")
                    if isinstance(etype, str) and isinstance(emsg, str):
                        detail = f"{etype}: {emsg}"
                    else:
                        detail = json.dumps(err, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                elif isinstance(err, str):
                    detail = err
                else:
                    detail = json.dumps(err, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                res.ok = False
                res.error = f"SSE error event: {detail}"
                res.wall_ms = (time.perf_counter() - t0) * 1000.0
                res.n_chunks = len(tl.times)
                return res
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason"):
                res.finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            content = delta.get("content")
            reasoning = delta.get("reasoning_content")
            if reasoning is None:
                reasoning = delta.get("reasoning")
            if not isinstance(content, str) or not content:
                content = None
            if not isinstance(reasoning, str) or not reasoning:
                reasoning = None
            if content is not None or reasoning is not None:
                tl.add(content, reasoning)
                if content and capture_text:
                    text_parts.append(content)
    except Exception as e:  # noqa: BLE001
        res.error = f"{type(e).__name__}: {e}"
        return res
    finally:
        try:
            conn.close()
        except Exception:
            pass
    # Do not include an optional tokenization probe in the measured wall time.
    # Finalize first: failed, aborted and empty streams must not trigger a probe.
    t_end = time.perf_counter()
    res = _finalize(res, tl, t0, t_end, usage)
    if res.ok:
        prompt_count = res.prompt_tokens
        if not (isinstance(prompt_count, int) and not isinstance(prompt_count, bool)
                and prompt_count >= 0):
            token_count = _tokenize_prompt_count(
                base_url, model, messages, api_key, extra_body=extra_body,
                timeout=max(0.1, min(float(timeout), 5.0)))
            if token_count is not None:
                res.prompt_tokens = token_count
                res.prompt_token_source = "server_tokenize"
                if res.prompt_tokens and res.ttft_ms and res.ttft_ms > 0:
                    res.pp_tps = res.prompt_tokens / (res.ttft_ms / 1000.0)
                # Preserve the distinction when completion tokens also had to
                # come from chunks; a probe alone must not hide that fallback.
                res.token_source = ("mixed" if res.token_source == "local_fallback"
                                    else "server_tokenize")
    if capture_text:
        res.text = "".join(text_parts)
    return res


async def stream_chat(base_url: str, model: str, messages: list[dict],
                      **kwargs) -> RunResult:
    """Async wrapper — real parallelism for the concurrency sweep via threads."""
    return await asyncio.to_thread(stream_chat_sync, base_url, model, messages, **kwargs)


def get_model_context(base_url: str, model: str,
                      timeout: float = 5.0, api_key: str | None = None) -> int | None:
    """Best-effort probe of the model's max context window via GET /v1/models.

    vLLM (and several other OpenAI-compatible servers) expose `max_model_len`
    per model entry. Returns the length in tokens, or None if unavailable — in
    which case the caller falls back to runtime detection of context-length
    errors. Never raises.
    """
    url = base_url.rstrip("/") + "/models"
    u = urllib.parse.urlparse(url)
    ConnCls = (http.client.HTTPSConnection if u.scheme == "https"
               else http.client.HTTPConnection)
    try:
        conn = ConnCls(u.hostname, u.port or (443 if u.scheme == "https" else 80),
                       timeout=timeout)
        conn.request("GET", u.path + (("?" + u.query) if u.query else ""),
                     headers=_json_headers(api_key))
        resp = conn.getresponse()
        if resp.status != 200:
            conn.close()
            return None
        obj = json.loads(resp.read().decode("utf-8", "replace"))
        conn.close()
    except Exception:
        return None
    data = obj.get("data") or []
    if not data:
        return None
    entry = next((m for m in data if m.get("id") == model), data[0])
    for key in ("max_model_len", "max_context_length", "context_length",
                "max_seq_len", "context_window"):
        v = entry.get(key)
        if isinstance(v, int) and v > 0:
            return v
    return None


def is_context_length_error(err: str | None) -> bool:
    """True if a request error is the server rejecting an over-long prompt."""
    if not err:
        return False
    e = err.lower()
    return ("maximum context length" in e
            or "context length" in e
            or "reduce the length" in e
            or "longer than the maximum" in e
            or "please reduce" in e)


def ping(base_url: str, timeout: float = 3.0, api_key: str | None = None) -> bool:
    url = base_url.rstrip("/") + "/models"
    u = urllib.parse.urlparse(url)
    ConnCls = (http.client.HTTPSConnection if u.scheme == "https"
               else http.client.HTTPConnection)
    try:
        conn = ConnCls(u.hostname, u.port or (443 if u.scheme == "https" else 80),
                       timeout=timeout)
        conn.request("GET", u.path + (("?" + u.query) if u.query else ""),
                     headers=_json_headers(api_key))
        ok = conn.getresponse().status == 200
        conn.close()
        return ok
    except Exception:
        return False


def _get_status(url: str, timeout: float,
                api_key: str | None) -> int | None:
    """GET one URL, return the HTTP status or None if unreachable."""
    u = urllib.parse.urlparse(url)
    ConnCls = (http.client.HTTPSConnection if u.scheme == "https"
               else http.client.HTTPConnection)
    try:
        conn = ConnCls(u.hostname, u.port or (443 if u.scheme == "https" else 80),
                       timeout=timeout)
        conn.request("GET", u.path + (("?" + u.query) if u.query else ""),
                     headers=_json_headers(api_key))
        status = conn.getresponse().status
        conn.close()
        return status
    except Exception:
        return None


def _tokenize_prompt(messages: list[dict]) -> str:
    """Best-effort raw prompt text for the direct text-tokenize API.

    The normal fallback sends ``messages`` instead, so the server applies its
    chat template. This text is retained for direct callers and as a stable
    fallback representation; roles and template overhead are not invented here.
    """
    return "\n".join(str(m.get("content", "")) for m in messages)


def _tokenize_request(model: str, messages: list[dict] | None, prompt: str,
                      extra_body: dict | None) -> dict:
    """Build the tokenize request, preserving chat-template-affecting options."""
    if messages is not None:
        payload = {"model": model, "messages": messages}
    else:
        payload = {"model": model, "prompt": prompt}
    if extra_body:
        for key in ("chat_template_kwargs", "reasoning_effort"):
            if key in extra_body:
                payload[key] = extra_body[key]
    return payload


def probe_tokenize(base_url: str, model: str, prompt: str, *,
                   timeout: float = 5.0, api_key: str | None = None,
                   messages: list[dict] | None = None,
                   extra_body: dict | None = None) -> int | None:
    """Optional origin-root ``POST /tokenize`` compatibility probe; never raises.

    With ``messages``, servers that support this variant apply their chat
    template. Direct callers can instead supply raw ``prompt`` text. Basalt
    accepts only ``content`` here and its content semantics can differ from chat
    usage, so the message-based fallback in ``_tokenize_prompt_count`` prefers
    ``count_tokens`` first. Both token lists and the numeric ``count`` response
    are accepted. A missing route, authentication failure, invalid JSON, or an
    unexpected response shape is deliberately indistinguishable from an
    unavailable optional feature.
    """
    _TOKENIZE_PROBE_STATUS.permanent = False
    u = urllib.parse.urlparse(base_url)
    if u.scheme not in ("http", "https") or not u.netloc:
        return None
    # vLLM exposes /tokenize at the origin root, not below /v1.
    url = urllib.parse.urlunparse((u.scheme, u.netloc, "/tokenize", "", "", ""))
    u = urllib.parse.urlparse(url)
    ConnCls = (http.client.HTTPSConnection if u.scheme == "https"
               else http.client.HTTPConnection)
    conn = None
    try:
        conn = ConnCls(u.hostname, u.port or (443 if u.scheme == "https" else 80),
                       timeout=timeout)
        payload = json.dumps(_tokenize_request(model, messages, prompt, extra_body),
                             ensure_ascii=False)
        headers = {**_json_headers(api_key), "Content-Type": "application/json"}
        conn.request("POST", u.path, payload, headers)
        resp = conn.getresponse()
        if resp.status != 200:
            # A messages-based 400 means this server does not support that
            # request shape (Basalt requires content). Do not retry it forever;
            # direct prompt/content callers keep the transient-error policy.
            _TOKENIZE_PROBE_STATUS.permanent = (
                resp.status in _PERMANENT_TOKENIZE_STATUSES
                or (resp.status == 400 and messages is not None))
            return None
        obj = json.loads(resp.read().decode("utf-8", "replace"))
        if not isinstance(obj, dict):
            return None
        for key in ("tokens", "token_ids"):
            value = obj.get(key)
            if isinstance(value, list):
                return len(value)
            if (isinstance(value, int) and not isinstance(value, bool)
                    and value >= 0):
                return value
        count = obj.get("count")
        if (isinstance(count, int) and not isinstance(count, bool)
                and count >= 0):
            return count
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    return None


def probe_count_tokens(base_url: str, model: str, messages: list[dict], *,
                       timeout: float = 5.0, api_key: str | None = None,
                       extra_body: dict | None = None) -> int | None:
    """Optional ``POST {base}/messages/count_tokens`` probe; never raises.

    The original chat messages are sent unchanged, together with the
    template-affecting options used for the completion request. On Basalt and
    Anthropic-compatible endpoints, ``input_tokens`` includes the chat template
    and special tokens and is the same prompt population as
    ``usage.prompt_tokens``; no equivalent semantics are assumed for other
    servers. A missing route, authentication failure, invalid JSON, or an
    unexpected response shape means that this optional probe is unavailable,
    not that the prompt contains zero tokens.
    """
    _COUNT_TOKENS_PROBE_STATUS.permanent = False
    u = urllib.parse.urlparse(base_url)
    if u.scheme not in ("http", "https") or not u.netloc:
        return None
    path = u.path.rstrip("/") + "/messages/count_tokens"
    if u.query:
        path += "?" + u.query
    ConnCls = (http.client.HTTPSConnection if u.scheme == "https"
               else http.client.HTTPConnection)
    conn = None
    try:
        conn = ConnCls(u.hostname, u.port or (443 if u.scheme == "https" else 80),
                       timeout=timeout)
        payload = _tokenize_request(model, messages, _tokenize_prompt(messages),
                                    extra_body)
        payload["max_tokens"] = 1
        headers = {**_json_headers(api_key), "Content-Type": "application/json"}
        conn.request("POST", path, json.dumps(payload, ensure_ascii=False), headers)
        resp = conn.getresponse()
        if resp.status != 200:
            _COUNT_TOKENS_PROBE_STATUS.permanent = (
                resp.status in _PERMANENT_TOKENIZE_STATUSES)
            return None
        obj = json.loads(resp.read().decode("utf-8", "replace"))
        if not isinstance(obj, dict):
            return None
        count = obj.get("input_tokens")
        # JSON decoders may represent an integral token count as 24.0.
        if isinstance(count, float) and count.is_integer():
            count = int(count)
        if (isinstance(count, int) and not isinstance(count, bool)
                and count >= 0):
            return count
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    return None


def _tokenize_prompt_count(base_url: str, model: str, messages: list[dict],
                           api_key: str | None, timeout: float = 5.0,
                           extra_body: dict | None = None) -> int | None:
    """Cached optional server-side prompt count for one endpoint/model session.

    Prefer ``count_tokens`` with the original messages. If that route is
    unavailable, try the existing ``/tokenize`` compatibility probe. Route
    availability is cached separately: a permanent count_tokens 404 must not
    hide a working /tokenize route. Fallback counts are cached only after a
    permanent count_tokens 404/405/501; a transient count failure leaves the
    request uncached so the next identical request retries count_tokens.
    """
    prompt = _tokenize_prompt(messages)
    request = _tokenize_request(model, messages, prompt, extra_body)
    request_key = hashlib.sha256(json.dumps(
        request, sort_keys=True, default=str, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    key = (base_url.rstrip("/"), model, api_key)
    with _TOKENIZE_CACHE_LOCK:
        state = _TOKENIZE_CACHE.get(key)
        if state is not None and request_key in state["counts"]:
            return state["counts"][request_key]
        if state is not None and not state["supported"]:
            return None
        if state is None:
            state = {"supported": True, "counts": {},
                     "count_supported": None, "tokenize_supported": None}
            _TOKENIZE_CACHE[key] = state

        count = None
        count_from_tokenize = False
        count_permanent_unsupported = state.get("count_supported") is False
        if state.get("count_supported") is not False:
            # Do not inherit a permanent status from an earlier probe when a
            # caller replaces either probe (for example in a test double).
            _COUNT_TOKENS_PROBE_STATUS.permanent = False
            count = probe_count_tokens(base_url, model, messages,
                                       timeout=timeout, api_key=api_key,
                                       extra_body=extra_body)
            if count is not None:
                state["count_supported"] = True
            elif getattr(_COUNT_TOKENS_PROBE_STATUS, "permanent", False):
                state["count_supported"] = False
                count_permanent_unsupported = True

        if count is None and state.get("tokenize_supported") is not False:
            count_from_tokenize = True
            _TOKENIZE_PROBE_STATUS.permanent = False
            count = probe_tokenize(base_url, model, prompt, timeout=timeout,
                                   api_key=api_key, messages=messages,
                                   extra_body=extra_body)
            if count is not None:
                state["tokenize_supported"] = True
            elif getattr(_TOKENIZE_PROBE_STATUS, "permanent", False):
                state["tokenize_supported"] = False

        # ``supported`` is a negative-cache marker only when both routes have
        # definitively failed. Unknown/transient states remain retryable.
        state["supported"] = not (
            state.get("count_supported") is False
            and state.get("tokenize_supported") is False)
        # A fallback count is reusable only after count_tokens has definitively
        # failed. After a transient count failure, leave request_key uncached so
        # the next identical request retries count_tokens first.
        if count is not None and (
                not count_from_tokenize or count_permanent_unsupported):
            state["counts"][request_key] = count
        return count


def probe_endpoint(base_url: str, timeout: float = 5.0,
                   api_key: str | None = None) -> dict:
    """Liveness pre-flight that does not abort on a missing /models.

    Order: GET {base}/models (the OpenAI-compatible route), then — because a
    gateway may 401/404/405 that route while the server itself is healthy —
    GET {origin}/health at the scheme://host:port root, NOT under the base
    path. `alive` is True when either answers 200; a False here is a warning,
    never a hard stop: the measured request is the ground truth.
    """
    base = base_url.rstrip("/")
    models = _get_status(base + "/models", timeout, api_key)
    u = urllib.parse.urlparse(base)
    origin = f"{u.scheme}://{u.netloc}"
    health = _get_status(origin + "/health", timeout, api_key)
    return {"models": models, "health": health,
            "alive": models == 200 or health == 200}
