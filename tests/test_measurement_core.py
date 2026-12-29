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
from betterbench.client import (RunResult, _Timeline, _finalize, probe_endpoint,
                                stream_chat_sync)
from betterbench.config import Config
from betterbench.env import corpus_content_hash, fingerprint
from betterbench.multiturn import multiturn_descriptor
from betterbench.prefill import prefill_descriptor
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


@pytest.mark.parametrize("field", ["tokens", "token_ids"])
def test_tokenize_fallback_uses_prompt_count_and_cache(server, monkeypatch, field):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    url = server(no_prompt_tokens=True, tokenize_tokens=3, tokenize_field=field)
    calls = []
    original = client.probe_tokenize

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(client, "probe_tokenize", counted)
    messages = [{"role": "user", "content": "hello"}]
    first = stream_chat_sync(url, "mock", messages, max_tokens=4, temperature=0.0)
    second = stream_chat_sync(url, "mock", messages, max_tokens=4, temperature=0.0)
    assert first.ok and second.ok
    assert first.prompt_tokens == 3
    assert first.prompt_token_source == "server_tokenize"
    assert first.token_source == "server_tokenize"
    assert first.completion_tokens == 4
    assert second.prompt_tokens == 3
    assert len(calls) == 1       # capability and prompt count are cached


def test_count_404_permanent_uses_tokenize_for_each_prompt(server, monkeypatch):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    # count_tokens is absent (404); /tokenize remains available.
    url = server(no_prompt_tokens=True, count_tokens=None, tokenize_tokens=3)
    calls = []
    original = client.probe_tokenize

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(client, "probe_tokenize", counted)
    first = [{"role": "user", "content": "hello"}]
    second = [{"role": "user", "content": "world"}]
    assert client._tokenize_prompt_count(url, "mock", first, None) == 3
    assert client._tokenize_prompt_count(url, "mock", second, None) == 3
    assert client._tokenize_prompt_count(url, "mock", first, None) == 3
    assert len(calls) == 2       # one fallback count per distinct request


def test_missing_tokenize_route_is_optional_and_cached(server, monkeypatch):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    url = server(no_usage=True)       # no usage and no /tokenize route
    calls = []
    original = client.probe_tokenize

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(client, "probe_tokenize", counted)
    messages = [{"role": "user", "content": "hello"}]
    first = stream_chat_sync(url, "mock", messages, max_tokens=4, temperature=0.0)
    second = stream_chat_sync(url, "mock", messages, max_tokens=4, temperature=0.0)
    assert first.ok and second.ok
    assert first.prompt_tokens is None
    assert first.token_source == "local_fallback"
    assert len(calls) == 1       # unsupported capability is cached too


def test_tokenize_messages_400_is_permanent(server, monkeypatch):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    # Basalt-like content-only /tokenize: messages are rejected with 400.
    url = server(no_prompt_tokens=True, tokenize_tokens=3,
                 tokenize_content_only=True)
    count_calls = []
    tokenize_calls = []
    original_count = client.probe_count_tokens
    original_tokenize = client.probe_tokenize

    def counted_count(*args, **kwargs):
        count_calls.append(args)
        return original_count(*args, **kwargs)

    def counted_tokenize(*args, **kwargs):
        tokenize_calls.append(args)
        return original_tokenize(*args, **kwargs)

    monkeypatch.setattr(client, "probe_count_tokens", counted_count)
    monkeypatch.setattr(client, "probe_tokenize", counted_tokenize)
    messages = [{"role": "user", "content": "hello"}]
    for _ in range(2):
        assert client._tokenize_prompt_count(url, "mock", messages, None) is None
    assert len(count_calls) == 1
    assert len(tokenize_calls) == 1       # the messages-based 400 is not retried


def test_tokenize_connection_error_is_retried(monkeypatch):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    calls = []

    class Connection:
        def __init__(self, host, port, timeout):
            pass

        def request(self, method, path, payload, headers):
            raise OSError("connection refused")

        def close(self):
            pass

    monkeypatch.setattr(client.http.client, "HTTPConnection", Connection)
    original = client.probe_tokenize

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(client, "probe_tokenize", counted)
    messages = [{"role": "user", "content": "hello"}]
    for _ in range(2):
        assert client._tokenize_prompt_count(
            "http://example.test:8123/v1", "mock", messages, None) is None
    assert len(calls) == 2       # a transient connection error is not cached


def test_tokenize_404_is_negatively_cached(monkeypatch):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    calls = []

    class Response:
        status = 404

    class Connection:
        def __init__(self, host, port, timeout):
            pass

        def request(self, method, path, payload, headers):
            pass

        def getresponse(self):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr(client.http.client, "HTTPConnection", Connection)
    original = client.probe_tokenize

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(client, "probe_tokenize", counted)
    messages = [{"role": "user", "content": "hello"}]
    for _ in range(2):
        assert client._tokenize_prompt_count(
            "http://example.test:8123/v1", "mock", messages, None) is None
    assert len(calls) == 1       # only a definitive 404 is cached negatively


def test_tokenize_positive_count_survives_later_permanent_probe(monkeypatch):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    count_calls = []
    tokenize_calls = []

    def count(*args, **kwargs):
        count_calls.append(args)
        if len(count_calls) == 1:
            return 7
        client._COUNT_TOKENS_PROBE_STATUS.permanent = True
        return None

    def tokenize(*args, **kwargs):
        tokenize_calls.append(args)
        client._TOKENIZE_PROBE_STATUS.permanent = True
        return None

    monkeypatch.setattr(client, "probe_count_tokens", count)
    monkeypatch.setattr(client, "probe_tokenize", tokenize)
    first_messages = [{"role": "user", "content": "hello"}]
    second_messages = [{"role": "user", "content": "world"}]
    assert client._tokenize_prompt_count(
        "http://example.test:8123/v1", "mock", first_messages, None) == 7
    assert client._tokenize_prompt_count(
        "http://example.test:8123/v1", "mock", second_messages, None) is None
    assert client._tokenize_prompt_count(
        "http://example.test:8123/v1", "mock", first_messages, None) == 7
    assert len(count_calls) == 2
    assert len(tokenize_calls) == 1


def test_transient_count_failure_does_not_cache_tokenize_fallback(monkeypatch):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    count_calls = []
    tokenize_calls = []

    def count(*args, **kwargs):
        count_calls.append(args)
        return None if len(count_calls) == 1 else 9

    def tokenize(*args, **kwargs):
        tokenize_calls.append(args)
        return 3

    monkeypatch.setattr(client, "probe_count_tokens", count)
    monkeypatch.setattr(client, "probe_tokenize", tokenize)
    messages = [{"role": "user", "content": "hello"}]
    url = "http://example.test:8123/v1"
    assert client._tokenize_prompt_count(url, "mock", messages, None) == 3
    # The first fallback result was not cached: count_tokens gets a second chance.
    assert client._tokenize_prompt_count(url, "mock", messages, None) == 9
    assert len(count_calls) == 2
    assert len(tokenize_calls) == 1


def test_tokenize_probe_uses_origin_chat_messages_and_count(monkeypatch):
    import betterbench.client as client
    calls = []

    class Response:
        status = 200

        def read(self):
            return b'{"count": 7}'

    class Connection:
        def __init__(self, host, port, timeout):
            calls.append(("connect", host, port, timeout))

        def request(self, method, path, payload, headers):
            calls.append(("request", method, path, payload, headers))

        def getresponse(self):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr(client.http.client, "HTTPConnection", Connection)
    messages = [{"role": "user", "content": "hello"}]
    count = client.probe_tokenize(
        "http://example.test:8123/v1", "mock", "raw text", messages=messages,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        api_key="test-key")
    assert count == 7
    request = next(call for call in calls if call[0] == "request")
    assert request[1:3] == ("POST", "/tokenize")
    body = json.loads(request[3])
    assert body["messages"] == messages
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "prompt" not in body


@pytest.mark.parametrize("response_body", [
    b'{"input_tokens": 24}',
    b'{"input_tokens": 24.0}',
])
def test_count_tokens_probe_uses_messages_options_and_input_tokens(
        monkeypatch, response_body):
    import betterbench.client as client
    calls = []

    class Response:
        status = 200

        def read(self):
            return response_body

    class Connection:
        def __init__(self, host, port, timeout):
            pass

        def request(self, method, path, payload, headers):
            calls.append((method, path, payload, headers))

        def getresponse(self):
            return Response()

        def close(self):
            pass

    monkeypatch.setattr(client.http.client, "HTTPConnection", Connection)
    messages = [{"role": "user", "content": "Literal <s> and [INST] text"}]
    count = client.probe_count_tokens(
        "http://example.test:8123/v1", "mock", messages,
        extra_body={"reasoning_effort": "none",
                    "chat_template_kwargs": {"enable_thinking": False}},
        api_key="test-key")
    assert count == 24
    method, path, payload, headers = calls[0]
    body = json.loads(payload)
    assert (method, path) == ("POST", "/v1/messages/count_tokens")
    assert body["messages"] == messages
    assert body["max_tokens"] == 1
    assert body["reasoning_effort"] == "none"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "prompt" not in body
    assert headers["Authorization"] == "Bearer test-key"


def test_stream_count_tokens_fallback_prefers_count_route(server, monkeypatch):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    url = server(no_prompt_tokens=True, count_tokens=24, tokenize_tokens=3)

    def unexpected_tokenize(*args, **kwargs):
        pytest.fail("count_tokens must take precedence over /tokenize")

    monkeypatch.setattr(client, "probe_tokenize", unexpected_tokenize)
    res = stream_chat_sync(
        url, "mock", [{"role": "user", "content": "Literal <s> and [INST] text"}],
        max_tokens=1, temperature=0.0)
    assert res.ok
    assert res.prompt_tokens == 24
    assert res.prompt_token_source == "server_tokenize"
    assert res.completion_tokens == 1


def test_tokenize_with_chunk_completion_marks_mixed(server):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    url = server(no_usage=True, tokenize_tokens=3)
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hello"}],
                           max_tokens=4, temperature=0.0)
    assert res.ok
    assert res.prompt_tokens == 3
    assert res.prompt_token_source == "server_tokenize"
    assert res.completion_tokens is None
    assert res.token_source == "mixed"


def test_failed_stream_does_not_probe_tokenize(server, monkeypatch):
    import betterbench.client as client
    with client._TOKENIZE_CACHE_LOCK:
        client._TOKENIZE_CACHE.clear()
    url = server(no_prompt_tokens=True, tokenize_tokens=3, finish_reason="abort")
    calls = []
    monkeypatch.setattr(client, "probe_tokenize",
                        lambda *args, **kwargs: calls.append(args) or 3)
    res = stream_chat_sync(url, "mock", [{"role": "user", "content": "hello"}],
                           max_tokens=4, temperature=0.0)
    assert not res.ok
    assert calls == []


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
    # (99 + 899) decode tokens over 6 s: same (tokens-1) definition as per-run.
    assert row["decode_weighted"] == pytest.approx(998.0 / 6.0)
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


def test_build_measurement_accepts_server_tokenize():
    results = {"single_stream": {"code": [
        _rec(10, 100.0, token_source="server_tokenize")]}}
    measurement = build_measurement(results)
    assert measurement["tokenization"] == "server_tokenize"
    assert measurement["token_source_runs"] == {"server_tokenize": 1}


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
           "corpus_hash": "a" * 64,
           "corpus_sources": ["corpus:chat"]}
    env.update(env_extra)
    return {"schema": 3, "betterbench_version": "x", "corpus_version": "1.0",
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


def _hash_corpus():
    return {"code": [Prompt(id="a", category="code", input_len_bucket="short",
                            output_len_bucket="short", max_tokens=64,
                            messages=[{"role": "user", "content": "hello"}])]}


def test_prefill_synthetic_descriptor_changes_fixture_hash():
    corpus = _hash_corpus()
    first = {"prefill": prefill_descriptor(Config(prefill_depths=[200]))}
    second = {"prefill": prefill_descriptor(Config(prefill_depths=[201]))}
    assert corpus_content_hash(corpus, first) == corpus_content_hash(corpus, first)
    assert corpus_content_hash(corpus, first) != corpus_content_hash(corpus, second)
    # No active synthetic descriptor retains the legacy corpus-only input.
    assert corpus_content_hash(corpus) == corpus_content_hash(corpus, None)


def test_multiturn_synthetic_descriptor_changes_fixture_hash():
    corpus = _hash_corpus()
    first = {"multiturn": multiturn_descriptor(
        Config(cache_seed_tokens=128, cache_turns=2, cache_sessions=1))}
    second = {"multiturn": multiturn_descriptor(
        Config(cache_seed_tokens=129, cache_turns=2, cache_sessions=1))}
    assert corpus_content_hash(corpus, first) == corpus_content_hash(corpus, first)
    assert corpus_content_hash(corpus, first) != corpus_content_hash(corpus, second)


def test_synthetic_hash_separates_cache_and_concurrency_workloads():
    from dataclasses import replace
    cfg = Config(run_single_stream=False, run_prefill=False, run_cache=True,
                 run_concurrency=True, concurrency_multiturn=True,
                 concurrency_levels=[1, 2], cache_sessions=2)
    first = cli._synthetic_hash_input(cfg)
    assert set(first) == {"multiturn", "concurrency_multiturn"}
    corpus = _hash_corpus()
    baseline = corpus_content_hash(corpus, first)
    changed_levels = cli._synthetic_hash_input(
        replace(cfg, concurrency_levels=[1, 3]))
    changed_sessions = cli._synthetic_hash_input(replace(cfg, cache_sessions=3))
    assert corpus_content_hash(corpus, changed_levels) != baseline
    assert corpus_content_hash(corpus, changed_sessions) != baseline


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
    # /v1/models 404s but origin /health answers: alive via the fallback.
    url = server(models_404=True, health_200=True)
    p = probe_endpoint(url, timeout=2.0)
    assert p["models"] == 404
    assert p["health"] == 200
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


def test_corpus_temperature_override_reaches_stream_chat(monkeypatch):
    """basalt-bench-compatible fixtures need per-prompt temperature (0.6 for
    conv/prose, 0.0 for struct) even when the run config has one temperature."""
    import asyncio
    from betterbench import runner
    from betterbench.client import RunResult
    from betterbench.config import Config
    from betterbench.corpus import Prompt

    seen = []

    async def fake(endpoint, model, msgs, **kw):
        seen.append((kw["max_tokens"], kw["temperature"]))
        r = RunResult(ok=True, category="x", prompt_id="p", ttft_ms=1.0,
                      prompt_tokens=10, completion_tokens=1)
        r.token_source = "server_usage"
        return r

    monkeypatch.setattr(runner, "stream_chat", fake)
    prompts = [
        Prompt("c", "conv", "short", "medium", 1200, [{"role": "user", "content": "a"}], 0.6),
        Prompt("s", "struct", "short", "long", 8192, [{"role": "user", "content": "b"}], 0.0),
        Prompt("d", "default", "short", "short", 64, [{"role": "user", "content": "c"}]),
    ]
    asyncio.run(runner._one("http://x/v1", "m", prompts[0], Config(temperature=0.7),
                            __import__("random").Random()))
    asyncio.run(runner._one("http://x/v1", "m", prompts[1], Config(temperature=0.7),
                            __import__("random").Random()))
    asyncio.run(runner._one("http://x/v1", "m", prompts[2], Config(temperature=0.7),
                            __import__("random").Random()))
    assert seen == [(1200, 0.6), (8192, 0.0), (64, 0.7)]


def test_legacy_sweep_rows_without_token_sources_count_as_unknown():
    """Measured legacy rows without provenance must not disappear from the
    measurement block; they make the headline unknown."""
    results = {"single_stream": {"chat": [{"ok": True, "token_source": "server_usage"}]},
               "prefill": [{"target_depth": 8000, "prompt_tokens": [8000, 8000],
                            "pp_tps": [20, 20]}]}
    m = build_measurement(results)
    # Runs, not rows: two legacy prefill runs are two unknown runs.
    assert m["token_source_runs"].get("unknown") == 2
    assert m["tokenization"] == "unknown"


def test_legacy_concurrency_counts_ok_runs_and_ignores_empty_levels():
    results = {"concurrency": [{"level": 1, "ok": 48},
                               {"level": 2, "ok": 0}]}
    m = build_measurement(results)
    assert m["token_source_runs"].get("unknown") == 48
    assert m["tokenization"] == "unknown"


def test_fallback_runs_keep_chunk_tokens_in_weighted_decode():
    """local_fallback runs have no server completion_tokens; their chunk count
    is the token evidence and must stay in the token-weighted aggregate."""
    from betterbench.report import _category_row
    recs = [
        {"ok": True, "token_source": "local_fallback", "n_chunks": 100,
         "completion_tokens": None, "decode_wall_ms": 1000.0, "ttft_ms": 10.0},
        {"ok": True, "token_source": "server_usage", "completion_tokens": 100,
         "decode_wall_ms": 1000.0, "ttft_ms": 10.0},
    ]
    row = _category_row("chat", recs)
    # Same definition as per-run decode ((tokens-1)/wall): (99+99)/2 s = 99.0.
    assert row["decode_weighted"] == 99.0, row["decode_weighted"]


def test_paired_ab_uses_per_prompt_temperature(monkeypatch):
    """The A/B path must honour Prompt.temperature like _one() does."""
    import asyncio
    from betterbench import runner
    from betterbench.client import RunResult
    from betterbench.config import Config
    from betterbench.corpus import Prompt

    seen = []

    async def fake(endpoint, model, msgs, **kw):
        seen.append(kw["temperature"])
        r = RunResult(ok=True, category="x", prompt_id="p", ttft_ms=1.0,
                      prompt_tokens=10, completion_tokens=10,
                      decode_tps=10.0)
        r.token_source = "server_usage"
        return r

    monkeypatch.setattr(runner, "stream_chat", fake)
    corpus = {"conv": [Prompt("c", "conv", "short", "medium", 1200,
                              [{"role": "user", "content": "a"}], 0.6)],
              "struct": [Prompt("s", "struct", "short", "long", 8192,
                                [{"role": "user", "content": "b"}], 0.0)]}
    asyncio.run(runner.paired_ab("http://a/v1", "http://b/v1", "m", corpus,
                                 Config(temperature=0.7), log=lambda *a: None))
    assert seen == [0.6, 0.6, 0.0, 0.0] or set(seen) == {0.0, 0.6}, seen


def test_schema_path_points_at_loadable_schema():
    import json as _json
    from betterbench.schema_check import schema_path
    doc = _json.loads(schema_path().read_text())
    enum = doc["properties"]["measurement"]["properties"]["tokenization"]["enum"]
    assert "server_tokenize" in enum
    assert set(doc["properties"]["measurement"]["required"]) <= {
        "timing", "tokenization", "comparability_caveat"}


def test_schema3_requires_measurement_even_without_single_stream():
    from betterbench.schema_check import validate_results
    base = {"schema": 3, "betterbench_version": "26.12.2.2",
            "corpus_version": "1.0", "config": {},
            "env": {"endpoint": "http://x/v1", "model": "m",
                    "timestamp": "2026-12-28T00:00:00Z",
                    "host": "h", "hardware_source": "client_local",
                    "revision": "a" * 40, "corpus_hash": "b" * 64,
                    "corpus_sources": ["corpus:x"]}}
    prefill_only = {**base, "prefill": [{"target_depth": 2000}]}
    assert any("measurement block missing" in x for x in validate_results(prefill_only))
    with_m = {**prefill_only, "measurement": {"timing": "client_http_stream",
              "tokenization": "server_usage", "token_source_runs": {"server_usage": 1},
              "comparability_caveat": "caveat"}}
    assert validate_results(with_m) == []
    legacy = {"schema": 1, "corpus_version": "1.0", "prefill": [{"target_depth": 2000}]}
    assert not any("measurement block missing" in x for x in validate_results(legacy))
    upstream2 = {**base, "schema": 2, "prefill": [{"target_depth": 2000}]}
    upstream2["env"] = {**base["env"], "corpus_hash": "0123456789abcdef"}
    assert not any("measurement block missing" in x or "corpus_hash" in x
                   for x in validate_results(upstream2))


def test_run_result_records_per_prompt_temperature(monkeypatch):
    import asyncio
    from betterbench import runner
    from betterbench.client import RunResult
    from betterbench.config import Config
    from betterbench.corpus import Prompt

    async def fake(endpoint, model, msgs, **kw):
        return RunResult(ok=True, category="struct", prompt_id="s",
                         ttft_ms=1.0, prompt_tokens=10, completion_tokens=1)

    monkeypatch.setattr(runner, "stream_chat", fake)
    p = Prompt("s", "struct", "short", "long", 8192,
               [{"role": "user", "content": "b"}], 0.0)
    r = asyncio.run(runner._one("http://x/v1", "m", p, Config(temperature=0.6),
                                __import__("random").Random()))
    assert r.temperature == 0.0


def test_weighted_decode_eligibility_matches_per_run_definition():
    """A one-token run has no per-run decode rate; it must not enter the
    token-weighted aggregate either."""
    from betterbench.report import _category_row
    recs = [
        {"ok": True, "token_source": "server_usage", "completion_tokens": 1,
         "decode_wall_ms": 1000.0, "ttft_ms": 10.0},
        {"ok": True, "token_source": "server_usage", "completion_tokens": 101,
         "decode_wall_ms": 1000.0, "ttft_ms": 10.0},
    ]
    row = _category_row("chat", recs)
    assert row["decode_weighted"] == 100.0, row["decode_weighted"]


def test_cache_and_ab_provenance_are_counted():
    legacy_cache = {"cache": {"sessions": [{"turns": [
        {"prompt_tokens": 100}, {"prompt_tokens": 120}]}]}}
    m = build_measurement(legacy_cache)
    assert m["token_source_runs"].get("unknown") == 2
    assert m["tokenization"] == "unknown"
    known_cache = {"cache": {"sessions": [{"turns": [
        {"prompt_tokens": 100, "token_source": "server_usage"}]}]}}
    m2 = build_measurement(known_cache)
    assert m2["token_source_runs"] == {"server_usage": 1}
    assert m2["tokenization"] == "server_usage"
    legacy_ab = {"pairs": 3}
    assert build_measurement(legacy_ab)["token_source_runs"].get("unknown") == 6
    known_ab = {"pairs": 2, "token_sources": ["server_usage", "local_fallback"]}
    m3 = build_measurement(known_ab)
    assert m3["token_source_runs"] == {"server_usage": 1, "local_fallback": 1}
    assert m3["tokenization"] == "mixed"


def test_zero_token_usage_record_uses_chunk_count_like_client():
    """client.py computes per-run decode from `completion_tokens or n_chunks`;
    a server_usage record with 0 tokens but chunks must enter the weighted
    aggregate with that same definition."""
    from betterbench.report import _category_row
    recs = [{"ok": True, "token_source": "server_usage", "completion_tokens": 0,
             "n_chunks": 101, "decode_wall_ms": 1000.0, "ttft_ms": 10.0}]
    row = _category_row("chat", recs)
    assert row["decode_weighted"] == 100.0, row["decode_weighted"]


def test_git_revision_marks_dirty_tree():
    import subprocess
    from betterbench import env as env_mod
    real_run = subprocess.run

    def fake(cmd, **kw):
        class R: pass
        r = R(); r.stdout = ""; r.returncode = 0
        if "--show-toplevel" in cmd:
            from pathlib import Path as _P
            r.stdout = str(_P.cwd()) + "\n"
        elif "ls-files" in cmd:
            r.stdout = "betterbench/env.py\n"
        elif "rev-parse" in cmd:
            r.stdout = "a" * 40 + "\n"
        elif "status" in cmd:
            r.stdout = " M betterbench/report.py\n"
        return r

    env_mod.subprocess.run = fake
    try:
        assert env_mod.git_revision() == "a" * 40 + "-dirty"
    finally:
        env_mod.subprocess.run = real_run


def test_cache_turns_without_prompt_tokens_still_count_unknown():
    legacy = {"cache": {"sessions": [{"turns": [{"prompt_tokens": None},
                                                {"token_source": "server_usage"}]}]}}
    m = build_measurement(legacy)
    assert m["token_source_runs"].get("unknown") == 1
    assert m["token_source_runs"].get("server_usage") == 1
    assert m["tokenization"] == "unknown"


def test_paired_ab_provenance_counts_only_counted_pairs(monkeypatch):
    """Warmup and unpaired calls are not measurement runs: with warmup they
    must not inflate token_sources/temperatures beyond 2 per counted pair."""
    import asyncio
    from betterbench import runner
    from betterbench.client import RunResult
    from betterbench.config import Config
    from betterbench.corpus import Prompt

    async def fake(endpoint, model, msgs, **kw):
        r = RunResult(ok=True, category="x", prompt_id="p", ttft_ms=1.0,
                      prompt_tokens=10, completion_tokens=10, decode_tps=10.0,
                      update_gaps_ms=[10.0])
        r.token_source = "server_usage"
        return r

    monkeypatch.setattr(runner, "stream_chat", fake)
    corpus = {"conv": [Prompt("c", "conv", "short", "medium", 1200,
                              [{"role": "user", "content": "a"}], 0.6)]}
    ab = asyncio.run(runner.paired_ab("http://a/v1", "http://b/v1", "m", corpus,
                                      Config(temperature=0.7, warmup=2,
                                             ab_max_pairs=1, ab_min_pairs=1),
                                      log=lambda *a: None))
    assert ab["pairs"] == 1
    assert ab["token_sources"] == ["server_usage", "server_usage"]
    assert ab["temperatures"] == [0.6, 0.6]


def test_temperature_overrides_exclude_inherited_run_temperature():
    from betterbench.report import temperature_overrides
    results = {"single_stream": {"conv": [{"temperature": 0.6}],
                                 "struct": [{"temperature": 0.0}]}}
    assert temperature_overrides(results, {"temperature": 0.6}) == [0.0]
    assert temperature_overrides(results, {"greedy": True}) == [0.6]


def test_greedy_run_overrides_per_prompt_temperature(monkeypatch):
    import asyncio
    from betterbench import runner
    from betterbench.client import RunResult
    from betterbench.config import Config
    from betterbench.corpus import Prompt

    seen = []

    async def fake(endpoint, model, msgs, **kw):
        seen.append(kw["temperature"])
        return RunResult(ok=True, category="conv", prompt_id="c",
                         ttft_ms=1.0, prompt_tokens=10, completion_tokens=1)

    monkeypatch.setattr(runner, "stream_chat", fake)
    p = Prompt("c", "conv", "short", "medium", 1200,
               [{"role": "user", "content": "a"}], 0.6)
    asyncio.run(runner._one("http://x/v1", "m", p, Config(greedy=True),
                            __import__("random").Random()))
    assert seen == [0.0]


def test_schema_json_conditional_gen3_and_enum_equality():
    import json as _json
    from betterbench.schema_check import schema_path
    doc = _json.loads(schema_path().read_text())
    enum = doc["properties"]["measurement"]["properties"]["tokenization"]["enum"]
    assert set(enum) == {"server_usage", "server_tokenize", "local_fallback",
                         "mixed", "unknown"}
    assert "pattern" not in doc["properties"]["env"]["properties"]["corpus_hash"] \
        or "anyOf" in doc["properties"]["env"]["properties"]["corpus_hash"]
    assert "allOf" in doc


def test_invalid_usage_counts_never_reach_aggregates():
    """Bool/string usage counts fall back to chunk counts in every aggregate
    path (no phantom 1-token run, no crash)."""
    from betterbench.report import _category_row, cache_hits_by_phase
    recs = [
        {"ok": True, "token_source": "local_fallback", "completion_tokens": True,
         "n_chunks": 101, "decode_wall_ms": 1000.0},
        {"ok": True, "token_source": "local_fallback", "completion_tokens": "85",
         "n_chunks": 101, "decode_wall_ms": 1000.0},
    ]
    row = _category_row("chat", recs)
    assert row["decode_weighted"] == 100.0, row["decode_weighted"]
    assert row["tokens"] == 202
    mt = {"concurrency": [{"level": 2, "replay_ttft_ms": [10.0],
                           "seed_cached_tokens": [500],
                           "cached_tokens": [900, 900]}]}
    assert cache_hits_by_phase(mt)["concurrency"] == 1


def test_reasoning_only_run_counts_as_never_answered():
    from betterbench.report import reasoning_rows
    recs = [{"ok": True, "reasoning_source": "channel",
             "reasoning_tokens_est": 300, "answer_tokens_est": 0,
             "ttfa_ms": None, "truncated_in_reasoning": False}]
    row = reasoning_rows({"single_stream": {"chat": recs}})[0]
    assert row["never_answered"] == 1


def test_run_gaps_ms_ignores_invalid_usage_counts():
    from betterbench.report import run_gaps_ms
    assert run_gaps_ms({"itl_ms": [10.0], "completion_tokens": "85",
                        "n_chunks": 17}) == [10.0]
    assert run_gaps_ms({"itl_ms": [10.0], "completion_tokens": True,
                        "n_chunks": 17}) == [10.0]
    assert run_gaps_ms({"itl_ms": [10.0], "completion_tokens": 85,
                        "n_chunks": 17}) == [50.0]
