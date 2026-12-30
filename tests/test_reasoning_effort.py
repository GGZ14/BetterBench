"""Check the actual chat requests and the artifacts produced by run and ab."""
import json
from http.client import HTTPConnection

import pytest

from betterbench.cli import main


@pytest.fixture
def chats(monkeypatch):
    sent = []
    request = HTTPConnection.request

    def capture(self, method, path, body=None, *args, **kwargs):
        if method == "POST" and path.endswith("/chat/completions"):
            sent.append(json.loads(body))
        return request(self, method, path, body, *args, **kwargs)

    monkeypatch.setattr(HTTPConnection, "request", capture)
    return sent


@pytest.mark.parametrize("config,flags,expected", [
    ({}, [], None),
    ({"reasoning_effort": "low"}, [], "low"),
    ({"reasoning_effort": "high"}, ["--reasoning-effort", "none"], "none"),
])
def test_run_effort(server, tmp_path, chats, capsys, config, flags, expected):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({
        "warmup": 1, "runs_per_category": 1,
        "prefill_depths": [200], "prefill_warmup": 1, "prefill_runs": 1,
        "concurrency_levels": [2], "concurrency_requests": 2, **config,
    }))
    out = tmp_path / "results.json"
    main(["run", "--endpoint", server(tokens=4), "--model", "mock",
          "--categories", "chat", "--config", str(cfg), "--out", str(out), *flags])

    assert len(chats) == 6  # warmup + measured for decode and prefill, two concurrent
    assert json.loads(out.read_text())["config"]["reasoning_effort"] == expected
    html = out.with_suffix(".html").read_text()
    markdown = capsys.readouterr().out
    if expected is None:
        assert all("reasoning_effort" not in body for body in chats)
        assert "requested reasoning effort" not in html + markdown
    else:
        assert all(body["reasoning_effort"] == expected for body in chats)
        assert f"requested reasoning effort: {expected}" in html
        assert html.index(f"requested reasoning effort: {expected}") < html.index("intended cold")
        assert f"**requested reasoning effort**: {expected}" in markdown


def test_gallery_and_pair_effort(tmp_path):
    from betterbench.gallery import mismatch_chips, render_gallery, render_pair_page
    from betterbench.html_report import render_html

    def save(slug, config, cached_tokens=None):
        d = tmp_path / slug
        d.mkdir()
        rec = {"ok": True, "category": "chat", "ttft_ms": 20.0,
               "decode_tps": 50.0, "update_gaps_ms": [10.0, 10.0],
               "completion_tokens": 3, "n_chunks": 3, "chunking": "per_token",
               "cached_tokens": cached_tokens, "finish_reason": "stop"}
        res = {"schema": 2, "corpus_version": "1.0",
               "env": {"model": "mock", "endpoint": "http://127.0.0.1:0/v1",
                       "host": "h"},
               "config": {"greedy": True, "unique_nonce": True, **config},
               "single_stream": {"chat": [rec, rec]}}
        (d / "results.json").write_text(json.dumps(res))
        return res

    legacy = save("20261220-010000-legacy", {})
    default = save("20261220-020000-default", {"reasoning_effort": None})
    disabled = save("20261220-030000-none", {"reasoning_effort": "none"}, cached_tokens=16)
    high = save("20261220-040000-high", {"reasoning_effort": "high"})

    # HTML header keeps the two prefix-cache chips adjacent when cache hits occur.
    cached_html = render_html(disabled)
    assert (cached_html.index("requested reasoning effort: none")
            < cached_html.index("corpus prefix cache: cold (nonce)")
            < cached_html.index("2 from server prefix cache"))

    gallery = render_gallery(tmp_path)
    assert "requested reasoning effort: none" in gallery
    assert "requested reasoning effort: high" in gallery
    assert "requested reasoning effort: None" not in gallery

    assert mismatch_chips(legacy, default) == []
    assert mismatch_chips(default, disabled) == ["reasoning effort: — vs none"]
    pair = render_pair_page(tmp_path, "20261220-030000-none", "20261220-040000-high")
    assert "reasoning effort: none vs high" in pair


def test_ab_effort(server, tmp_path, chats, capsys):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"warmup": 1}))
    out = tmp_path / "ab.json"
    main(["ab", "--endpoint-a", server(tokens=4), "--endpoint-b", server(tokens=4),
          "--model", "mock", "--config", str(cfg), "--out", str(out),
          "--max-pairs", "1", "--reasoning-effort", "medium"])
    assert [body["reasoning_effort"] for body in chats] == ["medium"] * 4
    assert json.loads(out.read_text())["config"]["reasoning_effort"] == "medium"
    assert "**requested reasoning effort**: medium" in capsys.readouterr().out


def test_multiturn_effort(server, tmp_path, chats):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({
        "cache_sessions": 1, "cache_turns": 2,
        "cache_seed_tokens": 200, "cache_reply_max_tokens": 8,
        "concurrency_levels": [2], "concurrency_multiturn": True,
    }))
    out = tmp_path / "results.json"
    main(["run", "--endpoint", server(tokens=4, prefix_cache=True), "--model", "mock",
          "--config", str(cfg), "--out", str(out), "--no-html",
          "--concurrency", "--cache", "--reasoning-effort", "none"])
    assert [body["reasoning_effort"] for body in chats] == ["none"] * 6


def test_invalid_config_effort(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text('{"reasoning_effort": 0}')
    with pytest.raises(SystemExit, match="reasoning_effort"):
        main(["run", "--endpoint", "http://invalid", "--model", "mock", "--config", str(cfg)])


def test_gallery_prefill_chip_and_mismatch_flag(tmp_path):
    from betterbench.gallery import mismatch_chips
    warm = {"corpus_version": "1", "config": {"unique_nonce": True,
                                              "prefill_cacheable": True},
            "prefill": [{"target_depth": 8000, "pp_tps": [20]}]}
    cold = {"corpus_version": "1", "config": {"unique_nonce": True,
                                              "prefill_cacheable": False},
            "prefill": [{"target_depth": 8000, "pp_tps": [20]}]}
    chips = mismatch_chips(warm, cold)
    assert any("prefill cacheable" in c for c in chips), chips
    from betterbench.gallery import render_gallery
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "results.json").write_text(json.dumps(warm))
    gallery = render_gallery(tmp_path)
    assert "prefill: warm (deliberately cacheable)" in gallery


def test_gallery_mismatch_flags_per_prompt_temperature_overrides():
    from betterbench.gallery import mismatch_chips
    a = {"corpus_version": "1", "config": {"unique_nonce": True, "temperature": 0.6},
         "single_stream": {"conv": [{"ok": True, "temperature": 0.6}],
                           "struct": [{"ok": True, "temperature": 0.0}]}}
    b = {"corpus_version": "1", "config": {"unique_nonce": True, "temperature": 0.6},
         "single_stream": {"conv": [{"ok": True, "temperature": 0.6}]}}
    chips = mismatch_chips(a, b)
    assert any("per-prompt temperature overrides" in c for c in chips), chips
    same = mismatch_chips(b, b)
    assert not any("per-prompt temperature" in c for c in same), same


def test_gallery_mismatch_catches_temperature_reassignment():
    from betterbench.gallery import mismatch_chips
    a = {"corpus_version": "1", "config": {"unique_nonce": True, "temperature": 0.6},
         "single_stream": {"conv": [{"ok": True, "temperature": 0.6}],
                           "struct": [{"ok": True, "temperature": 0.0}]}}
    b = {"corpus_version": "1", "config": {"unique_nonce": True, "temperature": 0.6},
         "single_stream": {"conv": [{"ok": True, "temperature": 0.0}],
                           "struct": [{"ok": True, "temperature": 0.6}]}}
    chips = mismatch_chips(a, b)
    assert any("per-prompt temperature overrides" in c for c in chips), chips
    assert not any("per-prompt temperature" in c for c in mismatch_chips(a, a))


def test_gallery_mismatch_flags_revision_and_tokenization():
    from betterbench.gallery import mismatch_chips
    a = {"corpus_version": "1", "config": {"unique_nonce": True},
         "env": {"host": "h", "revision": "a" * 40},
         "measurement": {"tokenization": "server_usage"}}
    b = {"corpus_version": "1", "config": {"unique_nonce": True},
         "env": {"host": "h", "revision": "b" * 40},
         "measurement": {"tokenization": "local_fallback"}}
    chips = mismatch_chips(a, b)
    assert any("code revision" in c for c in chips), chips
    assert any("tokenization" in c for c in chips), chips
