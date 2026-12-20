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
        assert f"**requested reasoning effort**: {expected}" in markdown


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


def test_invalid_config_effort(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text('{"reasoning_effort": 0}')
    with pytest.raises(SystemExit, match="reasoning_effort"):
        main(["run", "--endpoint", "http://invalid", "--model", "mock", "--config", str(cfg)])
