"""The probed model file names the top line of the report.

The served model id is often just a family name every quant answers to
(`qwen4-35b` for iq4r, iq6r and iq8r alike). /v1/models also carries
`root`, the artifact path; the probe records its basename — quant and
variant included, host path stripped — as `env.model_file`, additive
beside the served id, and the reports headline it when present.
"""
from __future__ import annotations

import json

from betterbench.client import get_model_info
from betterbench.cli import main
from betterbench.html_report import render_html
from betterbench.report import render_markdown

ROOT = "/home/someone/radiance-models/qwen4-35b-iq6r/qwen4-35b-a3b-iq6r-mtp.rad"
BASE = "qwen4-35b-a3b-iq6r-mtp.rad"


def test_probe_returns_context_and_root_basename(server):
    ctx, base = get_model_info(server(max_ctx=4096, model_root=ROOT), "mock")
    assert ctx == 4096
    assert base == BASE
    assert "/home/someone" not in base          # host layout never recorded


def test_probe_without_root_leaves_the_file_none(server):
    assert get_model_info(server(max_ctx=4096), "mock") == (4096, None)


def _run(server, tmp_path, **kw):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"cache_sessions": 1, "cache_turns": 2,
                               "cache_seed_tokens": 200,
                               "cache_reply_max_tokens": 8}))
    out = tmp_path / "r.json"
    main(["run", "--endpoint", server(**kw), "--model", "mock",
          "--config", str(cfg), "--out", str(out), "--no-html", "--cache"])
    return json.loads(out.read_text()), out.read_text()


def test_run_records_model_file_and_headlines_it(server, tmp_path):
    res, text = _run(server, tmp_path, model_root=ROOT)
    assert res["env"]["model"] == "mock"                # served id unchanged
    assert res["env"]["model_file"] == BASE             # additive field
    assert "/home/someone" not in text                  # basename only, on disk
    md = render_markdown(res)
    assert f"`{BASE}` (served `mock`)" in md
    page = render_html(res)
    assert f"<h1>{BASE}</h1>" in page
    assert "served as <code>mock</code>" in page
    assert "/home/someone" not in page


def test_run_without_root_keeps_the_served_id_everywhere(server, tmp_path):
    res, _ = _run(server, tmp_path)
    assert "model_file" not in res["env"]
    assert "**model**: `mock`" in render_markdown(res)
    assert "<h1>mock</h1>" in render_html(res)
