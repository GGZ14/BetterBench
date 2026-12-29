"""Basalt-bench fixture parity: profile, order, and additive compatibility data."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from betterbench.cli import main
from betterbench.compat import build_compat
from betterbench.config import Config
from betterbench.corpus import load_corpus, order_corpus

ROOT = Path(__file__).resolve().parents[1]


def test_parity_profile_disables_nonce_and_orders_basalt_fixtures():
    cfg = Config.load(ROOT / "config/bb-basalt-bench-parity.json")
    assert cfg.unique_nonce is False
    assert cfg.category_order == ["conv", "struct", "prose"]
    corpus = load_corpus(ROOT / "config/basalt-bench-corpus")
    assert list(order_corpus(corpus, cfg.category_order)) == [
        "conv", "struct", "prose"]


def test_order_corpus_retains_unlisted_categories_and_removes_duplicates():
    corpus = {"prose": ["p"], "conv": ["c"], "struct": ["s"]}
    ordered = order_corpus(corpus, ["conv", "struct", "conv"])
    assert list(ordered) == ["conv", "struct", "prose"]
    assert ordered["prose"] is corpus["prose"]


def test_compat_block_derives_matching_token_and_decode_populations():
    results = {
        "schema": 3,
        "betterbench_version": "test-version",
        "env": {"revision": "test-commit"},
        "single_stream": {
            "conv": [
                {"ok": True, "completion_tokens": 100, "decode_wall_ms": 1000},
                {"ok": True, "completion_tokens": 50, "decode_wall_ms": 500},
                {"ok": False, "completion_tokens": 999, "decode_wall_ms": 1},
                {"ok": True, "completion_tokens": 999},
            ],
            "struct": [{"ok": True, "n_chunks": 20, "decode_wall_ms": 250}],
            "prose": [{"ok": True, "completion_tokens": 10, "decode_wall_ms": 0}],
        },
    }
    original = json.loads(json.dumps(results))
    compat = build_compat(results)
    assert results == original  # the native result remains untouched
    assert compat["engine"] == "betterbench"
    assert compat["engine_version"] == "test-version"
    assert compat["commit"] == "test-commit"
    assert [row["test"] for row in compat["results"]] == ["conv", "struct", "prose"]
    conv, struct, prose = compat["results"]
    assert conv["tokens"] == 150 and conv["decode_ms"] == 1500
    assert conv["tok_s"] == pytest.approx(100.0)
    assert struct["tokens"] == 20 and struct["decode_ms"] == 250
    assert struct["tok_s"] == pytest.approx(80.0)
    assert prose["runs"] == 0 and prose["tok_s"] is None
    assert compat["weighted"]["tokens"] == 170
    assert compat["weighted"]["decode_ms"] == 1750
    assert compat["weighted"]["tok_s"] == pytest.approx(170000 / 1750)


def test_run_emits_order_and_compat_without_changing_schema(server, tmp_path):
    out = tmp_path / "results.json"
    main([
        "run", "--endpoint", server(), "--model", "mock", "--decode",
        "--corpus", str(ROOT / "config/basalt-bench-corpus"),
        "--config", str(ROOT / "config/bb-basalt-bench-parity.json"),
        "--passes", "1", "--warmup", "0", "--out", str(out), "--no-html",
    ])
    results = json.loads(out.read_text())
    assert results["schema"] == 3
    assert results["config"]["unique_nonce"] is False
    assert results["env"]["fixture_order"] == ["conv", "struct", "prose"]
    assert list(results["single_stream"]) == ["conv", "struct", "prose"]
    assert [row["test"] for row in results["compat"]["results"]] == [
        "conv", "struct", "prose"]
