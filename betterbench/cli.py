"""BetterBench command line: run · report · compare (files | no args = interactive session) · ab."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from . import CORPUS_VERSION, RESULTS_SCHEMA, __version__
from .client import get_model_context, probe_endpoint
from .config import REASONING_EFFORTS, Config
from .corpus import load_corpus, order_corpus
from .compat import build_compat
from .env import corpus_content_hash, fingerprint
from .metrics import paired_compare
from .html_report import render_html
from .report import (build_measurement, render_ab_markdown, render_markdown,
                     sample_gate)
from .schema_check import validate_results
from .runner import concurrency_sweep, paired_ab, prefill_sweep, single_stream
from .multiturn import cache_sweep, multiturn_descriptor
from .prefill import prefill_descriptor
from .runs import allocate_run_dir, betterbench_home, RUNS_SUBDIR
from . import update


# `--quick` preset: a short smoke run, not a publishable measurement.
QUICK_PASSES = 5
QUICK_WARMUP = 1


def _kv(value: str) -> tuple[str, str]:
    key, sep, val = value.partition("=")
    if not sep or not key.strip():
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {value!r}")
    return key.strip(), val.strip()


def _positive_int(value: str) -> int:
    if not value.lstrip("+").isdigit() or int(value) < 1:
        raise argparse.ArgumentTypeError(
            f"expected a whole number of 1 or more, got {value!r}")
    return int(value)


def _non_negative_int(value: str) -> int:
    if not value.lstrip("+").isdigit():
        raise argparse.ArgumentTypeError(
            f"expected a whole number of 0 or more, got {value!r}")
    return int(value)


def _json_object(value: str) -> dict:
    try:
        obj = json.loads(value)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"expected a JSON object, got {value!r}: {e}")
    if not isinstance(obj, dict):
        raise argparse.ArgumentTypeError(
            f"expected a JSON object, got {type(obj).__name__}")
    return obj


def _load(cfg_path, overrides: dict) -> Config:
    cfg = Config.load(cfg_path)
    for k, v in overrides.items():
        if v is not None and hasattr(cfg, k):
            setattr(cfg, k, v)
    if cfg.reasoning_effort is not None and cfg.reasoning_effort not in REASONING_EFFORTS:
        sys.exit(f"reasoning_effort must be null or one of {', '.join(REASONING_EFFORTS)}")
    return cfg


def _atomic_write(path: str | Path, text: str) -> None:
    """Write `text` to `path`: a temp file in the same directory, fsync'd,
    then renamed onto the target. A run that dies mid-write therefore
    leaves neither a half-written file — the target is either old or
    complete new, never part of both — nor a stray temp file: the temp is
    cleaned up on failure.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _html_path(out: str, html_out: str | None) -> Path:
    return Path(html_out) if html_out else Path(out).with_suffix(".html")


def _emit_html(results: dict, out: str, html_out: str | None, disabled: bool) -> None:
    """Write the standalone HTML report beside the results JSON."""
    if disabled:
        return
    path = _html_path(out, html_out)
    _atomic_write(path, render_html(results))
    print(f"\nwrote {path}  —  open it in a browser for the charted report:")
    print(f"    file://{path.resolve()}")


# The measured phases, in the order they run: CLI selector flag -> the
# Config field that decides whether the phase happens at all. `cache` is
# opt-in in its config field: it deliberately warms the prefix cache, so it
# runs last (the nonce'd phases must not inherit its prefixes) and never
# unasked.
PHASES = {"decode": "run_single_stream",
          "prefill": "run_prefill",
          "concurrency": "run_concurrency",
          "cache": "run_cache"}


def _phase_overrides(args) -> dict:
    """Resolve --decode / --prefill / --concurrency into Config overrides.

    Naming a phase selects it and *only* it, so `--prefill` is the whole
    command needed to re-measure prompt processing; naming several runs those
    several. With none named, nothing here overrides the config file — the
    older `--no-*` flags still switch a phase off, and a `run_*: false` in a
    --config file is finally honoured instead of being overwritten.
    """
    selected = set(args.only or ())
    contradicted = [f"--{n}" for n in ("prefill", "concurrency")
                    if n in selected and getattr(args, f"no_{n}")]
    if contradicted:
        sys.exit(f"{' and '.join(contradicted)} asked for and switched off in the "
                 f"same command — drop one.")
    if selected:
        return {field: (name in selected or (name == "cache" and args.with_cache))
                for name, field in PHASES.items()}
    return {"run_prefill": False if args.no_prefill else None,
            "run_concurrency": False if args.no_concurrency else None,
            "run_cache": True if args.with_cache else None}


def _synthetic_hash_input(cfg) -> dict | None:
    """Versioned descriptors for every synthetic generator selected for this run."""
    descriptors = {}
    if cfg.run_prefill:
        descriptors["prefill"] = prefill_descriptor(cfg)
    if cfg.run_cache:
        descriptors["multiturn"] = multiturn_descriptor(cfg)
    if cfg.run_concurrency and cfg.concurrency_multiturn:
        descriptors["concurrency_multiturn"] = multiturn_descriptor(
            cfg, concurrency=True)
    return descriptors or None


def _api_key(flag_value: str | None) -> str | None:
    """Flag first, then the env var — so the key can stay out of shell history."""
    return flag_value or os.environ.get("BETTERBENCH_API_KEY") or None


def _resolve_out(explicit: str | None, model: str, name: str | None, fname: str) -> Path:
    """Explicit --out wins; otherwise a fresh, versioned dir under
    $BETTERBENCH_HOME (default ~/.betterbench)/runs/ — never the cwd."""
    if not explicit:
        return allocate_run_dir(model, name) / fname
    p = Path(explicit)
    if p.is_dir():
        # A reused dir keeps the PREVIOUS run's results.json sitting there while
        # this run writes nothing - stale numbers then read as fresh. Fail loud.
        sys.exit(f"--out {p} is an existing directory; pass a new file path, or "
                 "omit --out to get a versioned run dir")
    return p


def cmd_run(args):
    # --passes wins over the config file; --quick only fills in what wasn't asked
    # for explicitly, so `--quick --warmup 3` keeps the 3 warmups you asked for.
    passes, warmup = args.passes, args.warmup
    if args.quick:
        passes = QUICK_PASSES if passes is None else passes
        warmup = QUICK_WARMUP if warmup is None else warmup

    api_key = _api_key(args.api_key)

    cfg = _load(args.config, {
        "runs_per_category": passes, "warmup": warmup,
        "greedy": args.greedy or None,
        "reasoning_effort": args.reasoning_effort,
        "seed": args.seed, "max_model_len": args.max_model_len,
        "cache_turns": args.cache_turns, "cache_sessions": args.cache_sessions,
        "cache_seed_tokens": args.cache_seed_tokens,
        "cache_reply_max_tokens": args.cache_reply_tokens,
        "concurrency_multiturn": args.concurrency_multiturn or None,
        "unique_nonce": args.unique_nonce,
        "prefill_cacheable": args.prefill_cacheable or None,
        "chat_template_kwargs": args.chat_template_kwargs,
        **_phase_overrides(args),
    })
    phases = [name for name, field in PHASES.items() if getattr(cfg, field)]
    if not phases:
        sys.exit("every phase is switched off — nothing to measure. Pass "
                 "--decode, --prefill, --concurrency or --cache to pick one.")
    # The prefill and multi-turn cache/concurrency sweeps synthesise their own
    # prompts, so runs without single-stream or single-shot concurrency neither
    # need a corpus nor should record one they never read.
    needs_corpus = (cfg.run_single_stream
                    or (cfg.run_concurrency and not cfg.concurrency_multiturn))
    corpus = (order_corpus(load_corpus(args.corpus, args.categories), cfg.category_order)
              if needs_corpus else {})
    if not corpus and needs_corpus:
        if args.corpus:
            sys.exit(f"no prompts found in --corpus {args.corpus!r} "
                     f"(need *.jsonl files; check --categories {args.categories})")
        from .corpus import corpus_search_paths
        searched = "\n  ".join(str(p) for p in corpus_search_paths())
        sys.exit("no prompts found. Looked in:\n  " + searched +
                 "\nIf you installed with `pip install -e .`, this is a known "
                 "path issue — update to the latest version, or pass "
                 "--corpus /path/to/corpus/v1 explicitly.")
    banner = f"BetterBench {__version__} · corpus v{CORPUS_VERSION}"
    if needs_corpus:
        banner += (f" · {sum(len(v) for v in corpus.values())} prompts "
                   f"in {len(corpus)} categories")
    print(banner)
    print(f"phases: {', '.join(phases)}")
    if cfg.run_single_stream:
        print(f"{cfg.warmup} warmup + {cfg.runs_per_category} measured passes per category"
              f"{'  (quick mode — smoke check, not a publishable result)' if args.quick else ''}")

    results = {
        "schema": RESULTS_SCHEMA,
        "betterbench_version": __version__,
        "corpus_version": CORPUS_VERSION,
        "config": cfg.as_dict(),
        "env": fingerprint(args.endpoint, args.model,
                           {"categories": list(corpus.keys()),
                            "notes": dict(args.note or [])}),
    }
    if needs_corpus:
        results["env"]["fixture_order"] = list(corpus)
    results["env"]["corpus_hash"] = corpus_content_hash(
        corpus, synthetic=_synthetic_hash_input(cfg))
    # Which sources the prompts actually came from: the loaded corpus
    # categories, plus the synthetic generators a phase would have used. The
    # hash covers corpus content and versioned source descriptors; random
    # nonces and server-generated replies are deliberately not hashed.
    sources = [f"corpus:{c}" for c in corpus]
    if cfg.run_prefill:
        sources.append("synthetic:prefill")
    if cfg.run_cache:
        sources.append("synthetic:multiturn")
    if cfg.run_concurrency and cfg.concurrency_multiturn:
        sources.append("synthetic:concurrency_multiturn")
    results["env"]["corpus_sources"] = sources

    # Resolve the model's context window: explicit override, else auto-detect.
    # Used to skip prefill depths and multi-turn cache seeds that wouldn't fit
    # (avoids HTTP 400s mid-sweep), so only those sweeps earn the round trip.
    needs_ctx = (cfg.run_prefill or cfg.run_cache
                 or (cfg.run_concurrency and cfg.concurrency_multiturn))
    max_ctx = cfg.max_model_len
    if needs_ctx:
        max_ctx = max_ctx or get_model_context(args.endpoint, args.model,
                                                api_key=api_key)
        if max_ctx:
            print(f"model max context: {max_ctx} tokens"
                  f"{'' if cfg.max_model_len else ' (auto-detected from /v1/models)'}")
        else:
            print("model max context: unknown — will skip any depth the server rejects "
                  "(pass --max-model-len to skip up front)")
    results["env"]["max_model_len"] = max_ctx

    # Settle the destination here, before the measuring starts. Every check that
    # can abort a run without measuring anything — phases, corpus — is already
    # behind us, so a run that dies in validation still leaves no empty
    # directory. Allocating *after* the sweeps instead cost two things: an
    # unwritable $BETTERBENCH_HOME or a full disk was discovered only once the
    # measurement was done and no longer recoverable, and the directory's
    # timestamp recorded when a run finished rather than when it started.
    out = _resolve_out(args.out, args.model, args.name, "results.json")
    print(f"output: {out}")

    # Pre-flight liveness: /models first, origin /health as fallback, so a
    # server behind a gateway that 401s /models is not declared dead. A miss
    # is a warning, never a hard stop — the measured request is the truth.
    probe = probe_endpoint(args.endpoint, api_key=api_key)
    if not probe["alive"]:
        print(f"warning: pre-flight found no 200 on /models ({probe['models']}) "
              f"or /health ({probe['health']}) — continuing anyway")

    # Nothing of ours on the wire from here on: the next request timed is the
    # one being measured.
    update.settle()

    if cfg.run_single_stream:
        results["single_stream"] = asyncio.run(
            single_stream(args.endpoint, args.model, corpus, cfg, api_key=api_key))
    if cfg.run_prefill:
        results["prefill"] = asyncio.run(
            prefill_sweep(args.endpoint, args.model, cfg, max_ctx=max_ctx,
                          api_key=api_key))
    if cfg.run_concurrency:
        results["concurrency"] = asyncio.run(
            concurrency_sweep(args.endpoint, args.model, corpus, cfg,
                              max_ctx=max_ctx, api_key=api_key))
    # Last: unlike the nonce'd phases, this one deliberately warms the server's
    # prefix cache, and it must not leave that warmth on anyone else's numbers.
    if cfg.run_cache:
        results["cache"] = asyncio.run(
            cache_sweep(args.endpoint, args.model, cfg, max_ctx=max_ctx,
                        api_key=api_key))

    # Persist which percentiles are under-sampled, so the report's footnote is
    # a recorded fact rather than a claim recomputed at render time.
    results["sample_gate"] = sample_gate(results)
    # Measurement provenance: what was timed and what the numbers compare to.
    results["measurement"] = build_measurement(results)
    # Additive compatibility view for cross-tool fixture comparisons.  The
    # schema version and all native BetterBench fields remain unchanged.
    results["compat"] = build_compat(results)
    for issue in validate_results(results):
        print(f"warning: schema — {issue}")

    _atomic_write(out, json.dumps(results, indent=2))
    print(f"\nwrote {out}")
    print(render_markdown(results))
    _emit_html(results, str(out), args.html_out, args.no_html)


def cmd_report(args):
    results = json.loads(Path(args.results).read_text())
    if args.html:
        path = _html_path(args.results, args.out)
        _atomic_write(path, render_html(results))
        print(f"wrote {path}")
        print(f"    file://{path.resolve()}")
        return
    md = render_markdown(results)
    if args.out:
        _atomic_write(args.out, md)
        print(f"wrote {args.out}")
    else:
        print(md)


def cmd_ab(args):
    key_a = _api_key(args.api_key_a)
    key_b = _api_key(args.api_key_b)
    cfg = _load(args.config, {
        "greedy": True if not args.sampled else None,   # A/B defaults to greedy
        "reasoning_effort": args.reasoning_effort,
        "target_mde_pct": args.mde, "ab_max_pairs": args.max_pairs, "seed": args.seed,
        "unique_nonce": args.unique_nonce,
        "chat_template_kwargs": args.chat_template_kwargs,
    })
    corpus = order_corpus(load_corpus(args.corpus, args.categories), cfg.category_order)
    # An A/B result that doesn't record which box, which GPU or which day it ran
    # is not archivable — and A/B is this tool's headline claim. Built before the
    # sweep rather than after it, so `env.timestamp` is when the comparison
    # started, which is what `run` already records.
    env = fingerprint(args.endpoint_a, args.model,
                      {"categories": list(corpus.keys()),
                       "endpoint_b": args.endpoint_b,
                       "notes": dict(args.note or [])})
    # Settle the destination before measuring — see cmd_run.
    out = _resolve_out(args.out, args.model, args.name, "ab.json")
    print(f"output: {out}")
    update.settle()                      # see cmd_run
    ab = asyncio.run(paired_ab(args.endpoint_a, args.endpoint_b, args.model, corpus,
                               cfg, api_key_a=key_a, api_key_b=key_b))
    ab = {"schema": RESULTS_SCHEMA, "betterbench_version": __version__,
          "corpus_version": CORPUS_VERSION, "config": cfg.as_dict(),
          "env": env, **ab}
    ab["env"]["fixture_order"] = list(corpus)
    ab["env"]["corpus_hash"] = corpus_content_hash(corpus)
    ab["env"]["corpus_sources"] = [f"corpus:{c}" for c in corpus]
    ab["measurement"] = build_measurement(ab)
    for issue in validate_results(ab):
        print(f"warning: schema — {issue}")
    _atomic_write(out, json.dumps(ab, indent=2))
    print(f"wrote {out}")
    print(render_ab_markdown(ab))


def cmd_compare(args):
    """Offline paired compare of two results.json (per-category decode-tps).
    Note: only valid if both were collected on the same warm box / interleaved —
    for a rigorous comparison use `ab`."""
    if len(args.results) == 0:
        from . import session
        session.start(betterbench_home() / RUNS_SUBDIR)
        return
    if len(args.results) != 2:
        sys.exit(f"expected 2 results files — or none, for the interactive session — got {len(args.results)}")
    A = json.loads(Path(args.results[0]).read_text())
    B = json.loads(Path(args.results[1]).read_text())
    print("# BetterBench compare (offline, per-category decode t/s)\n")
    print("| category | A med | B med | Δ% | 95% CI | verdict |")
    print("|---|--:|--:|--:|---|---|")
    for cat in sorted(set(A.get("single_stream", {})) & set(B.get("single_stream", {}))):
        a = [r["decode_tps"] for r in A["single_stream"][cat] if r.get("decode_tps")]
        b = [r["decode_tps"] for r in B["single_stream"][cat] if r.get("decode_tps")]
        n = min(len(a), len(b))
        if n < 2:
            continue
        pr = paired_compare(a[:n], b[:n], cat, higher_is_better=True)
        import numpy as np
        print(f"| {cat} | {np.median(a):.1f} | {np.median(b):.1f} | {pr.pct_diff:+.2f}% | "
              f"[{pr.ci_low_pct:+.1f}%,{pr.ci_high_pct:+.1f}%] | "
              f"{'SIG' if pr.significant else 'noise'} |")
    print("\n*Cross-file compares are unpaired in time; prefer `betterbench ab` "
          "for interleaved, drift-cancelled comparisons.*")


def main(argv=None):
    p = argparse.ArgumentParser(prog="betterbench",
                                description="Real-world LLM inference benchmark.")
    p.add_argument("--version", action="version", version=f"BetterBench {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--no-update-check", action="store_true",
                        help="don't check whether a newer BetterBench has been "
                             "released (or set BETTERBENCH_NO_UPDATE_CHECK=1)")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="benchmark one endpoint", parents=[common])
    r.add_argument("--endpoint", required=True, help="OpenAI-compatible base, e.g. http://host:8080/v1")
    r.add_argument("--model", required=True)
    r.add_argument("--config"); r.add_argument("--corpus")
    r.add_argument("--categories", nargs="*")
    group = r.add_mutually_exclusive_group()
    group.add_argument("--passes", type=_positive_int, metavar="N", dest="passes",
                       help=f"measured passes per category "
                            f"(default {Config().runs_per_category}, or the config file's value)")
    # --runs is the pre-0.2.2 spelling: same dest, so old command lines keep
    # working, and SUPPRESS keeps it out of --help and the usage line.
    group.add_argument("--runs", type=_positive_int, metavar="N", dest="passes",
                       help=argparse.SUPPRESS)
    group.add_argument("--quick", action="store_true",
                       help=f"short smoke run: {QUICK_PASSES} passes per category "
                            f"after {QUICK_WARMUP} warmup — too few passes for a "
                            f"publishable number, use it to check a setup")
    r.add_argument("--warmup", type=_non_negative_int, metavar="N",
                   help=f"discarded passes per category "
                        f"(default {Config().warmup}; {QUICK_WARMUP} under --quick)")
    r.add_argument("--seed", type=int)
    r.add_argument("--greedy", action="store_true", help="temperature=0 (reproducibility)")
    nonce = r.add_mutually_exclusive_group()
    nonce.add_argument("--unique-nonce", dest="unique_nonce", action="store_true",
                       default=None,
                       help="prepend a unique nonce per request (cold prefix cache)")
    nonce.add_argument("--no-unique-nonce", dest="unique_nonce", action="store_false",
                       default=None,
                       help="keep the exact prompt text without a nonce (e.g. shared reference fixture)")
    r.add_argument("--chat-template-kwargs", type=_json_object, metavar="JSON",
                   help='JSON object merged into the request body as chat_template_kwargs, e.g. \'{"enable_thinking": false}\' (overrides config file)')
    # Phase selection. Naming any phase runs only the phases named, so
    # `--prefill` is the whole command for "just re-measure prompt processing".
    phase = r.add_argument_group(
        "phase selection",
        "By default the decode, prefill and concurrency phases run. Name one "
        "or more to run only those, or pass --with-cache to include the "
        "opt-in prefix-cache sweep alongside the defaults.")
    phase.add_argument("--decode", dest="only", action="append_const", const="decode",
                       help="single-stream (batch = 1) decode only")
    phase.add_argument("--prefill", dest="only", action="append_const", const="prefill",
                       help="prompt-processing (prefill) depth sweep only "
                            "(needs no corpus)")
    phase.add_argument("--concurrency", dest="only", action="append_const",
                       const="concurrency", help="concurrency sweep only")
    phase.add_argument("--cache", dest="only", action="append_const",
                       const="cache", help="multi-turn prefix-cache sweep only "
                       "(needs no corpus; runs the phases named, cache last)")
    r.add_argument("--with-cache", action="store_true",
                   help="also run the multi-turn prefix-cache sweep (runs last)")
    r.add_argument("--no-concurrency", action="store_true", help="skip the concurrency sweep")
    r.add_argument("--no-prefill", action="store_true", help="skip the prompt-processing sweep")
    r.add_argument("--cache-sessions", type=_positive_int, metavar="N",
                   help=f"conversations in the prefix-cache sweep "
                        f"(default {Config().cache_sessions})")
    r.add_argument("--cache-turns", type=_positive_int, metavar="N",
                   help=f"turns per conversation, the cold seed included "
                        f"(default {Config().cache_turns})")
    r.add_argument("--cache-seed-tokens", type=_positive_int, metavar="N",
                   help=f"context the follow-ups replay every turn, in tokens "
                        f"(default {Config().cache_seed_tokens})")
    r.add_argument("--cache-reply-tokens", type=_positive_int, metavar="N",
                   help=f"max_tokens per assistant turn (default {Config().cache_reply_max_tokens}; "
                        f"~512 models agent-length replies instead of quick acks)")
    r.add_argument("--concurrency-multiturn", action="store_true",
                   help="run the concurrency sweep as simultaneous multi-turn "
                        "conversations — one session per level slot — instead "
                        "of single-shot requests")
    r.add_argument("--max-model-len", type=int,
                   help="model context window in tokens; overrides auto-detection. "
                        "Prefill depths that don't fit are skipped instead of erroring.")
    r.add_argument("--prefill-cacheable", action="store_true",
                   help="deliberately send the byte-identical prefill prompt every "
                        "pass, to measure a warm prefix cache. By default each "
                        "prefill pass carries a fresh nonce (even with "
                        "--no-unique-nonce, which only affects the decode corpus).")
    r.add_argument("--api-key", default=None,
                   help="sent as 'Authorization: Bearer KEY' to the endpoint "
                        "(or $BETTERBENCH_API_KEY); used on the wire only, "
                        "never recorded in results.json")
    r.add_argument("--name", default=None,
                   help="label for the default run directory, after the timestamp "
                        "(default: the model name)")
    r.add_argument("--note", action="append", type=_kv, metavar="KEY=VALUE",
                   help='free-form metadata recorded in results.json, e.g. --note image=v0.9.3 --note quant=mxfp4 --note tp=2. Repeatable. These are the details that decide whether two results are comparable at all, and there was no way to record them.')
    r.add_argument("--out", default=None,
                   help="explicit output path; default: a versioned directory "
                        "under $BETTERBENCH_HOME (default ~/.betterbench)/runs/ — "
                        "results.json plus the HTML report, nothing in the cwd")
    r.add_argument("--no-html", action="store_true",
                   help="skip the standalone HTML report (written beside --out by default)")
    r.add_argument("--html-out", help="path for the HTML report (default: --out with .html)")
    r.set_defaults(func=cmd_run)

    rep = sub.add_parser("report", help="render a results.json as markdown", parents=[common])
    rep.add_argument("results"); rep.add_argument("--out")
    rep.add_argument("--html", action="store_true",
                     help="render the standalone HTML report instead of markdown")
    rep.set_defaults(func=cmd_report)

    ab = sub.add_parser("ab", help="interleaved paired A/B between two endpoints", parents=[common])
    ab.add_argument("--endpoint-a", required=True); ab.add_argument("--endpoint-b", required=True)
    ab.add_argument("--model", required=True)
    ab.add_argument("--config"); ab.add_argument("--corpus"); ab.add_argument("--categories", nargs="*")
    ab.add_argument("--mde", type=float, default=1.0, help="target minimum detectable effect %%")
    ab.add_argument("--max-pairs", type=int, default=200)
    ab.add_argument("--seed", type=int)
    ab.add_argument("--sampled", action="store_true", help="keep sampling (default greedy)")
    ab_nonce = ab.add_mutually_exclusive_group()
    ab_nonce.add_argument("--unique-nonce", dest="unique_nonce", action="store_true",
                          default=None,
                          help="prepend a unique nonce per request (cold prefix cache)")
    ab_nonce.add_argument("--no-unique-nonce", dest="unique_nonce", action="store_false",
                          default=None,
                          help="keep the exact prompt text without a nonce (e.g. shared reference fixture)")
    ab.add_argument("--chat-template-kwargs", type=_json_object, metavar="JSON",
                    help='JSON object merged into the request body as chat_template_kwargs (overrides config file)')
    ab.add_argument("--api-key-a", default=None,
                    help="'Authorization: Bearer KEY' for endpoint A "
                         "(or $BETTERBENCH_API_KEY)")
    ab.add_argument("--api-key-b", default=None,
                    help="'Authorization: Bearer KEY' for endpoint B "
                         "(or $BETTERBENCH_API_KEY)")
    ab.add_argument("--name", default=None,
                    help="label for the default run directory, after the timestamp")
    ab.add_argument("--note", action="append", type=_kv, metavar="KEY=VALUE",
                    help="free-form metadata recorded in the A/B JSON (repeatable)")
    ab.add_argument("--out", default=None,
                    help="explicit output path; default: a versioned directory "
                         "under $BETTERBENCH_HOME (default ~/.betterbench)/runs/ "
                         "(ab.json)")
    ab.set_defaults(func=cmd_ab)

    for command in (r, ab):
        command.add_argument("--reasoning-effort", choices=REASONING_EFFORTS,
                             help="request a reasoning effort for every chat completion "
                                  "(uses the server default unless set here or in --config)")

    cmp = sub.add_parser("compare", help="offline compare two results.json", parents=[common])
    cmp.add_argument("results", nargs="*", metavar="RESULT_JSON",
                    help="two results.json to compare in the terminal; with "
                         "none, opens the interactive compare session in a browser")
    cmp.set_defaults(func=cmd_compare)

    args = p.parse_args(argv)
    # Started before the work, reported after it: on a run that takes hours the
    # answer is long since in, and a notice at the end is the one the user is
    # still looking at.
    update.start(disabled=args.no_update_check)
    # Only an explicit --out pre-creates its directory; the default run
    # directories are created at write time (a run that dies in validation
    # leaves nothing), and report/compare without --out write nothing
    # (a stray `results/x/` in the cwd used to be created for them).
    if getattr(args, "out", None):
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    args.func(args)
    notice = update.notice()
    if notice:
        print(notice)


if __name__ == "__main__":
    main()
