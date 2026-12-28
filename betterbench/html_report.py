"""Turn a results.json into a standalone, self-contained HTML report.

No template engine and no network assets: the output is one file that opens
offline and carries its own CSS, JS and data. Charts are hand-built SVG; the
tables are rendered server-side so the report still reads with JS disabled.

The numbers come from the same row builders the markdown report uses
(:mod:`betterbench.report`), so the two can never drift apart.
"""
from __future__ import annotations

import html
import json
import math
import statistics
from datetime import datetime

from . import __version__
from .report import (cache_hits_by_phase, prefill_hot_note,
                     temperature_overrides,
                     DEFAULT_PHASES, PHASE_SECTIONS, cache_hits, cache_rows,
                     combined_score, concurrency_rows, has_reasoning_evidence,
                     phases_present, prefill_cache_state, prefill_rows,
                     provenance_warnings, reasoning_rows, report_is_batched,
                     sample_gate,
                     single_rows, truncation_summary)


def _num(x):
    """JSON-safe float: NaN/inf/None all become None."""
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _esc(x) -> str:
    return html.escape(str(x), quote=True)


def _fmt(x, d=1, unit="", dash="—"):
    v = _num(x)
    return dash if v is None else f"{v:,.{d}f}{unit}"


def _gate(x, ok, d=1, unit=""):
    """A percentile cell, daggered when it rests on too few samples."""
    txt = _fmt(x, d, unit)
    if ok or txt == "—":
        return txt
    return (txt + '<span class="thin" title="under-sampled percentile — see the '
                  'note below the tables">†</span>')


def _chip(text, swatch=None):
    dot = f'<span class="swatch" style="background:{swatch}"></span>' if swatch else ""
    return f'<span class="chip">{dot}{text}</span>'


def _pretty_ts(raw: str) -> str:
    try:
        return datetime.fromisoformat(raw).strftime("%d %b %Y · %H:%M")
    except (ValueError, TypeError):
        return _esc(raw or "")


# --------------------------------------------------------------------------- #
# Page sections
# --------------------------------------------------------------------------- #
def _header(results, cfg, env, data=None) -> str:
    sampling = "greedy" if cfg.get("greedy") else f"temp {cfg.get('temperature')}"
    if "unique_nonce" not in cfg:
        cache = "corpus prefix cache: unproven (legacy envelope, no field)"
    elif cfg.get("unique_nonce"):
        cache = "corpus prefix cache: cold (nonce)"
    else:
        cache = "corpus prefix cache: warm"
    chips = [
        _chip(f'<code>{_esc(env.get("endpoint", "?"))}</code>'),
        _chip(f'corpus v{_esc(results.get("corpus_version", "?"))}'),
        _chip(_esc(cache)),
    ]
    if results.get("prefill"):
        state = prefill_cache_state(cfg)
        pre = {"warm": "prefill: warm (deliberately cacheable)",
               "cold": "prefill: intended cold (fresh nonce per pass)",
               "legacy": "prefill: legacy (warmth not provable)"}[state]
        chips.append(_chip(_esc(pre)))
    if cfg.get("greedy") or cfg.get("temperature") is not None:
        chips.insert(2, _chip(_esc(sampling)))
    _overrides = temperature_overrides(results, cfg)
    if _overrides:
        chips.append(_chip("per-prompt temperature overrides: " +
                           ", ".join(str(x) for x in _overrides)))
    if cfg.get("reasoning_effort") is not None:
        chips.insert(-1, _chip(f"requested reasoning effort: {_esc(cfg['reasoning_effort'])}"))
    _hits = cache_hits_by_phase(results)
    _warm_exp = _hits.get("prefill", 0) if (
        prefill_cache_state(cfg) == "warm" and results.get("prefill")) else 0
    _unexpected = sum(_hits.values()) - _warm_exp
    if _warm_exp:
        chips.append(_chip(f"{_warm_exp} prefill from prefix cache "
                           f"(expected with --prefill-cacheable)"))
    if _unexpected:
        chips.append(_chip(f"\u26a0\ufe0f {_unexpected} from server prefix cache \u2014 not cold",
                           "var(--s2)"))
    if results.get("single_stream") and cfg.get("runs_per_category") is not None:
        chips.insert(2, _chip(f'{_esc(cfg.get("runs_per_category"))} passes/cat'))
    phases = phases_present(results)
    if tuple(phases) != DEFAULT_PHASES:
        chips.append(_chip(f'phases: {_esc(", ".join(phases) or "none")}'))
    if cfg.get("concurrency_multiturn"):
        chips.append(_chip("multiturn concurrency"))
    ctx = env.get("max_model_len")
    if ctx:
        chips.append(_chip(f"{int(ctx):,} tok context"))
    for k, v in (env.get("notes") or {}).items():
        chips.append(_chip(f"{_esc(k)}: {_esc(v)}", "var(--s2)"))
    timestamp = _pretty_ts(env.get("timestamp"))
    date = f'<span class="date">{timestamp}</span>' if timestamp else ""
    return f"""  <header>
      <div class="identity">
        <div class="brand">
          <svg viewBox="0 0 32 24" aria-hidden="true"><path d="M0 21 4 11H10L6 21ZM9 21 15 6H21L15 21ZM18 21 26 1H32L24 21Z"/></svg>
          BetterBench <small>v{_esc(results.get("betterbench_version") or __version__)}</small>
        </div>
        <div class="origin"><span>Run from · {_esc(env.get("host") or "Unknown")}</span>{date}</div>
        <button hidden id="theme" type="button" aria-label="Switch to light mode">
          <svg aria-hidden="true" viewBox="0 0 24 24">
            <g class="sun"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/></g>
            <path class="moon" d="M21 13A9 9 0 0 1 11 3a9 9 0 1 0 10 10Z"/>
          </svg>
        </button>
      </div>
      <h1>{_esc(env.get("model", "Benchmark run"))}</h1>
    <div class="runbar">{"".join(chips)}</div>
    {_finding(data) if data else ""}
  </header>"""


def _finding(data) -> str:
    """Describe measured medians and aggregate throughput, including partial runs."""
    rates = [(v, label) for v, label in zip(data["decode"], data["cats"]) if v is not None]
    sentences = []
    if len(rates) > 1:
        high, label = max(rates)
        if sum(v == high for v, _ in rates) == 1:
            sentences.append(f"<strong>{_esc(label.capitalize())}</strong> had the fastest "
                             f"median decode rate at <strong>{_fmt(high)} tok/s</strong>.")
    conc = data["conc"]
    levels = [(v, level) for v, level in zip(conc["agg"], conc["levels"]) if v is not None]
    if len(levels) > 1:
        peak, level = max(levels)
        if conc.get("multiturn"):
            who = "multi-turn session" if level == 1 else "multi-turn sessions"
        else:
            who = "request" if level == 1 else "requests"
        sentences.append(f"Total throughput peaked at <strong>{_fmt(peak)} tok/s</strong> "
                         f"with <strong>{_esc(level)}</strong> concurrent {who}.")
    return f'<p class="finding">{" ".join(sentences)}</p>' if sentences else ""


def _profile(labels, values, unit):
    """A zero-based miniature of the measurements behind one headline."""
    if not 2 <= len(values) <= 16 or None in values or max(values) <= 0 or min(values) < 0:
        return ""
    title = ", ".join(f"{label}: {_fmt(v)} {unit}" for label, v in zip(labels, values))
    step = 48 / len(values)
    bars = []
    for i, value in enumerate(values):
        height = value / max(values) * 24
        bars.append(f'<rect x="{i * step:.2f}" y="{24-height:.2f}" width="{step * .7:.2f}" '
                    f'height="{height:.2f}" rx="1" opacity="{.45 + height / 44:.2f}"/>')
    return (f'<svg class="profile" role="img" viewBox="0 0 48 24">'
            f'<title>{_esc(title)}</title>{"".join(bars)}</svg>')


def _tile(label, value, unit, sub, labels, values):
    cls = "tile latency" if unit == "ms" else "tile"
    return f"""      <div class="{cls}">
        <span class="label">{_esc(label)}</span>
        <div class="reading">
          <span class="val">{value} <small>{unit}</small></span>
          {_profile(labels, values, unit)}
        </div>
        <span class="sub">{_esc(sub)}</span>
      </div>"""


def _tiles(comb, conc, data) -> str:
    t = []
    if comb:
        cats = data["cats"]
        t.append(_tile("Combined decode", _fmt(comb["decode"]), "tok/s",
                       "Weighted across categories", cats, data["decode"]))
        if data["batched"]:
            t.append(_tile("Combined update p99", _fmt(comb["update_p99"]), "ms",
                           "Gap between stream updates", cats, data["updP99"]))
        else:
            t.append(_tile("Combined ITL 1% low", _fmt(comb["itl_low1"]), "tok/s",
                           "Slowest 1% of tokens", cats, data["itlLow"]))
        t.append(_tile("Combined TTFT p50", _fmt(comb["ttft_p50"], 0), "ms",
                       "First token, single stream", cats, data["ttft50"]))
    if conc:
        top = conc[-1]
        if data["conc"].get("multiturn"):
            sub = (f"{top['ok']} of {top['requests']} turns across "
                   f"{top['level']} simultaneous sessions succeeded")
        else:
            sub = f"{top['ok']} of {top['requests']} requests succeeded"
        t.append(_tile(f"Total at {top['level']} concurrent", _fmt(top["aggregate_tps"]), "tok/s",
                       sub,
                       [f"Concurrency {n}" for n in data["conc"]["levels"]], data["conc"]["agg"]))
    pre = data["pre"]
    if pre["depths"]:
        t.append(_tile(f"Prefill at {pre['depths'][-1]:,} tokens", _fmt(pre["med"][-1], 0),
                       "tok/s", "Median prompt processing",
                       [f"{d:,} tokens" for d in pre["depths"]], pre["med"]))
    if not t:
        return ""
    return f'  <section class="tiles">\n{chr(10).join(t)}\n  </section>'


_KEYS = {
    "swatch": '<span class="swatch" style="background:{c}"></span>',
    "line": '<span class="key-line" style="background:{c}"></span>',
    "tick": '<span class="key-tick" style="background:{c}"></span>',
    "range": ('<svg class="key-range" viewBox="0 0 22 10" width="22" height="10" '
              'aria-hidden="true"><line x1="2" x2="20" y1="5" y2="5"/>'
              '<circle cx="3" cy="5" r="2"/><circle cx="9" cy="5" r="2"/>'
              '<circle cx="12" cy="5" r="2"/><circle cx="19" cy="5" r="2"/></svg>'),
}


def _figure(fid, title, desc, legend=(), note="", wide=False, pair=False) -> str:
    """A chart card. `legend` items are ``(name, color)`` or
    ``(name, color, kind)`` with kind one of swatch / line / tick / range."""
    # Every card emits all four rows (caption, legend, plot, note), empty or not,
    # so side-by-side cards can share a subgrid and line up row for row.
    leg = '<div class="legend"></div>'
    if legend:
        items = "".join(
            f'<span>{_KEYS[(it[2] if len(it) > 2 else "swatch")].format(c=it[1])}'
            f'{_esc(it[0])}</span>'
            for it in legend)
        leg = f'<div class="legend">{items}</div>'
    nt = f'<p class="note">{note}</p>' if note else '<p class="note"></p>'
    classes = (["wide"] if wide else []) + (["pair"] if pair else [])
    cls = f' class="{" ".join(classes)}"' if classes else ""
    return f"""  <figure{cls}>
    <figcaption>
      <span class="t">{_esc(title)}</span>
      <span class="d">{desc}</span>
    </figcaption>
    {leg}
    <div class="chartbox" id="{fid}"></div>
    {nt}
  </figure>"""


def _clean(vals) -> list[float]:
    return sorted(v for v in (_num(x) for x in (vals or [])) if v is not None)


def _domain(groups) -> tuple[float, float] | None:
    """Shared min/max across every row of a table, so its spreads compare."""
    flat = [v for g in groups for v in _clean(g)]
    if not flat:
        return None
    lo, hi = min(flat), max(flat)
    pad = (hi - lo) * 0.04 or abs(hi) * 0.05 or 1.0
    return lo - pad, hi + pad


_SINGULAR = {"passes": "pass", "requests": "request", "samples": "sample"}


def _spread(vals, dom, d=1, unit="t/s", what="passes") -> str:
    """A tiny server-side range strip: every observation as a dot on a
    min→max track, the IQR as a pill once there are enough to have one, and a
    tick at the median. Rendered here, not in JS, so it reads without script."""
    vs = _clean(vals)
    if not vs or dom is None:
        return "—"
    W, H, P = 96, 14, 3
    lo, hi = dom
    span = (hi - lo) or 1.0

    def x(v):
        return P + (W - 2 * P) * (v - lo) / span

    n = len(vs)
    med = statistics.median(vs)
    parts = []
    if n > 1:
        parts.append(f'<line class="sp-track" x1="{x(vs[0]):.1f}" x2="{x(vs[-1]):.1f}" '
                     f'y1="7" y2="7"/>')
    if n >= 4:
        q1, _, q3 = statistics.quantiles(vs, n=4, method="inclusive")
        parts.append(f'<rect class="sp-iqr" x="{x(q1):.1f}" y="4" '
                     f'width="{max(2.0, x(q3) - x(q1)):.1f}" height="6" rx="3"/>')
    parts += [f'<circle class="sp-dot" cx="{x(v):.1f}" cy="7" r="1.9"/>' for v in vs]
    parts.append(f'<line class="sp-med" x1="{x(med):.1f}" x2="{x(med):.1f}" y1="1.5" y2="12.5"/>')
    noun = what if n != 1 else _SINGULAR.get(what, what)
    label = (f"{n} {noun}: min {_fmt(vs[0], d)}, "
             f"median {_fmt(med, d)}, max {_fmt(vs[-1], d)} {unit}").strip()
    return (f'<svg class="spark" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
            f'role="img" aria-label="{_esc(label)}"><title>{_esc(label)}</title>'
            f'{"".join(parts)}</svg>')


def _table(caption, headers, body_rows) -> str:
    head = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    body = "\n".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
                     for r in body_rows)
    return f"""      <table>
        <caption>{_esc(caption)}</caption>
        <thead><tr>{head}</tr></thead>
        <tbody>
{body}
        </tbody>
      </table>"""


def _reasoning_table(rrows) -> list[str]:
    if not has_reasoning_evidence(rrows):
        return []
    body = []
    for r in rrows:
        share = (f"{r['reasoning_share']*100:.0f}%"
                 if r["reasoning_share"] is not None else "—")
        body.append([_esc(r["category"].replace("_", " ")),
                     f"{r['known']}/{r['runs']}", share, _fmt(r["ttfa_p50"]),
                     f"{r['never_answered']}/{r['runs']}"])
    _exact = sum(r.get("exact_n", 0) for r in rrows)
    _known = sum(r["known"] for r in rrows)
    _share_label = ("reasoning share (exact)" if _exact and _exact >= _known
                    else "reasoning share (est)")
    return [_table("Reasoning / answer split · TTFA is time to the first answer token",
                   ["category", "runs w/ split", _share_label,
                    "TTFA p50 (ms)", "never reached answer"], body)]


def _tables(rows, conc, pre, env, batched=False, rrows=(), passes=None,
            mt=(), cache_meta=None, cfg=None) -> list | str:
    cfg = cfg or {}
    passes = passes or {}
    dpass = passes.get("decode") or [[] for _ in rows]
    cpass = passes.get("conc") or [[] for _ in conc]
    ppass = passes.get("pre") or [[] for _ in pre]
    ddom, cdom, pdom = _domain(dpass), _domain(cpass), _domain(ppass)
    out = []
    if rows and batched:
        out.append(_table(
            "Single-stream, batch = 1 · several tokens per stream update",
            ["category", "passes", "TTFT p50", "TTFT p99",
             "update p50 (ms)", "update p99 (ms)", "tok/update", "decode med",
             "decode weighted", "spread", "±IQR", "CV"],
            [[_esc(r["category"].replace("_", " ")), r["runs"], _fmt(r["ttft_p50"]),
              _gate(r["ttft_p99"], r["ttft_p99_ok"]),
              _fmt(r["update_p50"]), _gate(r["update_p99"], r["tail_ok"]),
              _fmt(r["tok_per_update"], 2),
              _fmt(r["decode_med"]), _fmt(r["decode_weighted"]),
              _spread(dp, ddom), _fmt(r["decode_iqr"]),
              _fmt((r["decode_cv"] or 0) * 100, 1, "%")]
             for r, dp in zip(rows, dpass)]))
        out.append("<p><em>decode weighted = token-weighted decode, "
                   "Σ(tokens−1)/Σ(decode wall) over runs with a decode wall and "
                   "&gt;1 token (same definition as per-run decode).</em></p>")
    elif rows:
        out.append(_table(
            "Single-stream, batch = 1",
            ["category", "passes", "TTFT p50", "TTFT p99",
             "ITL 1% low", "ITL med", "ITL 99% high", "decode med",
             "decode weighted", "spread", "±IQR", "CV"],
            [[_esc(r["category"].replace("_", " ")), r["runs"], _fmt(r["ttft_p50"]),
              _gate(r["ttft_p99"], r["ttft_p99_ok"]),
              _gate(r["itl_low1"], r["tail_ok"]), _fmt(r["itl_med"]),
              _gate(r["itl_high99"], r["tail_ok"]), _fmt(r["decode_med"]),
              _fmt(r["decode_weighted"]), _spread(dp, ddom), _fmt(r["decode_iqr"]),
              _fmt((r["decode_cv"] or 0) * 100, 1, "%")]
             for r, dp in zip(rows, dpass)]))
        out.append("<p><em>decode weighted = token-weighted decode, "
                   "Σ(tokens−1)/Σ(decode wall) over runs with a decode wall and "
                   "&gt;1 token (same definition as per-run decode).</em></p>")
    if conc:
        if any(c["multiturn"] for c in conc):
            # Multiturn mode: level counts simultaneous sessions, req counts
            # their turns, and TTFT describes replay turns only — the cold
            # seed turn is its own column (it queues behind other seeds).
            out.append(_table(
                "Concurrency sweep · multiturn sessions (TTFT = replay turns)",
                ["level", "ok/req", "end-to-end t/s", "decode t/s (weighted)",
                 "cache hit (med)", "replay TTFT p50", "replay TTFT p99",
                 "seed TTFT p50", "replay hit med", "per-req decode med", "per-req spread"],
                [[c["level"], f"{c['ok']}/{c['requests']}", _fmt(c["end_to_end_tps"]),
                  _fmt(c["aggregate_decode_tps"]),
                  f"{c['cached_share_med']*100:.0f}%" if c.get("cached_share_med") is not None else "—",
                  _fmt(c["ttft_p50"]), _gate(c["ttft_p99"], c["ttft_p99_ok"]),
                  _fmt(c["seed_ttft_p50"]),
                  f"{c['replay_hit_med'] * 100:.0f}%" if c["replay_hit_med"] is not None else "—",
                  _fmt(c["decode_med"]), _spread(cp, cdom, what="requests")]
                 for c, cp in zip(conc, cpass)]))
            out.append("<p><em>decode t/s (weighted) = token-weighted decode, "
                       "Σ(tokens−1)/Σ(decode wall) over eligible runs; end-to-end "
                       "t/s divides all completed tokens by the level wall time.</em></p>")
        else:
            out.append(_table(
                "Concurrency sweep",
                ["level", "ok/req", "end-to-end t/s", "decode t/s (weighted)",
                 "cache hit (med)", "TTFT p50", "TTFT p99", "per-req decode med",
                 "per-req spread"],
                [[c["level"], f"{c['ok']}/{c['requests']}", _fmt(c["end_to_end_tps"]),
                  _fmt(c["aggregate_decode_tps"]),
                  f"{c['cached_share_med']*100:.0f}%" if c.get("cached_share_med") is not None else "—",
                  _fmt(c["ttft_p50"]), _gate(c["ttft_p99"], c["ttft_p99_ok"]),
                  _fmt(c["decode_med"]), _spread(cp, cdom, what="requests")]
                 for c, cp in zip(conc, cpass)]))
            out.append("<p><em>decode t/s (weighted) = token-weighted decode, "
                       "Σ(tokens−1)/Σ(decode wall) over eligible runs; end-to-end "
                       "t/s divides all completed tokens by the level wall time.</em></p>")
    out += _reasoning_table(rrows)
    if pre:
        body = []
        for d, pp in zip(pre, ppass):
            if d["skipped"]:
                body.append([f"{int(d['target_depth']):,}", "—", "—", "—", "<em>skipped</em>",
                             "—", "—", "—"])
            else:
                share = d.get("cached_share_med")
                body.append([f"{int(d['target_depth']):,}", _fmt(d["prompt_tokens_med"], 0),
                             _fmt(d["ttft_p50"]),
                             _gate(d["pp_low1"], d["pp_tail_ok"]), _fmt(d["pp_med"]),
                             _gate(d["pp_p99"], d["pp_tail_ok"]),
                             _spread(pp, pdom, 0, what="samples"),
                             f"{share * 100:.0f}%" if share is not None else "—"])
        pre_title = {"warm": "Prefill sweep · warm (deliberately cacheable)",
                     "legacy": "Prefill sweep · legacy (warmth not provable)",
                     "cold": "Prefill sweep · intended cold (fresh nonce per pass)"}[prefill_cache_state(cfg)]
        _hot = [d for d in pre if not d.get("skipped")
                and d.get("cached_share_med") is not None
                and d["cached_share_med"] >= 0.5 and d.get("cacheable") is not True]
        out.append(_table(
            pre_title,
            ["target depth", "prompt tok med", "TTFT p50", "PP 1% low", "PP median", "PP 99% high",
             "spread", "prefix-cache hit (med)"],
            body))
        if _hot:
            depths = ", ".join(f"~{int(d['target_depth']):,}" for d in _hot)
            nonce_txt = prefill_hot_note(cfg)
            out.append(f"<p><strong>⚠️ At {depths} tokens the server reported ≥50% of "
                       f"prompt tokens as prefix-cache hits: those rows measure cache "
                       f"reuse, not prompt processing.</strong> {_esc(nonce_txt)}</p>")
    if mt:
        reported = any(r["reported"] for r in mt)
        body = []
        for r in mt:
            body.append([r["turn"], r["n"], _fmt(r["prompt_med"], 0),
                         _fmt(r["cached_med"], 0) if reported else "—",
                         f"{r['hit_med'] * 100:.0f}%" if reported and r["hit_med"] is not None else "—",
                         _fmt(r["ttft_p50"]), _fmt(r["noncached_med"])])
        caption = ("Multi-turn prefix cache · history replayed every turn")
        if not reported:
            caption += " · server does not report cached tokens; read TTFT growth"
        out.append(_table(caption,
                          ["turn", "sessions", "prompt tok med", "cached tok med",
                           "hit", "TTFT p50", "noncached PP t/s"],
                          body))
    elif cache_meta:
        why = cache_meta.get("skipped") or next(
            (s["stopped"] for s in cache_meta.get("sessions") or []
             if s.get("stopped")), "no turns completed")
        out.append(_table(
            f"Multi-turn prefix cache · skipped ({why})",
            ["turn", "sessions", "prompt tok med", "cached tok med",
             "hit", "TTFT p50", "noncached PP t/s"],
            [["1", "0", "—", "—", "<em>skipped</em>", "—", "—"]]))
    if not out:
        return ""
    return f"""  <details open>
    <summary>Full numbers</summary>
    <div class="tscroll">
{chr(10).join(out)}
    </div>
  </details>"""


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def render_sections(results: dict) -> dict:
    """Every section of the page, plus the chart data dict.

    `render_html` is exactly `render_document(render_sections(results))`; the
    compare session composes the individual sections rather than the page.
    """
    cfg = results.get("config", {}) or {}
    env = results.get("env", {}) or {}
    rows = single_rows(results)
    conc = concurrency_rows(results)
    pre = prefill_rows(results)
    mtrows = cache_rows(results)
    comb = combined_score(results, rows)
    batched = report_is_batched(rows)
    rrows = reasoning_rows(results)

    live_pre = [p for p in pre if not p["skipped"]]
    skipped = [int(p["target_depth"]) for p in pre if p["skipped"]]

    # The raw observations behind each summary row, for the range strips. Row
    # builders iterate these same sections in the same order, so zip is safe.
    passes = {
        "decode": [[r.get("decode_tps") for r in recs
                    if r.get("ok") and r.get("decode_tps")]
                   for recs in (results.get("single_stream") or {}).values()],
        "conc": [s.get("decode_tps") or [] for s in results.get("concurrency") or []],
        "pre": [[] if d.get("skipped") else (d.get("pp_tps") or [])
                for d in results.get("prefill") or []],
    }
    live_pp = [pp for pp, p in zip(passes["pre"], pre) if not p["skipped"]]

    data = {
        "cats": [r["category"].replace("_", " ") for r in rows],
        "runs": [r["runs"] for r in rows],
        "decode": [_num(r["decode_med"]) for r in rows],
        "decodeIqr": [_num(r["decode_iqr"]) for r in rows],
        "decodePasses": [_clean(p) for p in passes["decode"]],
        "cv": [_num((r["decode_cv"] or 0) * 100) for r in rows],
        "itlLow": [_num(r["itl_low1"]) for r in rows],
        "itlMed": [_num(r["itl_med"]) for r in rows],
        "itlHigh": [_num(r["itl_high99"]) for r in rows],
        "batched": batched,
        "updP50": [_num(r["update_p50"]) for r in rows],
        "updP99": [_num(r["update_p99"]) for r in rows],
        "tokPerUpd": [_num(r["tok_per_update"]) for r in rows],
        "ttft50": [_num(r["ttft_p50"]) for r in rows],
        "combined": _num(comb["decode"]) if comb else None,
        "conc": {
            "levels": [c["level"] for c in conc],
            "agg": [_num(c["aggregate_tps"]) for c in conc],
            "t50": [_num(c["ttft_p50"]) for c in conc],
            "t99": [_num(c["ttft_p99"]) for c in conc],
            "per": [_num(c["decode_med"]) for c in conc],
            "ok": [c["ok"] for c in conc],
            "req": [c["requests"] for c in conc],
            "perPasses": [_clean(p) for p in passes["conc"]],
            "multiturn": any(c["multiturn"] for c in conc),
            "seed50": [_num(c["seed_ttft_p50"]) for c in conc],
            "hit": [_num(c["replay_hit_med"]) for c in conc],
        },
        "pre": {
            "depths": [int(p["target_depth"]) for p in live_pre],
            "tok": [_num(p["prompt_tokens_med"]) for p in live_pre],
            "low": [_num(p["pp_low1"]) for p in live_pre],
            "med": [_num(p["pp_med"]) for p in live_pre],
            "high": [_num(p["pp_p99"]) for p in live_pre],
            "t50": [_num(p["ttft_p50"]) for p in live_pre],
            "passes": [_clean(p) for p in live_pp],
        },
        "mt": {
            "turns": [r["turn"] for r in mtrows],
            "n": [r["n"] for r in mtrows],
            "prompt": [_num(r["prompt_med"]) for r in mtrows],
            "cached": [_num(r["cached_med"]) for r in mtrows],
            "hit": [_num(r["hit_med"]) for r in mtrows],
            "ttft50": [_num(r["ttft_p50"]) for r in mtrows],
            "ttftLo": [_num(r["ttft_lo"]) for r in mtrows],
            "ttftHi": [_num(r["ttft_hi"]) for r in mtrows],
            "noncached": [_num(r["noncached_med"]) for r in mtrows],
            "reported": any(r["reported"] for r in mtrows),
        },
    }

    figs = []
    if rows:
        figs.append(_figure(
            "cb-decode", "Decode throughput by category",
            "Median single-stream token rate. The dashed line marks the weighted score.",
            legend=[("Median", "var(--s1)"), ("Individual passes", "", "range")]))
        if batched:
            figs.append(_figure(
                "cb-itl", "Stream-update gap by category",
                "Time between batches of tokens. Lower values mean shorter pauses. "
                "Batch sizes can vary across servers.",
                legend=[("Median gap", "var(--s1)"), ("99th percentile", "var(--s2)")]))
        else:
            figs.append(_figure(
                "cb-itl", "Inter-token latency range by category",
                "Each bar spans the 1% low to the 99% high instantaneous token rate, with a "
                "tick at the median. Wide bars stutter; narrow bars feel smooth.",
                legend=[("1% low → 99% high", "var(--s1-mid)"),
                        ("median", "var(--ink)", "tick")]))
    if conc and len(data["conc"]["levels"]) > 1:
        figs.append(_figure(
            "cb-conc", "Aggregate throughput under concurrency",
            "Total token rate and median rate per request as simultaneous requests increase.",
            legend=[("Total", "var(--s1)", "line"), ("Per request", "var(--s2)", "line"),
                    ("Request range", "var(--s2-wash)")]))
        ttft_desc = ("Typical and long waits for the first token. With few requests, "
                     "p99 can reflect a single delay.")
        if data["conc"]["multiturn"]:
            ttft_desc = ("Replay-turn waits as simultaneous sessions increase; each "
                         "session's cold seed turn is excluded here (see the table). "
                         "With few turns, p99 can reflect a single delay.")
        figs.append(_figure(
            "cb-ttft", "Time to first token under concurrency",
            ttft_desc,
            legend=[("Median", "var(--s1)", "line"), ("99th percentile", "var(--s2)", "line")]))
    if len(live_pre) > 1:
        note = ""
        if skipped:
            note = ("Skipped depth" + ("s " if len(skipped) > 1 else " ")
                    + ", ".join(f"{d:,}" for d in skipped)
                    + " — deeper than the model's context window.")
        figs.append(_figure(
            "cb-prefill", "Prompt processing throughput by depth",
            "Prompt tokens divided by time to first token at each input length.",
            legend=[("median", "var(--s1)", "line"), ("1% low → 99% high", "var(--s1-band)")],
            note=note, wide=True))
    if len(mtrows) > 1 and any(r["ttft_p50"] is not None for r in mtrows):
        # TTFT (left axis) and hit rate (right axis) by turn — the one-line
        # story of a prefix cache: turn 1 pays the full prefill, later turns
        # replay it. Turn 1 is left off the TTFT line (its cold value is in
        # the note and the tooltip): plotted, it stretches the axis until
        # warm-turn variation reads as zero. The hit series keeps turn 1, so
        # the 0% -> warm jump still opens the chart. Hovering attributes the
        # drop to reuse only when the server reports cached_tokens.
        cold = mtrows[0]["ttft_p50"]
        note = (f"Turn 1 ({_fmt(cold, 0)} ms, cold) is not on the TTFT line — "
                "plotting it would flatten every warm turn against the axis.")
        if not data["mt"]["reported"]:
            note += (" This server does not report <code>cached_tokens</code>, "
                     "so the hit line is absent and reuse is inferred from TTFT.")
        stopped = [s for s in (results.get("cache") or {}).get("sessions", [])
                   if s.get("stopped")]
        if stopped:
            note += (f" {len(stopped)} conversation(s) ended early "
                     f"({stopped[0]['stopped']}).")
        cache_title = ("Time to first token and cache hit rate by turn"
                       if data["mt"]["reported"]
                       else "Time to first token by turn")
        cache_legend = [("median TTFT", "var(--s1)", "line"),
                        ("session range", "var(--s1-band)")]
        if data["mt"]["reported"]:
            cache_legend.append(("cache hit %", "var(--s2)", "line"))
        figs.append(_figure(
            "cb-cache", cache_title,
            "Turn 1 is the cold seed; every later turn replays the full "
            "history, replies included. Growing prompts whose TTFT stays "
            "flat show the prefix cache paying off.",
            legend=cache_legend,
            # Side by side with the composition stack below when both exist;
            # alone (unreported cache), keep the full row.
            note=note, wide=not data["mt"]["reported"]))
        if data["mt"]["reported"]:
            # The same turns as token composition: turn 1 is all fresh
            # prefill, later turns are reuse plus only the new tail — the
            # segment the warm TTFT actually pays for. Only meaningful when
            # the server reports cached_tokens.
            figs.append(_figure(
                "cb-cache-stack", "Prompt composition by turn",
                "Each bar is one turn's prompt, split into tokens reused "
                "from the prefix cache and tokens newly prefilled. Turn 1 "
                "is all new; the bar then grows by roughly the new segment.",
                legend=[("cached (reused)", "var(--s1-band)"),
                        ("newly prefilled", "var(--s2)")],
                pair=True))
    figures = ""
    if figs:
        figures = '  <section class="charts">\n' + "\n".join(figs) + "\n  </section>"

    return {
        "title": _esc(f'BetterBench — {env.get("model", "run")}'),
        "header": _header(results, cfg, env, data),
        "tiles": _tiles(comb, conc, data),
        "figures": figures,
        "tables": _tables(rows, conc, pre, env, batched, rrows, passes, mtrows,
                          results.get("cache") or None, cfg),
        "footer": _footer(results, env, cfg),
        "data": data,
    }


def render_document(sections: dict) -> str:
    """Fill the page shell's placeholders from a `render_sections` dict."""
    page = _TEMPLATE
    page = page.replace("__TITLE__", sections["title"])
    page = page.replace("__HEADER__", sections["header"])
    page = page.replace("__TILES__", sections["tiles"])
    page = page.replace("__FIGURES__", sections["figures"])
    page = page.replace("__TABLES__", sections["tables"])
    page = page.replace("__FOOTER__", sections["footer"])
    page = page.replace("__DATA__", json.dumps(sections["data"]))
    return page


def render_html(results: dict) -> str:
    return render_document(render_sections(results))


def _footer(results, env, cfg) -> str:
    weights = cfg.get("weights", {}) or {}
    w = ", ".join(f"{k} {v}" for k, v in weights.items())
    ch = env.get("corpus_hash")
    bits = [f"Generated by BetterBench {_esc(__version__)} from a corpus "
            f"v{_esc(results.get('corpus_version', '?'))} run."]
    if ch:
        bits.append(f"Corpus hash <code>{_esc(ch)}</code>.")
    if env.get("revision"):
        _rev = str(env["revision"])
        _rev_short = _rev[:12] + ("-dirty" if _rev.endswith("-dirty") else "")
        bits.append(f"Code revision <code>{_esc(_rev_short)}</code>.")
    m = results.get("measurement")
    if m:
        bits.append(f"Timing <code>{_esc(str(m.get('timing', '?')))}</code>, "
                    f"tokenization <code>{_esc(str(m.get('tokenization', '?')))}</code> "
                    f"— {_esc(str(m.get('comparability_caveat', '')))}")
    for warning in provenance_warnings(results):
        bits.append(f"<strong>Provenance warning:</strong> {_esc(warning)}.")
    if w:
        bits.append(f"Combined-score weights — {_esc(w)}.")
    bits.append("Results are only comparable within a corpus version.")
    trunc, tot = truncation_summary(results)
    if tot and trunc:
        bits.append(f"Stopped at <code>max_tokens</code>: {trunc}/{tot} runs "
                    f"({trunc / tot * 100:.0f}%) — on a thinking model a truncated "
                    "run measures the thinking phase, not a complete answer.")
    under = sample_gate(results)["under_sampled"]
    if under:
        bits.append(f"{len(under)} percentiles are marked † — they rest on fewer "
                    "samples than <code>n · tail ≥ 5</code> requires (a p99 needs 500 "
                    "observations), so read them as roughly the worst observed rather "
                    "than as percentiles. The full list is under <code>sample_gate</code> "
                    "in the results JSON. See METHODOLOGY.md §sample-size.")
    return "  <footer>" + " ".join(bits) + "</footer>"


# --------------------------------------------------------------------------- #
# The page shell: tokens, layout, and a small hand-rolled SVG chart core.
# Placeholders (__TITLE__ etc.) are filled by render_document.
# --------------------------------------------------------------------------- #
# The <style> and <script> block bodies are kept in PAGE_CSS / CHART_JS as
# raw strings (in a plain literal the CSS escapes \25B8/\25BE would be parsed
# as octal). _TEMPLATE is rebuilt from the pieces last, character-for-character.
_PAGE_HEAD = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
"""

PAGE_CSS = r"""  :root {
    color-scheme:light;
    --page:#f6f7f9; --surface:#fff; --surface-2:#fff;
    --ink:#16171c; --ink-2:#454957; --muted:#626775;
    --grid:#ebecf0; --axis:#c6c9d2; --border:#dadde4; --hover:#13152708;
    --s1:#d73250; --s2:#087da9; --dot:#545869; --tip-bg:#fff;
    --s1-mid:color-mix(in srgb,var(--s1) 70%,var(--surface));
    --s1-band:color-mix(in srgb,var(--s1) 17%,transparent);
    --s2-wash:color-mix(in srgb,var(--s2) 15%,transparent);
    --display:"Avenir Next","Segoe UI",system-ui,sans-serif;
    --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;
    --mono:"SFMono-Regular",Consolas,"Liberation Mono",monospace;
    --shadow:0 2px 4px #00000009;
  }
  @media screen {
    :root:not([data-theme="light"]) {
      color-scheme:dark;
      --page:#101115; --surface:#141519; --surface-2:#212329;
      --ink:#f6f6f8; --ink-2:#c5c7d0; --muted:#9b9fab;
      --grid:#292b32; --axis:#454852; --border:#31333b; --hover:#ffffff09;
      --s1:#ff586c; --s2:#3dbbea; --dot:#c9ccd5; --tip-bg:#24262d;
    }
  }
  * { box-sizing:border-box; }
  body { background:var(--page); color:var(--ink); font:14px/1.5 var(--sans);
         margin:0; padding:22px 3vw 56px; -webkit-font-smoothing:antialiased; }
  .wrap { max-width:1320px; margin:auto; display:flex; flex-direction:column; gap:14px; }
  header { overflow-wrap:anywhere; }
  .identity, .brand, .origin, .runbar {
    display:flex; align-items:center; flex-wrap:wrap; }
  .identity { gap:10px; padding-bottom:14px; border-bottom:1px solid var(--border); }
  .brand { gap:8px; font:700 18px/1.2 var(--display); letter-spacing:-.03em; }
  .brand svg { width:29px; height:23px; fill:var(--s1); }
  .brand small, .origin { font:12px/1.5 var(--mono); color:var(--muted); letter-spacing:0; }
  .origin { margin-left:auto; gap:4px 20px; }
  #theme { color:var(--ink-2); border:1px solid var(--border); border-radius:8px;
           background:var(--surface); padding:6px; cursor:pointer; margin-left:6px; }
  #theme:hover { background:var(--surface-2); color:var(--ink); }
  #theme:focus-visible { outline:2px solid var(--s2); outline-offset:3px; }
  #theme svg { display:block; width:17px; height:17px; fill:none; stroke:currentColor;
               stroke-width:1.7; stroke-linecap:round; }
  [data-theme="light"] #theme .sun, #theme .moon { display:none; }
  [data-theme="light"] #theme .moon { display:block; }
  h1 { font:700 clamp(26px,3vw,38px)/1.17 var(--sans); letter-spacing:-.03em;
       margin:19px 0 10px; text-wrap:balance; }
  .runbar { gap:5px 16px; margin-top:10px; }
  .chip { font-size:12px; color:var(--muted); display:inline-flex; align-items:center;
          gap:6px; max-width:100%; }
  .chip code { font:11.5px var(--mono); }
  .swatch { width:9px; height:9px; border-radius:2px; flex:none; }
  .finding { margin:15px 0 2px; font-size:15px; line-height:1.55; color:var(--ink-2);
             text-wrap:pretty; }
  .finding strong { color:var(--ink); font-weight:600; }
  @media (max-width:800px) {
    .origin { order:3; width:100%; font-size:11px; }
    #theme { margin-left:auto; }
    .runbar { gap:4px 12px; }
    .finding { font-size:14px; }
  }
  .thin { color:var(--muted); cursor:help; font-weight:400; padding-left:1px; }
  .tiles { display:flex; flex-wrap:wrap; gap:12px; }
  .tile { container-type:inline-size; flex:1 1 185px; min-width:0; overflow-wrap:anywhere;
          background:linear-gradient(160deg,var(--surface-2),color-mix(in srgb,var(--surface-2) 52%,var(--surface)));
          border:1px solid var(--border); border-radius:10px; padding:15px 16px;
          display:flex; flex-direction:column; gap:4px; box-shadow:var(--shadow); }
  .tile .label { color:var(--ink-2); font-size:13px; font-weight:500; }
  .reading { display:flex; align-items:center; flex-wrap:wrap; gap:4px; justify-content:space-between; }
  .tile .val { font:600 clamp(28px,2.65vw,36px)/1.2 var(--display); letter-spacing:-.03em;
               font-variant-numeric:tabular-nums; }
  .tile .val small { font:400 13px var(--sans); color:var(--muted); letter-spacing:0; }
  .tile .sub { font-size:12.5px; color:var(--muted); }
  .profile { width:46px; height:24px; fill:var(--s1); }
  .tile.latency .profile { fill:var(--s2); }
  @container (max-width:186px) { .profile { display:none; } }
  .charts { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px; }
  .charts > figure.wide,
  .charts > figure:last-child:nth-child(odd) { grid-column:1 / -1; }
  /* A paired figure (the composition stack beside the cache chart) keeps its
     half-row even as the odd last child, instead of spanning full width. */
  .charts > figure.pair:last-child { grid-column:auto; }
  @supports (grid-template-rows: subgrid) {
    .charts { row-gap:0; }
    .charts > figure { display:grid; grid-template-columns:minmax(0,1fr); grid-template-rows:subgrid; grid-row:span 4;
                       gap:0; margin-bottom:14px; }
    .charts > figure > .chartbox { margin-top:0; align-self:start; }
    .charts > figure > .note { align-self:end; }
  }
  @media (max-width: 880px) { .charts { grid-template-columns:minmax(0,1fr); } }
  figure { margin:0; background:var(--surface); border:1px solid var(--border);
           border-radius:10px; padding:17px 18px 13px; box-shadow:var(--shadow);
           display:flex; flex-direction:column; gap:2px; min-width:0; }
  figcaption { display:flex; flex-direction:column; gap:4px; margin-bottom:10px; }
  figcaption .t { font:600 17px/1.3 var(--display); letter-spacing:-.012em; }
  figcaption .d { font-size:13px; color:var(--ink-2); max-width:76ch; line-height:1.5; }
  .legend { display:flex; gap:6px 18px; flex-wrap:wrap; margin:0 0 5px; align-content:flex-start; }
  .legend:empty { margin:0; }
  .legend > span { font-size:12px; color:var(--ink-2);
                   display:inline-flex; align-items:center; gap:7px; }
  .key-line { width:14px; height:2px; border-radius:1px; flex:none; }
  .key-tick { width:2px; height:11px; border-radius:1px; flex:none; }
  .key-range { flex:none; overflow:visible; }
  .key-range line { stroke:var(--axis); stroke-width:1.5; stroke-linecap:round; }
  .key-range circle { fill:var(--dot); stroke:var(--surface); stroke-width:1; }
  .chartbox { position:relative; width:100%; min-height:40px; margin-top:auto; }
  .chartbox svg { display:block; overflow:visible; }
  .note { font-size:12px; color:var(--muted); margin:12px 0 0; line-height:1.5; }
  .note:empty { margin:0; }

  text { font-family:var(--mono); }
  .tick { font-size:10.5px; fill:var(--muted); font-variant-numeric:tabular-nums; }
  .axtitle { font-size:10px; fill:var(--muted); letter-spacing:.08em; }
  .lab { font-family:var(--sans); font-size:13px; fill:var(--ink-2); }
  .val { font-size:12px; fill:var(--ink); font-variant-numeric:tabular-nums; }
  .val.dim { fill:var(--ink-2); }
  .endlab { font-size:11.5px; fill:var(--ink); font-weight:600;
            font-variant-numeric:tabular-nums; }
  .endname { font-size:10.5px; fill:var(--muted); }
  .reflab { font-size:10.5px; fill:var(--ink-2); }
  .gridline { stroke:var(--grid); stroke-width:1; shape-rendering:crispEdges; }
  .baseline { stroke:var(--axis); stroke-width:1; shape-rendering:crispEdges; }
  .refline { stroke:var(--muted); stroke-width:1; stroke-dasharray:3 4; }
  .cross { stroke:var(--axis); stroke-width:1; }
  .hoverband { fill:var(--hover); }
  .strack { stroke:var(--axis); stroke-width:1.5; stroke-linecap:round; }
  .sdot { fill:var(--dot); stroke:var(--surface); stroke-width:1.25; }

  .tip { position:absolute; pointer-events:none; opacity:0; transform:translateY(2px);
         transition:opacity .12s ease, transform .12s ease;
         z-index:5; background:var(--tip-bg); border:1px solid var(--border);
         border-radius:8px; padding:9px 11px; box-shadow:0 6px 24px rgba(0,0,0,.14);
         font-family:var(--mono); font-size:11.5px; color:var(--ink);
         white-space:nowrap; min-width:150px; }
  .tip.on { opacity:1; transform:none; }
  .tip .th { color:var(--muted); font-size:10px; letter-spacing:.08em;
             text-transform:uppercase; margin-bottom:6px; }
  .tip .row { display:flex; align-items:center; gap:14px; justify-content:space-between;
              line-height:1.7; }
  .tip .nm { display:inline-flex; align-items:center; gap:6px; color:var(--ink-2); }
  .tip b { font-weight:600; font-variant-numeric:tabular-nums; }
  .tip .sep { height:1px; background:var(--border); margin:5px 0; }

  details { background:var(--surface); border:1px solid var(--border);
            border-radius:12px; padding:0 20px; box-shadow:var(--shadow); }
  summary { cursor:pointer; padding:16px 0; font-size:14.5px; font-weight:600;
            list-style:none; display:flex; align-items:center; gap:9px; }
  summary::-webkit-details-marker { display:none; }
  summary::before { content:"\25B8"; color:var(--muted); font-family:var(--mono); }
  details[open] summary::before { content:"\25BE"; }
  summary:focus-visible { outline:2px solid var(--s1); outline-offset:3px; border-radius:4px; }
  .tscroll { overflow-x:auto; padding-bottom:14px; }
  table { border-collapse:collapse; width:100%; font-size:12.5px; font-family:var(--mono);
          font-variant-numeric:tabular-nums; margin-bottom:14px; }
  caption { text-align:left; font-family:var(--sans); font-size:13px; font-weight:600;
            color:var(--ink); padding:12px 0 8px; }
  th, td { padding:7px 12px 7px 0; text-align:right; white-space:nowrap; vertical-align:middle; }
  th:first-child, td:first-child { text-align:left; }
  thead th { color:var(--muted); font-weight:500; font-size:10.5px; letter-spacing:.07em;
             text-transform:uppercase; border-bottom:1px solid var(--axis); }
  tbody tr + tr td { border-top:1px solid var(--grid); }
  tbody tr:hover td { background:var(--hover); }
  tbody td:first-child { color:var(--ink-2); }
  .spark { display:inline-block; vertical-align:middle; overflow:visible; }
  .sp-track { stroke:var(--axis); stroke-width:1.5; stroke-linecap:round; }
  .sp-iqr { fill:var(--s1-mid); opacity:.55; }
  .sp-dot { fill:var(--dot); stroke:var(--surface); stroke-width:1; }
  .sp-med { stroke:var(--s1); stroke-width:2; stroke-linecap:round; }

  footer { font-size:12.5px; color:var(--muted); border-top:1px solid var(--border);
           padding-top:16px; }
  footer code { font-family:var(--mono); font-size:12px; color:var(--ink-2); }
  noscript p { font-size:13px; color:var(--ink-2); }
  @media (min-width: 661px) and (max-width: 1066px) {
    .tile { flex-basis:28%; }
  }
  @media (max-width: 660px) {
    .tiles { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; }
    .tile { padding:13px; }
    .tile .val { font-size:25px; }
    .profile { display:none; }
    .tile:last-child:nth-child(odd) { grid-column:1 / -1; }
  }
  @media (max-width: 520px) {
    body { padding:24px 16px 56px; }
    figure { padding:16px 14px 14px; }
    details { padding:0 14px; }
  }
  @media print {
    #theme { display:none; }
    figure, .tiles, tr { break-inside:avoid; }
    body { padding:0; background:white; }
    .charts { display:block; }
    figure { display:block; margin-bottom:12px; }
  }
  @media (prefers-reduced-motion: reduce) { * { transition:none !important; } }
"""

_TEMPLATE_MID = r"""</style>
</head>
<body>
<div class="wrap">
__HEADER__
__TILES__
<noscript><p>Charts need JavaScript — the full numbers are in the tables below.</p></noscript>
__FIGURES__
__TABLES__
__FOOTER__
</div>
<script>
"""

CHART_JS = r""""use strict";
const D = __DATA__;
const NS = "http://www.w3.org/2000/svg";
const theme = document.getElementById("theme");
if (theme) {
  theme.hidden = false;
  theme.onclick = () => {
    const root = document.documentElement;
    const light = root.dataset.theme !== "light";
    root.dataset.theme = light ? "light" : "dark";
    theme.setAttribute("aria-label", light ? "Switch to dark mode" : "Switch to light mode");
  };
}
const el = (n, a, txt) => { const e = document.createElementNS(NS, n);
  for (const k in a) e.setAttribute(k, a[k]);
  if (txt !== undefined) e.textContent = txt; return e; };
const fmt = (v, d) => (v === null || v === undefined) ? "—"
  : v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
const has = v => v !== null && v !== undefined;
const esc = s => String(s).replace(/[&<>"]/g,
  c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const box = id => document.getElementById(id);
const maxOf = arrs => Math.max(0, ...arrs.flat().filter(has));

/* Text is measured, not guessed, so label columns fit their longest label. */
const CSSV = getComputedStyle(document.documentElement);
const SANS = CSSV.getPropertyValue("--sans") || "system-ui, sans-serif";
const MONO = CSSV.getPropertyValue("--mono") || "monospace";
const FONT = { lab: "13px " + SANS, val: "12px " + MONO, tick: "10.5px " + MONO,
               end: "600 11.5px " + MONO };
const _cx = document.createElement("canvas").getContext("2d");
const textW = (s, f) => { _cx.font = f; return _cx.measureText(String(s)).width; };

/* Clean axis steps: 1 / 2 / 2.5 / 5 × 10^k, compact (10K) once an axis reaches it. */
function scaleN(lo, hi, n) {
  const raw = (hi - lo) / n, p = Math.pow(10, Math.floor(Math.log10(raw))), m = raw / p;
  const step = (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p;
  const a = Math.floor(lo / step + 1e-9) * step, b = Math.ceil(hi / step - 1e-9) * step;
  const ticks = [];
  for (let v = a; v <= b + step * 1e-6; v += step) ticks.push(+v.toFixed(10));
  return { min: a, max: b, ticks, step };
}
/* Try a few tick counts around `n` and keep the one whose top sits closest
   above the data, so a 249 max gets a 250 axis rather than 300. */
function scale(lo, hi, n) {
  if (!(hi > lo)) hi = lo + 1;
  let best = null;
  for (let k = Math.max(2, n - 1); k <= n + 1; k++) {
    const s = scaleN(lo, hi, k);
    if (s.ticks.length > n + 2) continue;
    if (!best || s.max < best.max - 1e-9) best = s;
  }
  return best || scaleN(lo, hi, n);
}
function tickFmt(sc) {
  if (sc.max >= 10000) {
    const d = (sc.step / 1000) % 1 ? 1 : 0;
    return v => v === 0 ? "0" : fmt(v / 1000, d) + "K";
  }
  const d = sc.step < 1 ? (sc.step < 0.1 ? 2 : 1) : (sc.step % 1 ? 1 : 0);
  return v => fmt(v, v === 0 ? 0 : d);
}
/* 1024 → 1K, 262144 → 256K, 250000 → 250K, 1048576 → 1M */
function depthLabel(d) {
  if (d >= 1e6 && d % 1e6 === 0) return d / 1e6 + "M";
  if (d >= 1000 && d % 1000 === 0) return d / 1000 + "K";
  if (d >= 1048576 && d % 1048576 === 0) return d / 1048576 + "M";
  if (d >= 1024 && d % 1024 === 0) return d / 1024 + "K";
  if (d >= 1e6) return fmt(d / 1e6, d % 1e6 ? 1 : 0) + "M";
  if (d >= 1000) return fmt(d / 1000, d >= 10000 || d % 1000 === 0 ? 0 : 1) + "K";
  return String(d);
}

/* --- tooltip --- */
function tipFor(b) {
  if (!b._tip) { b._tip = document.createElement("div"); b._tip.className = "tip";
                 b.appendChild(b._tip); }
  return b._tip;
}
function showTip(b, x, y, html) {
  const t = tipFor(b); t.innerHTML = html; t.classList.add("on");
  let left = x + 16;
  if (left + t.offsetWidth > b.clientWidth) left = x - t.offsetWidth - 16;
  t.style.left = Math.max(0, left) + "px";
  t.style.top = Math.max(-6, y - t.offsetHeight / 2) + "px";
}
const hideTip = b => { if (b._tip) b._tip.classList.remove("on"); };
const row = (color, name, val) =>
  `<div class="row"><span class="nm">${color
    ? `<span class="swatch" style="background:${color}"></span>` : ""}${name}</span><b>${val}</b></div>`;
const sep = '<div class="sep"></div>';

/* Charts draw at the box's real pixel width (so type stays one size at any
   width) and redraw when it changes. */
function mount(id, draw) {
  const b = box(id); if (!b) return;
  let w = 0;
  const render = () => {
    const nw = Math.floor(b.clientWidth);
    if (nw < 60 || nw === w) return;
    w = nw;
    const old = b.querySelector("svg"); if (old) old.remove();
    hideTip(b);
    b.insertBefore(draw(b, nw), b.firstChild);
  };
  render();
  if ("ResizeObserver" in window) {
    let raf = 0;
    new ResizeObserver(() => { cancelAnimationFrame(raf); raf = requestAnimationFrame(render); })
      .observe(b);
  }
}

/* A bar growing from the left baseline: square at the base, 4px round at the data end. */
function hbarPath(x0, y, w, h) {
  w = Math.max(w, 1.5);
  const r = Math.min(4, h / 2, w);
  return `M${x0},${y}H${x0 + w - r}A${r},${r} 0 0 1 ${x0 + w},${y + r}` +
         `V${y + h - r}A${r},${r} 0 0 1 ${x0 + w - r},${y + h}H${x0}Z`;
}

/* --- ranked horizontal rows: bars, or a floating range, plus an optional
       per-pass strip under each row --- */
function rows(b, W, o) {
  const R = o.rows, n = R.length;
  const L = Math.max(1, ...R.map(r => r.bars ? r.bars.length : 1));
  const strip = R.some(r => r.passes && r.passes.length);
  const BH = L > 1 ? 9 : 12, LG = 4, PADY = 6, SH = strip ? 11 : 0;
  const RH = Math.max(o.rowH || 0, PADY * 2 + L * BH + (L - 1) * LG + SH);
  const labW = Math.ceil(Math.min(W * 0.4, Math.max(...R.map(r => textW(r.label, FONT.lab)))) + 16);
  const valW = Math.ceil(Math.max(textW(o.unit || "", FONT.tick),
                                  ...R.flatMap(r => r.vals.map(v => textW(v, FONT.val))))) + 20;
  const M = { t: 22, r: valW, b: 22, l: labW };
  const iw = Math.max(40, W - M.l - M.r), plotB = M.t + n * RH;
  const H = plotB + M.b;
  const sc = scale(0, o.max, iw < 280 ? 3 : 6), tf = tickFmt(sc);
  const X = v => M.l + (iw * (v - sc.min)) / (sc.max - sc.min);
  const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img",
                          "aria-label": o.aria });
  const hb = el("rect", { class: "hoverband", x: 0, width: W, height: RH, rx: 6, opacity: 0 });
  svg.appendChild(hb);
  sc.ticks.forEach(t => {
    svg.appendChild(el("line", { x1: X(t), x2: X(t), y1: M.t - 4, y2: plotB,
                                 class: t === sc.min ? "baseline" : "gridline" }));
    svg.appendChild(el("text", { x: X(t), y: plotB + 17, class: "tick", "text-anchor": "middle" },
                       tf(t)));
  });
  if (o.unit) svg.appendChild(el("text", { x: W - 2, y: M.t - 10, class: "axtitle",
                                           "text-anchor": "end" }, o.unit.toUpperCase()));
  const hits = [];
  R.forEach((r, i) => {
    const y0 = M.t + i * RH, cy = y0 + PADY, laneH = L * BH + (L - 1) * LG;
    svg.appendChild(el("text", { x: M.l - 12, y: cy + laneH / 2 + 4.5, class: "lab",
                                 "text-anchor": "end" }, r.label));
    if (r.range) {
      const { lo, md, hi } = r.range;
      if (has(lo) && has(hi)) {
        svg.appendChild(el("rect", { x: X(lo), y: cy, width: Math.max(4, X(hi) - X(lo)),
                                     height: BH, rx: 4, fill: "var(--s1-mid)" }));
        if (has(md)) svg.appendChild(el("line", { x1: X(md), x2: X(md), y1: cy - 3, y2: cy + BH + 3,
          stroke: "var(--ink)", "stroke-width": 2, "stroke-linecap": "round" }));
      }
    } else {
      r.bars.forEach((bar, k) => {
        if (!has(bar.v)) return;
        svg.appendChild(el("path", { d: hbarPath(X(0), cy + k * (BH + LG), X(bar.v) - X(0), BH),
                                     fill: bar.color }));
      });
    }
    r.vals.forEach((v, k) => svg.appendChild(el("text", {
      x: W - 2, y: cy + k * (BH + LG) + BH / 2 + 4, "text-anchor": "end",
      class: k ? "val dim" : "val" }, v)));
    const p = r.passes || [];
    if (p.length) {
      const sy = cy + laneH + 7.5;
      if (p.length > 1) svg.appendChild(el("line", { x1: X(p[0]), x2: X(p[p.length - 1]),
                                                     y1: sy, y2: sy, class: "strack" }));
      p.forEach(v => svg.appendChild(el("circle", { cx: X(v), cy: sy, r: 2.6, class: "sdot" })));
    }
    const hit = el("rect", { x: 0, y: y0, width: W, height: RH, fill: "transparent" });
    hit.style.cursor = "crosshair";
    hit.addEventListener("pointerenter", () => {
      hb.setAttribute("y", y0); hb.setAttribute("opacity", 1);
      showTip(b, Math.min(X(has(r.anchor) ? r.anchor : sc.min), M.l + iw), y0 + RH / 2, r.tip);
    });
    hit.addEventListener("pointerleave", () => { hb.setAttribute("opacity", 0); hideTip(b); });
    hits.push(hit);
  });
  if (has(o.ref)) {
    const x = X(o.ref);
    svg.appendChild(el("line", { x1: x, x2: x, y1: M.t - 6, y2: plotB, class: "refline" }));
    const tw = textW(o.refLabel, FONT.tick);
    const tx = Math.min(Math.max(x, M.l + tw / 2), M.l + iw - tw / 2);
    svg.appendChild(el("text", { x: tx, y: M.t - 10, class: "reflab", "text-anchor": "middle" },
                       o.refLabel));
  }
  hits.forEach(h => svg.appendChild(h));
  return svg;
}

/* --- stacked bar per row: a reused (cached) segment + a freshly prefilled
       segment, prompt total at the right --- */
function stacks(b, W, o) {
  const R = o.rows, n = R.length;
  const BH = 12, PADY = 6, RH = Math.max(o.rowH || 0, PADY * 2 + BH);
  const labW = Math.ceil(Math.min(W * 0.4,
    Math.max(...R.map(r => textW(r.label, FONT.lab)))) + 16);
  const valW = Math.ceil(Math.max(textW(o.unit || "", FONT.tick),
    ...R.map(r => textW(r.val, FONT.val)))) + 20;
  const M = { t: 22, r: valW, b: 22, l: labW };
  const iw = Math.max(40, W - M.l - M.r), plotB = M.t + n * RH;
  const H = plotB + M.b;
  const sc = scale(0, o.max, iw < 280 ? 3 : 6);
  const X = v => M.l + (iw * (v - sc.min)) / (sc.max - sc.min);
  const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img",
                          "aria-label": o.aria });
  const hb = el("rect", { class: "hoverband", x: 0, width: W, height: RH, rx: 6, opacity: 0 });
  svg.appendChild(hb);
  sc.ticks.forEach(t => {
    svg.appendChild(el("line", { x1: X(t), x2: X(t), y1: M.t - 4, y2: plotB,
                                 class: t === sc.min ? "baseline" : "gridline" }));
    svg.appendChild(el("text", { x: X(t), y: plotB + 17, class: "tick", "text-anchor": "middle" },
                       depthLabel(t)));
  });
  if (o.unit) svg.appendChild(el("text", { x: W - 2, y: M.t - 10, class: "axtitle",
                                           "text-anchor": "end" }, o.unit.toUpperCase()));
  const hits = [];
  R.forEach((r, i) => {
    const y0 = M.t + i * RH, cy = y0 + PADY;
    svg.appendChild(el("text", { x: M.l - 12, y: cy + BH / 2 + 4.5, class: "lab",
                                 "text-anchor": "end" }, r.label));
    const c = has(r.cached) ? r.cached : 0;
    if (has(r.prompt)) {
      if (c > 0) svg.appendChild(el("rect", { x: X(0), y: cy,
        width: Math.max(2, X(c) - X(0)), height: BH, rx: 1.5, fill: "var(--s1-band)" }));
      if (r.prompt - c > 0) svg.appendChild(el("rect", { x: X(c), y: cy,
        width: Math.max(2, X(r.prompt) - X(c)), height: BH, rx: 1.5, fill: "var(--s2)" }));
    }
    svg.appendChild(el("text", { x: W - 2, y: cy + BH / 2 + 4, "text-anchor": "end",
                                 class: "val" }, r.val));
    const hit = el("rect", { x: 0, y: y0, width: W, height: RH, fill: "transparent" });
    hit.style.cursor = "crosshair";
    hit.addEventListener("pointerenter", () => {
      hb.setAttribute("y", y0); hb.setAttribute("opacity", 1);
      showTip(b, Math.min(X(has(r.prompt) ? r.prompt : sc.min), M.l + iw), y0 + RH / 2, r.tip);
    });
    hit.addEventListener("pointerleave", () => { hb.setAttribute("opacity", 0); hideTip(b); });
    hits.push(hit);
  });
  hits.forEach(h => svg.appendChild(h));
  return svg;
}

/* --- line chart: zero-based, optional band, washed area for a lone series,
       end labels, crosshair --- */
function lines(b, W, o) {
  const n = o.x.length, S = o.series, multi = S.length > 1;
  /* A band may skip points (the cache chart leaves turn 1 off its TTFT line);
     draw it over the indices that have both edges. */
  const bandIdx = o.band ? o.band.lo.map((v, i) => i)
    .filter(i => has(o.band.lo[i]) && has(o.band.hi[i])) : [];
  const bandOk = bandIdx.length > 1;
  /* Optional right axis: series flagged `axis: 2` get their own scale and
     tick column, so two unlike quantities can share one plot honestly. */
  const leftS = S.filter(s => s.axis !== 2), rightS = S.filter(s => s.axis === 2);
  const all = leftS.flatMap(s => s.v)
    .concat(bandOk ? o.band.hi.filter(has) : []).filter(has);
  const sc = scale(0, Math.max(...all), 4), tf = tickFmt(sc);
  const scR = rightS.length
    ? scale(0, Math.max(...rightS.flatMap(s => s.v).filter(has)), 4) : null;
  const tfR = scR ? tickFmt(scR) : null;
  const ends = S.map(s => has(s.v[n - 1]) ? (s.endFmt || o.endFmt)(s.v[n - 1]) : "");
  const endW = Math.max(...ends.map((t, k) =>
    Math.max(textW(t, FONT.end), multi ? textW(S[k].name, FONT.tick) : 0))) + 18;
  const rTickW = scR ? Math.max(...scR.ticks.map(t => textW(tfR(t), FONT.tick))) + 12 : 0;
  const H = o.height || 270;
  const M = { t: 28, r: Math.ceil(endW + rTickW),
              b: 44, l: Math.ceil(Math.max(...sc.ticks.map(t => textW(tf(t), FONT.tick)))) + 14 };
  const iw = Math.max(40, W - M.l - M.r), ih = H - M.t - M.b;
  const X = i => M.l + (n === 1 ? iw / 2 : (iw * i) / (n - 1));
  const Y = v => M.t + ih - (ih * (v - sc.min)) / (sc.max - sc.min);
  const YR = v => scR ? M.t + ih - (ih * (v - scR.min)) / (scR.max - scR.min) : Y(v);
  const Yfor = s => s.axis === 2 ? YR : Y;
  const endX = X(n - 1) + 10 + rTickW;
  const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img",
                          "aria-label": o.aria });
  sc.ticks.forEach(t => {
    svg.appendChild(el("line", { x1: M.l, x2: M.l + iw, y1: Y(t), y2: Y(t),
                                 class: t === sc.min ? "baseline" : "gridline" }));
    svg.appendChild(el("text", { x: M.l - 10, y: Y(t) + 3.5, class: "tick", "text-anchor": "end" },
                       tf(t)));
  });
  svg.appendChild(el("text", { x: M.l, y: M.t - 14, class: "axtitle" }, o.yTitle));
  if (scR) {
    scR.ticks.forEach(t => svg.appendChild(el("text",
      { x: M.l + iw + 10, y: YR(t) + 3.5, class: "tick", "text-anchor": "start" }, tfR(t))));
    svg.appendChild(el("text", { x: M.l + iw, y: M.t - 14, class: "axtitle",
                                 "text-anchor": "end" }, o.yTitle2 || ""));
  }
  /* thin the x labels when they would collide */
  const lw = Math.max(...o.x.map(s => textW(s, FONT.tick))) + 10;
  const every = n > 1 ? Math.max(1, Math.ceil(lw / (iw / (n - 1)))) : 1;
  o.x.forEach((lab, i) => {
    const last = i === n - 1;
    if (!last && (i % every || (n - 1 - i < every && (n - 1) % every))) return;
    svg.appendChild(el("text", { x: X(i), y: M.t + ih + 18, class: "tick", "text-anchor": "middle" },
                       lab));
  });
  if (o.xTitle) svg.appendChild(el("text", { x: M.l + iw, y: H - 6, class: "axtitle",
                                             "text-anchor": "end" }, o.xTitle));
  const pathOf = (v, Yf) => { let d = "", pen = false;
    v.forEach((y, i) => { if (!has(y)) { pen = false; return; }
      d += (pen ? "L" : "M") + X(i).toFixed(1) + " " + Yf(y).toFixed(1); pen = true; });
    return d; };
  if (bandOk) {
    const up = bandIdx.map((idx, k) => (k ? "L" : "M") + X(idx) + " " + Y(o.band.hi[idx])).join(" ");
    const dn = [...bandIdx].reverse().map(idx => "L" + X(idx) + " " + Y(o.band.lo[idx])).join(" ");
    svg.appendChild(el("path", { d: up + " " + dn + " Z", fill: o.band.fill, stroke: "none" }));
  }
  const defs = el("defs", {}); svg.appendChild(defs);
  S.forEach((s, k) => {
    if (s.wash && s.v.every(has)) {
      const gid = `g-${o.id}-${k}`;
      const g = el("linearGradient", { id: gid, x1: 0, y1: 0, x2: 0, y2: 1 });
      g.appendChild(el("stop", { offset: 0, "stop-color": s.color, "stop-opacity": 0.12 }));
      g.appendChild(el("stop", { offset: 1, "stop-color": s.color, "stop-opacity": 0 }));
      defs.appendChild(g);
      svg.appendChild(el("path", { d: pathOf(s.v, Yfor(s)) + ` L${X(n - 1)} ${Yfor(s)(s.axis === 2 ? scR.min : sc.min)} L${X(0)} ${Yfor(s)(s.axis === 2 ? scR.min : sc.min)} Z`,
                                   fill: `url(#${gid})` }));
    }
  });
  S.forEach(s => {
    svg.appendChild(el("path", { d: pathOf(s.v, Yfor(s)), fill: "none", stroke: s.color, "stroke-width": 2,
                                 "stroke-linejoin": "round", "stroke-linecap": "round" }));
    s.v.forEach((v, i) => { if (has(v)) svg.appendChild(el("circle", {
      cx: X(i), cy: Yfor(s)(v), r: 4, fill: s.color, stroke: "var(--surface)", "stroke-width": 2 })); });
  });
  /* end labels: value, plus the series name when there are several; a label
     that would collide is dropped (the legend still names every series) */
  const placed = [];
  S.map((s, k) => ({ s, k, v: s.v[n - 1], y: has(s.v[n - 1]) ? Yfor(s)(s.v[n - 1]) : 0 }))
    .filter(e => has(e.v))
    .sort((a, b) => a.y - b.y).forEach(e => {
      const y = e.y, need = multi ? 26 : 14;
      if (placed.some(py => Math.abs(py - y) < need)) return;
      placed.push(y);
      svg.appendChild(el("text", { x: endX, y: y + 4, class: "endlab" }, ends[e.k]));
      if (multi) svg.appendChild(el("text", { x: endX, y: y + 17, class: "endname" },
                                     e.s.name));
    });
  const cross = el("line", { class: "cross", y1: M.t, y2: M.t + ih, opacity: 0 });
  svg.appendChild(cross);
  const focus = S.map(s => { const c = el("circle", { r: 5.5, fill: s.color, opacity: 0,
    stroke: "var(--surface)", "stroke-width": 2.5 }); svg.appendChild(c); return c; });
  const hit = el("rect", { x: M.l - 12, y: M.t, width: iw + 24, height: ih, fill: "transparent" });
  hit.style.cursor = "crosshair";
  svg.appendChild(hit);
  hit.addEventListener("pointermove", ev => {
    const rc = svg.getBoundingClientRect(), px = ev.clientX - rc.left;
    let i = 0, best = Infinity;
    for (let k = 0; k < n; k++) { const d = Math.abs(X(k) - px); if (d < best) { best = d; i = k; } }
    cross.setAttribute("x1", X(i)); cross.setAttribute("x2", X(i)); cross.setAttribute("opacity", 1);
    S.forEach((s, k) => { const v = s.v[i];
      focus[k].setAttribute("opacity", has(v) ? 1 : 0);
      if (has(v)) { focus[k].setAttribute("cx", X(i)); focus[k].setAttribute("cy", Yfor(s)(v)); } });
    const top = Math.min(...S.map(s => has(s.v[i]) ? Yfor(s)(s.v[i]) : Infinity));
    showTip(b, X(i), isFinite(top) ? top : M.t, `<div class="th">${o.tipHead(i)}</div>` + o.tipBody(i));
  });
  hit.addEventListener("pointerleave", () => {
    hideTip(b); cross.setAttribute("opacity", 0); focus.forEach(c => c.setAttribute("opacity", 0));
  });
  return svg;
}

const rangeTxt = (p, d) => p && p.length > 1 ? fmt(p[0], d) + " – " + fmt(p[p.length - 1], d) : "—";

/* ------------------------------ build ------------------------------ */
if (D.cats.length) {
  /* fastest first; the latency chart beside it keeps the same order */
  const ORDER = D.cats.map((_, i) => i).sort((a, b) =>
    (has(D.decode[b]) ? D.decode[b] : -1) - (has(D.decode[a]) ? D.decode[a] : -1));
  const P = D.decodePasses || [];
  /* one row height for both category charts, so a category sits level across the pair */
  const ROWH = 35;
  mount("cb-decode", (b, W) => rows(b, W, {
    aria: "Median decode throughput per category, with every pass marked beneath each bar.",
    unit: "tok/s", max: maxOf([D.decode, P.flat(), [D.combined]]), rowH: ROWH,
    ref: D.combined, refLabel: "combined " + fmt(D.combined, 1),
    rows: ORDER.map(i => ({
      label: D.cats[i], bars: [{ v: D.decode[i], color: "var(--s1)" }], passes: P[i] || [],
      vals: [fmt(D.decode[i], 1)], anchor: D.decode[i],
      tip: `<div class="th">${esc(D.cats[i])}</div>` +
        row(null, "decode median", fmt(D.decode[i], 1) + " tok/s") +
        row(null, "slowest – fastest", rangeTxt(P[i], 1)) + sep +
        row(null, "±IQR", fmt(D.decodeIqr[i], 1)) +
        row(null, "CV", fmt(D.cv[i], 1) + "%") +
        row(null, "passes", D.runs[i]) }))
  }));
  if (D.batched) {
    /* Paired bars, not a floating range: p50 and p99 can differ by two orders
       of magnitude (a 17 ms rhythm against a 1.3 s stall), and a bar floating
       between them collapses the p50 end onto the axis. */
    mount("cb-itl", (b, W) => rows(b, W, {
      aria: "Stream-update gap p50 and p99 by category.",
      unit: "ms", max: maxOf([D.updP99, D.updP50]), rowH: ROWH,
      rows: ORDER.map(i => ({
        label: D.cats[i],
        bars: [{ v: D.updP50[i], color: "var(--s1)" }, { v: D.updP99[i], color: "var(--s2)" }],
        vals: [fmt(D.updP50[i], 1), fmt(D.updP99[i], 1)], anchor: D.updP99[i],
        tip: `<div class="th">${esc(D.cats[i])}</div>` +
          row("var(--s1)", "p50", fmt(D.updP50[i], 1) + " ms") +
          row("var(--s2)", "p99", fmt(D.updP99[i], 1) + " ms") + sep +
          row(null, "tok/update", fmt(D.tokPerUpd[i], 2)) +
          row(null, "passes", D.runs[i]) }))
    }));
  } else {
    mount("cb-itl", (b, W) => rows(b, W, {
      aria: "Inter-token latency range per category, 1% low to 99% high.",
      unit: "tok/s", max: maxOf([D.itlHigh]), rowH: ROWH,
      rows: ORDER.map(i => ({
        label: D.cats[i], range: { lo: D.itlLow[i], md: D.itlMed[i], hi: D.itlHigh[i] },
        vals: [fmt(D.itlMed[i], 1)], anchor: D.itlHigh[i],
        tip: `<div class="th">${esc(D.cats[i])}</div>` +
          row(null, "99% high", fmt(D.itlHigh[i], 1) + " tok/s") +
          row(null, "median", fmt(D.itlMed[i], 1) + " tok/s") +
          row(null, "1% low", fmt(D.itlLow[i], 1) + " tok/s") + sep +
          row(null, "spread", has(D.itlHigh[i]) && has(D.itlLow[i])
            ? fmt(D.itlHigh[i] - D.itlLow[i], 1) + " tok/s" : "—") }))
    }));
  }
}
if (D.conc.levels.length > 1) {
  const C = D.conc, CP = C.perPasses || [];
  const head = i => C.levels[i] + " concurrent · " + C.ok[i] + "/" + C.req[i] + " ok";
  const lo = CP.map(p => p.length ? p[0] : null), hi = CP.map(p => p.length ? p[p.length - 1] : null);
  mount("cb-conc", (b, W) => lines(b, W, {
    id: "conc", aria: "Aggregate and per-request throughput as concurrency rises.",
    x: C.levels.map(String), xTitle: C.multiturn ? "CONCURRENT SESSIONS" : "CONCURRENT REQUESTS", yTitle: "DECODE TOK/S",
    series: [{ name: "aggregate", v: C.agg, color: "var(--s1)", wash: true },
             { name: "per request", v: C.per, color: "var(--s2)" }],
    band: { lo: lo, hi: hi, fill: "var(--s2-wash)" },
    endFmt: v => fmt(v, 1), tipHead: head,
    tipBody: i => row("var(--s1)", "aggregate", fmt(C.agg[i], 1) + " tok/s") + sep +
                  row("var(--s2)", "per-req median", fmt(C.per[i], 1) + " tok/s") +
                  row(null, "per-req range", rangeTxt(CP[i], 1)) +
                  row(null, "TTFT p50", fmt(C.t50[i], 1) + " ms")
  }));
  mount("cb-ttft", (b, W) => lines(b, W, {
    id: "ttft", aria: "TTFT p50 and p99 by concurrency level.",
    x: C.levels.map(String), xTitle: C.multiturn ? "CONCURRENT SESSIONS" : "CONCURRENT REQUESTS", yTitle: "TTFT (MS)",
    series: [{ name: "p99", v: C.t99, color: "var(--s2)" },
             { name: "p50", v: C.t50, color: "var(--s1)" }],
    band: { lo: C.t50, hi: C.t99, fill: "var(--s2-wash)" },
    endFmt: v => fmt(v, v < 100 ? 1 : 0), tipHead: head,
    tipBody: i => row("var(--s2)", "p99", fmt(C.t99[i], 1) + " ms") +
                  row("var(--s1)", "p50", fmt(C.t50[i], 1) + " ms") +
                  (has(C.seed50[i]) ? sep +
                    row(null, "seed TTFT p50", fmt(C.seed50[i], 1) + " ms") +
                    row(null, "replay hit med", has(C.hit[i]) ? fmt(C.hit[i] * 100, 0) + "%" : "—")
                   : "")
  }));
}
if (D.pre.depths.length > 1) {
  const Q = D.pre, QP = Q.passes || [];
  mount("cb-prefill", (b, W) => lines(b, W, {
    id: "pre", aria: "Prefill throughput by input depth.", height: 290,
    x: Q.depths.map(depthLabel), xTitle: "TARGET INPUT DEPTH (TOKENS)", yTitle: "PREFILL TOK/S",
    series: [{ name: "median", v: Q.med, color: "var(--s1)" }],
    band: { lo: Q.low, hi: Q.high, fill: "var(--s1-band)" },
    endFmt: v => fmt(v, 0),
    tipHead: i => Q.depths[i].toLocaleString("en-US") + " target · " + fmt(Q.tok[i], 0) + " actual tok",
    tipBody: i => row(null, "99% high", fmt(Q.high[i], 1)) +
                  row(null, "median", fmt(Q.med[i], 1)) +
                  row(null, "1% low", fmt(Q.low[i], 1)) + sep +
                  row(null, "samples", QP[i] ? QP[i].length : "—") +
                  row(null, "TTFT p50", fmt(Q.t50[i], 0) + " ms")
  }));
}
if (D.mt.turns.length > 1) {
  const MT = D.mt;
  /* Turn 1 is off the TTFT line on purpose: at full cold-prefill cost it
     stretches the axis until every warm turn reads as zero. The hit series
     keeps turn 1, so the cold-to-warm jump is still the first thing seen. */
  const offFirst = a => a.map((v, i) => i === 0 ? null : v);
  mount("cb-cache", (b, W) => lines(b, W, {
    id: "cache", aria: "Median time to first token and cache hit rate by conversation turn.", height: 290,
    x: MT.turns.map(String), xTitle: "TURN", yTitle: "TTFT (MS)", yTitle2: "CACHE HIT (%)",
    series: [{ name: "median TTFT", v: offFirst(MT.ttft50), color: "var(--s1)",
               endFmt: v => fmt(v, v < 100 ? 1 : 0) }]
      .concat(MT.reported ? [{ name: "cache hit", axis: 2, color: "var(--s2)",
               v: MT.hit.map(v => has(v) ? v * 100 : null),
               endFmt: v => fmt(v, 0) + "%" }] : []),
    band: { lo: offFirst(MT.ttftLo), hi: offFirst(MT.ttftHi),
            fill: "var(--s1-band)" },
    endFmt: v => fmt(v, v < 100 ? 1 : 0),
    tipHead: i => "Turn " + MT.turns[i] + " · " + fmt(MT.prompt[i], 0) + " prompt tok · " + MT.n[i] + " sessions",
    tipBody: i => row(null, "TTFT p50", fmt(MT.ttft50[i], 1) + " ms") +
                  row(null, "session range", fmt(MT.ttftLo[i], 1) + " – " + fmt(MT.ttftHi[i], 1) + " ms") + sep +
                  row(null, "cached tok (med)", MT.reported ? fmt(MT.cached[i], 0) : "—") +
                  row(null, "hit", MT.reported && has(MT.hit[i]) ? fmt(MT.hit[i] * 100, 0) + "%" : "—") +
                  row(null, "noncached PP t/s", fmt(MT.noncached[i], 0))
  }));
}
if (D.mt.turns.length > 1 && D.mt.reported) {
  const MT = D.mt;
  mount("cb-cache-stack", (b, W) => stacks(b, W, {
    aria: "Prompt tokens per turn, split cached and newly prefilled.",
    unit: "tokens", max: maxOf([MT.prompt]),
    rows: MT.turns.map((t, i) => ({
      label: String(t), cached: MT.cached[i], prompt: MT.prompt[i],
      val: fmt(MT.prompt[i], 0),
      tip: `<div class="th">Turn ${t}</div>` +
        row(null, "prompt tokens", fmt(MT.prompt[i], 0)) + sep +
        row("var(--s1)", "cached", fmt(MT.cached[i], 0)) +
        row("var(--s2)", "new", has(MT.prompt[i]) && has(MT.cached[i])
          ? fmt(MT.prompt[i] - MT.cached[i], 0) : "—") +
        row(null, "hit", has(MT.hit[i]) ? fmt(MT.hit[i] * 100, 0) + "%" : "—") +
        row(null, "TTFT p50", fmt(MT.ttft50[i], 1) + " ms") }))
  }));
}
"""

_TEMPLATE_TAIL = r"""</script>
</body>
</html>
"""

_TEMPLATE = _PAGE_HEAD + PAGE_CSS + _TEMPLATE_MID + CHART_JS + _TEMPLATE_TAIL
