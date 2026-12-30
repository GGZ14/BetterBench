# BetterBench

BetterBench measures how quickly an LLM server starts answering, how smoothly it
streams tokens, and how many requests it can handle at once. It works with any
**OpenAI-compatible `/v1` endpoint**, including vLLM, llama.cpp, SGLang, TGI,
Ollama and LM Studio.

Run eight workloads spanning code, file edits, math, reasoning, JSON, prose,
summarization and chat. Compare two servers with a paired A/B test, or open the
**standalone HTML report** to explore one run offline.

[![Qwen4 report in dark mode showing headline metrics, decode rates and stream-update gaps across eight workloads](docs/img/qwen4-report-overview-dark.png)](https://htmlpreview.github.io/?https://github.com/GGZ14/BetterBench/blob/main/docs/example-report.html)

**[Explore the Qwen4 report](https://htmlpreview.github.io/?https://github.com/GGZ14/BetterBench/blob/main/docs/example-report.html)** · [Read the charts](#the-html-report) · [Quickstart](#quickstart)

The screenshots show a five-pass Qwen4 smoke test recorded with BetterBench 0.6.1
and rendered with 26.12.1.1.

### Result provenance (schema 3)

Fresh `results.json` / `ab.json` envelopes record a `measurement` block
(timing source, per-phase token-source counts, comparability caveat), a
64-hex `corpus_hash`, and the client code revision (`-dirty` when the tree had
uncommitted changes). The hash covers loaded corpus content and, for active
synthetic phases, versioned prefill/multiturn source descriptors (cache and
multiturn concurrency are separate); random nonces and server-generated replies
are excluded. Completion-token counts fall back to streamed chunks
(`local_fallback`) when usage is unusable; an optional server-side prompt-count
probe can supply missing `prompt_tokens`. It prefers `/v1/messages/count_tokens`
with the original chat messages; on Basalt/Anthropic-compatible endpoints this
matches chat usage. It falls back to origin-root `/tokenize` for compatibility;
both are labelled `server_tokenize` (`mixed` when completion tokens also fell
back).
Schema ≤2 envelopes remain readable; their short hashes and
missing measurement blocks render as legacy/unknown rather than as proven
values. Schema-3 hashes from old synthetic-phase runs were corpus-only and are
not directly comparable with new descriptor-aware hashes.


## Install

```bash
pip install -e .          # editable install works out of the box; needs Python 3.10+, stdlib + numpy only
```

## Quickstart

Replace `Qwen4` with the exact model ID your server lists at `/v1/models`.
The example report uses `Qwen4-35B-A3B-FITQ-SaberOpt`.

```bash
# Benchmark one endpoint (single-stream, prefill and concurrency sweeps).
# Results go to a new directory under ~/.betterbench/runs/ by default.
betterbench run --endpoint http://localhost:8080/v1 --model Qwen4

# Choose a file path for the result
betterbench run --endpoint http://localhost:8080/v1 --model Qwen4 \
                --out results/qwen4.json

# A gateway in front of the server wants a Bearer key
betterbench run --endpoint https://gateway.internal/v1 --model Qwen4 \
                --api-key "$GATEWAY_KEY"            # or export BETTERBENCH_API_KEY

# Re-render a saved result later (markdown to stdout, or a charted HTML page)
betterbench report results/qwen4.json
betterbench report results/qwen4.json --html

# Run prompt processing alone, or combine decode and concurrency
betterbench run --endpoint http://localhost:8080/v1 --model Qwen4 --prefill
betterbench run --endpoint http://localhost:8080/v1 --model Qwen4 --decode --concurrency

# Choose how many measured passes per category (default 20), or take the 5-pass shortcut
betterbench run --endpoint http://localhost:8080/v1 --model Qwen4 --passes 10
betterbench run --endpoint http://localhost:8080/v1 --model Qwen4 --quick

# Measure prefix caching the way an agent stresses it: multi-turn sessions
# that replay their own history — the server's replies included — every turn
betterbench run --endpoint http://localhost:8080/v1 --model Qwen4 --cache
# ...append the prefix-cache sweep onto a full run
betterbench run --endpoint http://localhost:8080/v1 --model Qwen4 --with-cache
# ...or run the concurrency sweep as simultaneous conversations, one per level
betterbench run --endpoint http://localhost:8080/v1 --model Qwen4 --concurrency \
                --concurrency-multiturn

# Record what the run actually was, so two results can be compared later
betterbench run --endpoint http://localhost:8080/v1 --model Qwen4 \
                --note image=v0.9.3 --note quant=mxfp4 --note kv=fp8 --note tp=2

# Rigorous paired A/B between two endpoints (e.g. two images on ports 8080/8081)
betterbench ab --endpoint-a http://host:8080/v1 --endpoint-b http://host:8081/v1 \
               --model Qwen4 --mde 1.0
```

## Where runs live

By default, BetterBench creates a timestamped directory for each run under
`~/.betterbench/runs/`. Set `BETTERBENCH_HOME` to change the base directory.
The label defaults to the model name. Use `--name` to identify a configuration.

```bash
betterbench run --endpoint http://localhost:8080/v1 --model Qwen4 --name mxfp4-flip
ls ~/.betterbench/runs/
# 20261212-091234-qwen4/  20261212-110402-mxfp4-flip/

# Rebuild the HTML report for the earlier run
betterbench report ~/.betterbench/runs/20261212-091234-qwen4/results.json --html
```

A standard run saves `results.json` and `results.html`. A paired A/B test saves
`ab.json`. If two runs share a timestamp and label, BetterBench adds a suffix
such as `-2` to keep both. Use `--out PATH` to choose an explicit output file.

## Compare your runs

Two forms of `betterbench compare`, one keyword:

```bash
# two saved results side by side — a per-category decode table in the terminal
betterbench compare results.json another.json

# no args — an interactive session: it scans $BETTERBENCH_HOME/runs,
# opens a browser at a gallery of every saved run, and stops on Ctrl-C
betterbench compare
```

The no-args form serves every run directory under `$BETTERBENCH_HOME/runs/`
(`~/.betterbench/runs/` when the variable is unset) from a loopback-only
server that stops on Ctrl-C; the URL it prints is the entry point and the
server writes no files. Pick a run to open its report; pick two to open the
pair page.

The pair page's comparison band shows the paired decode statistics — the
per-pass `decode_tps` series paired by pass index, truncated to the shorter
side, with a paired-t 95% CI and a SIG/noise verdict per category — plus the combined (weighted, each side's own
weights) decode, and median deltas for TTFT/ITL
(stream updates when batched), prefill per depth, and the concurrency
medians per level.

The orange banner is always on, for a reason: cross-file comparisons are
**unpaired in time**, so drift between the two runs — thermal, cache-
warmth, minutes or days apart — is indistinguishable from the change under
test. For a verdict: run `betterbench ab`. The mismatch chips next to the
banner — corpus version, sampling, reasoning effort, concurrency mode, host, `--note` values — flag which of the deltas
not to trust (a corpus-version mismatch means the prompts differed, so
every Δ in that page is apples-to-oranges); a phase missing on one side
shows as "not measured", never as zero.

## Authentication

A request goes out unauthorised by default — right for a local vLLM or
llama.cpp server, but wrong once a gateway sits in front of the endpoint.
`--api-key` sends the key as `Authorization: Bearer KEY` on every request,
including the `/v1/models` context probe, which would otherwise 401 and read
as "unknown max context":

```bash
betterbench run --endpoint https://gateway.internal/v1 --model Qwen4 --api-key "..."

# A/B boxes behind two gateways get per-endpoint keys
betterbench ab --endpoint-a https://a.internal/v1 --endpoint-b https://b.internal/v1 \
               --model Qwen4 --api-key-a "$KEY_A" --api-key-b "$KEY_B"
```

The key travels on the wire only: it is never written into the results, so a
`results.json` stays shareable however it was produced. `export
BETTERBENCH_API_KEY=...` fills in for any missing key flag, keeping it out of
history where the flag would otherwise live.

## Staying current

BetterBench checks once a day whether a newer release has been tagged, and
prints a line after the run if so — a benchmark a version behind can be
measuring something the current release already fixed:

```
A newer BetterBench is available: v26.12.1.1 (running 1.0.0) — https://github.com/GGZ14/BetterBench/releases
```

The check runs on a background thread and is finished **before the first
measured request**, so it is never on the wire while a request to the endpoint
under test is being timed. Its answer is cached in
`$BETTERBENCH_HOME/update-check.json` for 24 hours, so the ordinary invocation
makes no network call at all, and every failure — offline, proxied, rate
limited — is silence rather than an error. Switch it off with
`--no-update-check` on any subcommand, or `BETTERBENCH_NO_UPDATE_CHECK=1`.

## What you get

**Single-stream table** — per category: TTFT p50/p99, decode t/s median ± IQR, a weighted
combined score, and a latency pair that depends on what the server actually streams:

- **one token per update** — ITL as tokens/sec (1% low = slowest tokens / median / 99% high
  = fastest), exactly as before;
- **several tokens per update** (speculative decoding — MTP, EAGLE, Medusa, n-gram,
  DFlash2 — or single-token messages that the server flushes several at a time) —
  `update p50 / p99 (ms)` and `tok/update` instead. Messages less than 1 ms apart count
  as one update. Tokens that arrive together
  in one network write have no time *between* them, so BetterBench reports the gap it
  measured rather than inventing a per-token number. p99 is the stutter.

**Reasoning effort** — use `--reasoning-effort none` with `run` or `ab` to ask the
model to skip thinking. Other choices are `minimal`, `low`, `medium`, `high`, `xhigh`
and `max`. Support varies by endpoint. The flag overrides `reasoning_effort` in
the JSON config for every phase and both A/B endpoints. Reports show the requested
level. To use the server default, omit the flag and leave the config value unset
or `null`.

**Reasoning / answer split** — on a thinking model, TTFT is time to the first *thinking*
token, a wait nobody experiences. Where the split is detectable, the report adds the
reasoning share and **TTFA** — time to the first *answer* token — always with the `k/N` runs
it was computed over. A run cut off before `</think>` is recorded as `unknown`, not as an
answer.

**Prompt-processing (prefill) sweep** — prefill throughput (prompt tokens ÷ TTFT) at
increasing input depth (2K → 64K), with a cold prefix cache by default (each pass carries a
fresh nonce; `--prefill-cacheable` deliberately sends the identical prompt to measure
warm-cache reuse instead) and tiny decode, so you see how
prompt processing scales for long-context / RAG / big-file workloads. This sweep is the only
place BetterBench reports prefill throughput: on the short prompts of the single-stream
corpus, TTFT is mostly fixed per-request overhead rather than prefill work, so a per-category
`PP t/s` understates the real figure by more than 2x. That column is gone.

Cold across runs too. The nonce RNG is seeded from OS entropy, so no two invocations send
the same prompt, and a server that keeps its cache warm between runs (a RAM/SSD KV tier) has
nothing to serve back.

**Run length you control** — `--passes N` sets the measured passes per category (default 20)
and `--warmup N` the discarded ones; both override whatever a `--config` file says. `--quick`
is the shorthand for a smoke run — 5 passes after 1 warmup — for checking that an endpoint,
model name and corpus are wired up before you spend an hour on the real thing. Five passes
is too thin a sample to publish or to compare stacks with; the pass count is printed in the
banner and recorded in the report so a quick result can't be mistaken for a full one.

**Concurrency sweep** — aggregate throughput and per-request TTFT/decode percentiles at
increasing load, revealing the throughput/latency knee. Levels 1, 2, 4 and 8 by default;
deeper is a `--config` file away (`"concurrency_levels": [1, 2, 4, 8, 16, 32]`), and
each extra level costs its own pass of `concurrency_requests`.

**Phases you can run one at a time** — `--decode` (single-stream, batch = 1), `--prefill`
(the prompt-processing depth sweep) and `--concurrency` (the load sweep). Naming a phase runs
only the phases named, so re-measuring prompt processing after a kernel change costs the
prefill sweep and nothing else; name several to run several. With none named all three run,
as before. `--prefill` reads no corpus — the sweep builds its own prompts by depth — and a
partial result records which phases it holds, so a prefill-only file can't be mistaken for a
full run.

**A charted HTML report** — every `run` also writes a standalone `.html` beside its
`results.json` (same basename), charting every phase and carrying the full tables underneath.
See [The HTML report](#the-html-report) below. Skip it with `--no-html`, or point it somewhere
else with `--html-out`.

**Paired A/B** — Δ with a 95% confidence interval and a verdict that **refuses to call a
winner inside the noise band**:

```
Decode throughput (B vs A)
- Δ = +1.34%  (95% CI [+0.91%, +1.77%])
- B is 1.34% faster — SIGNIFICANT
```

## The HTML report

Each `betterbench run` saves an offline HTML report alongside the JSON results.
To refresh the layout of a saved run, use `betterbench report results/qwen4.json --html`.
The report includes its charts, styles and data in one file.

**[Open the interactive Qwen4 example](https://htmlpreview.github.io/?https://github.com/GGZ14/BetterBench/blob/main/docs/example-report.html)** · [View the HTML source](docs/example-report.html)

The header shows the model and run settings. BetterBench does not detect hardware,
because it usually runs on a different machine from the inference server. To record
the server hardware, add a note such as `--note server_gpu="2 × H100"`.
Re-rendering preserves the original run metadata.

When enough measurements are available, the summary highlights the fastest
category and the highest total throughput observed. The small charts beside the
headline numbers show how individual workloads, request counts or prompt lengths
contributed to those results.

### Inspect individual passes

The dashed line marks the weighted decode score. Each dot below a bar represents
one pass. Hover over a row to see the range, interquartile range (IQR) and
coefficient of variation (CV). In this example, file edits ranged from **305.4 to
534.1 tok/s** across five passes, so the median alone hides substantial variation.

<p align="center">
  <img src="docs/img/qwen4-report-tooltip.png" width="640"
       alt="Qwen4 file-edit tooltip showing a median of 419.1 tok/s, an IQR of 47.1 and a CV of 19.5% across five passes.">
</p>

### Compare throughput and wait time

Read the two charts together. At eight concurrent requests, this run reached
**861.9 tok/s** in total. Median time to first token was **66.7 ms**, while
the 99th percentile was about **395 ms**. With 48 requests at that level, a
single slow response can move the tail considerably.

![Qwen4 total throughput rises as the median rate per request falls. The gap between median and p99 time to first token widens from one to eight concurrent requests.](docs/img/qwen4-report-concurrency.png)

### Check longer prompts

The prefill chart plots median prompt processing speed against target input
length. Hover over a point to compare the target with the actual token count.
The shaded band spans the 1% low to the 99% high.

![Qwen4 prefill at target lengths from 2K to 64K tokens. Median throughput peaks near 15,000 tok/s at 8K.](docs/img/qwen4-report-prefill.png)

### Read the full numbers

Expand **Full numbers** for exact values and a view of the spread behind each
median. This run includes single-stream results, the concurrency sweep, the
reasoning and answer split, and the prefill sweep. A dagger (`†`) flags a
percentile with too few observations to estimate the tail reliably.

![Qwen4 tables with individual observations, median markers, sample-size warnings and counts of runs that never reached an answer.](docs/img/qwen4-report-tables.png)

### Switch themes or print

The report opens in dark mode. Select the sun icon at the top right for light
mode, or the moon to switch back. Printing uses a light background automatically.

![The Qwen4 report in light mode with the same headline metrics and paired category charts.](docs/img/qwen4-report-overview.png)

## Why it can see 1%

Raw run-to-run noise on real stacks is commonly 3–8% — enough to bury a 1% signal. BetterBench
controls for it (see [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md)):

- **Paired, interleaved A/B** on the same warm box → the CI is on the *difference*, cancelling
  thermal/cache drift.
- **Greedy + fixed seed** (A/B default) → identical token counts, no sampling variance.
- **Unique prompt bodies** → honest prefill. A nonce prefix alone only defeats a
  *prefix* cache; the prefill sweep reshuffles the whole filler every pass, so a
  cache keyed on block content (a per-layer KV LRU) has nothing to hit either.
- **Power analysis / run-to-confidence** → runs until the Δ CI is tighter than your target MDE.
- **Sample-size honesty** → every percentile below `n · tail ≥ 5` is marked `†` and the
  shortfall is recorded in `results.json`. The token-rich gap series is the trustworthy tail;
  a per-run p99 at 20 passes is labelled for what it is.
- **Null-test gate** → the tool proves it can't manufacture a phantom win before you trust it.

## Validate the harness (no GPU needed)

```bash
python tools/self_test.py
# checks timing accuracy against a mock SSE server (known TTFT/ITL)
# and the null A/B test (same endpoint vs itself must report "within noise")

pip install -e ".[dev]" && python -m pytest -q
# gap math under batched streams, the sample-size gate, the A/B sign convention,
# the reasoning split, phase selection end-to-end, and re-rendering a v0.2.3 results file
```

## Corpus

Versioned prompt sets live in [`corpus/v1/`](corpus/v1) (one JSONL per category), spanning an
input×output length grid so prefill-heavy (file-edit, summarize) and decode-heavy (story,
essay) shapes are both represented. Results are only comparable within a `corpus_version`.
See [`docs/CONTRIBUTING_PROMPTS.md`](docs/CONTRIBUTING_PROMPTS.md) to add prompts.

## License

Apache-2.0.
