# Changelog

## Unreleased

### Added

- **Measurement provenance (results schema 3).** Fresh results carry a
  `measurement` block (timing source, tokenization source per run, and the
  comparability caveat), a full 64-hex `corpus_hash` over the corpus content
  actually sent, and a code revision that is marked `-dirty` when the tree
  had uncommitted changes. Token-weighted decode aggregates now use the
  same eligible population and `(tokens − 1) / decode wall` definition as the
  per-run rates. Schema ≤2 envelopes remain readable.
- **`--prefill-cacheable`.** The prefill sweep is cold per pass by default;
  this flag deliberately sends the byte-identical prompt on every pass to
  measure warm prefix-cache reuse. Reports show the prefix-cache hit share
  per depth and warn when it dominates.
- **Per-prompt `temperature` in corpora**, plus a basalt-bench-compatible
  conv/struct/prose corpus and profile
  (`config/basalt-bench-corpus/`, `config/bb-basalt-bench-fixtures.json`).
- **`--unique-nonce` / `--no-unique-nonce` and `--chat-template-kwargs`**
  request controls (run and paired A/B).

### Changed

- **The prefill sweep no longer follows `--no-unique-nonce`.** Each prefill
  pass carries a fresh nonce unless `--prefill-cacheable` is set, so the
  sweep measures prompt processing instead of cache lookups even when the
  decode corpus is kept warm. Results schema bumped to 3 (64-hex corpus
  hash and the measurement block required from schema 3).

- **Multi-turn prefix-cache sweep.** `betterbench run --cache` (or
  `--with-cache` to append onto a full run) measures the
  way an agent stresses a prefix cache: each session opens with a long fresh
  context (`--cache-seed-tokens`, default 4096) and then stacks short
  follow-up turns, replaying the full history — including the server's own
  streamed replies — byte for byte on every turn. The report gains a
  per-turn table of prompt tokens, `cached_tokens`, hit share, TTFT and
  **noncached PP t/s** ((prompt − cached) ÷ TTFT, the prefill actually done).
  Turn lengths stay cheap by default; `--cache-reply-tokens 512` models
  agent-length replies. The phase is opt-in and runs last, so the nonce'd
  phases never inherit its warm prefixes.
- **Multiturn mode for the concurrency sweep.** `--concurrency-multiturn`
  replaces single-shot requests with simultaneous conversations — one session
  per level slot, each advancing its own history — which puts eviction
  pressure on the cache between sessions, not just reuse inside one.

### Fixed

- **Prompt-count fallback uses the server's message semantics.** Missing
  `usage.prompt_tokens` now probes `/v1/messages/count_tokens` with the original
  chat messages before trying `/tokenize`; this preserves chat-template and
  literal special-token counts on Basalt. Route availability is cached
  independently; fallback counts are cached only after a permanent count_tokens
  404/405/501, while transient count failures are retried. Integral float
  `input_tokens` values are accepted.
- **Transient tokenize-probe failures no longer disable server tokenization
  for the whole run.** Only HTTP 404/405/501 and a messages-based `/tokenize`
  400 mark the endpoint permanently unsupported; connection errors, timeouts,
  other statuses and malformed 200 responses leave no cache entry and are
  retried on a later request. Positive per-request counts already cached keep
  priority.

## 26.12.2.2

### Fixed

- **Servers that flush single-token messages in bursts now get the
  stream-update gap view.** Some servers send one token per SSE message but
  write two or three messages at once and then pause. BetterBench saw one
  token per message and showed per-token ITL, which turned the microsecond
  gaps inside each burst into 100,000+ tok/s and hid the real pause. Messages
  that arrive less than 1 ms apart now count as one update, so these streams
  show update p50/p99 and about 3 tokens per update. Existing results files
  re-render under the new rule without re-running.
- `betterbench ab` compares the median gap between updates on the same
  basis, so burst timing no longer drives its gap comparison.
- The mock server gains `--burst N` to reproduce this stream shape.


## 26.12.2.1

### Removed

- **Hardware detection.** BetterBench no longer records the local CPU, GPU
  or memory, and reports no longer show a hardware row. Most users run
  BetterBench on a different machine from the inference server, so those
  details described the client rather than the server. Record server
  hardware with `--note`, for example `--note server_gpu="2 × H100"`.
  Hardware stored in older results is ignored, and the pair page no longer
  compares GPU labels. The report header now labels the machine name as
  "Run from" instead of "Benchmark host".

## 26.12.1.1

### Redesigned benchmark reports

- The standalone HTML report opens in a graphite theme with coral and cyan
  charts. Use the theme switch to read it in light mode. Printing uses a
  light background automatically.
- A compact header keeps the model, benchmark host hardware and run settings
  together. When the data supports it, the summary identifies the fastest
  category by median decode rate and the peak aggregate throughput observed
  during the concurrency sweep.
- Headline metrics include miniature charts of the underlying measurements
  when space allows. Shorter captions leave more room for the plots.
- Charts resize with the report, including when a desktop window narrows to
  phone width. Full results tables remain horizontally scrollable.

## 1.0.0

### Changed

- **Reports now show benchmark host hardware.** New runs record the CPU,
  logical CPU count, GPU models and total system memory where available.
  The HTML header groups these above the run settings and headline metrics.
  Markdown reports include the same details. Older runs keep their original
  metadata when rendered on a different machine.
- **The HTML report's charts have been redrawn.** Charts sit in a
  two-column card grid, with captions, legends and plots aligned row for row
  across each pair, and they draw at their real pixel width, so the type stays
  one size from a phone to a wide monitor. Decode throughput and the latency
  chart beside it are now ranked horizontal rows, fastest first, in the same
  category order, with values in a right-hand column. Line charts start at
  zero, carry a value label at the end of each line, and use clean axis steps
  (250 / 500 / 750, compact 10K once an axis reaches it).
- **Every pass is now visible, not only its median.** A thin strip under each
  decode bar places every pass from slowest to fastest, so a category whose
  passes disagree shows it at a glance. The concurrency chart adds the
  per-request median and a slowest-to-fastest request band beneath the
  aggregate line. The `Full numbers` tables gain a `spread` column: a small
  inline range strip (every observation, the IQR once there are four or more,
  a median tick) on one scale per table. The strips are rendered in Python, so
  they read with JavaScript off.

## 0.6.1

**Upgrading:** prefill throughput may read lower again on servers whose KV
cache persists to RAM or SSD. Earlier runs could be served the previous run's
prompts from that cache; that is no longer possible.

### Fixed

- **The concurrency sweep now runs the level it names.** Blocking streams run
  one thread each, so the sweep was bounded by asyncio's default executor —
  `min(32, cpu+4)`, as low as 5 on a small box. A "c16" level silently
  serialised on a 4-core client and the aggregate stopped growing, which reads
  exactly like a server-side knee. The sweep now sizes its own executor to the
  widest level.
- **Prompts no longer repeat from one run to the next.** Every sweep seeded its
  nonce generator with a constant, so each `betterbench run` sent the same
  nonces — and, for the prefill sweep, the same shuffled filler — as the last.
  A cache confined to the server process never noticed, but one that persists
  to RAM or SSD served the previous run's prompts back, inflating prefill
  throughput. Nonce generators are now seeded from OS entropy, always; there is
  no variable to set. The cost is that a run's prompts are no longer
  byte-reproducible, which does not affect token counts or timing.
- **Prefix-cache hits are now recorded and surfaced.** `usage.prompt_tokens_details.cached_tokens`
  is captured per request (`cached_tokens` in `results.json`), and the report
  header warns when a run that claims a cold cache was partly served from the
  server's. Until now a cache-served run was indistinguishable from a real one
  afterwards — the 0.6.0 notes tell you the number *might* be a cache lookup, and
  nothing in the output let you check. Measured on a lane with a persistent disk
  prefix tier: a replayed 48k-token prompt read 6.72 s cold against 0.43 s warm
  (`cached_tokens` 47104), and the file recorded nothing about it. A server that
  does not report the field leaves it `null`, which stays distinct from a
  verified `0`.
- **`--out` pointing at an existing directory now fails loudly.** It used to be
  accepted, write nothing there, and leave the *previous* run's `results.json`
  sitting in that directory looking like this run's numbers.
### Interactive comparison session

`betterbench compare` with no arguments scans every run under `$BETTERBENCH_HOME/runs/` and opens an interactive comparison session — a gallery of all saved runs, each with its timestamp, note chips, and phase; pick two and their pair page opens with a comparison band (paired decode CIs, latency/prefill/concurrency median deltas, combined decode). The session is a loopback-only temporary server — 127.0.0.1, a kernel-picked free port, **Ctrl-C to stop** — and it writes no files of its own; it only reads run directories and serves them.

### The compare band's stat honesty

The band's *decode by category* rows are **paired CIs at 95%** — the per-pass `decode_tps` series paired by pass index, truncated to the shorter side. Latency, prefill, and concurrency deltas are **medians-only**: pass-level series from two uninterleaved runs have no shared trial identity, so BetterBench won't manufacture an interval. A banner on every pair page is always on: cross-file compare is unpaired in time, drift is indistinguishable from the change under test, and the verdict path is `betterbench ab`. Mismatch chips (corpus version, sampling, host, GPU, differing `--note` values) flag *which* deltas not to trust; a phase missing on one side renders "not measured", never zero.

## 0.6.0

**Upgrading:** prefill throughput may read *lower* than it did on 0.5.0, and
that is the point. If your server reuses KV blocks by content — a per-layer
LRU, say — the sweep was being served largely out of that cache and reporting
the result as prompt processing. It no longer can. A drop here is the old
number having been wrong, not a regression in the server. Runs also stop at
concurrency 8 by default, so a 0.6.0 result and a 0.5.0 one will not have the
same set of concurrency rows.

### The concurrency sweep stops at 8

The default levels are `[1, 2, 4, 8]`, no longer `[1, 2, 4, 8, 16]`. Level 16
cost a fifth of the sweep's wall time to answer a question few people ask of a
single box, and the knee it was there to find has usually shown itself by 8.
Put it back — or go further — with `"concurrency_levels": [1, 2, 4, 8, 16, 32]`
in a `--config` file. Results recorded at 16 still render; the report draws the
levels the run actually contains.

### The prefill sweep no longer sends the same text twice

The filler behind the nonce was one paragraph repeated to length, which a
prefix cache could not reuse — its block hashes chain from the start of the
prompt, and the nonce broke the chain — but a cache keyed on block *content*
could reuse almost completely. Measured on Qwen3's tokenizer, an 80k-character
prompt was 918 blocks of 16 tokens with **25 distinct values among them**: a
per-layer LRU over KV blocks hit on essentially every block, within a single
pass and across every pass of the sweep, and the sweep timed cache lookups
instead of prompt processing.

The body is now a fresh random ordering of the same words on every pass — 917
of 917 blocks distinct, nothing shared between passes. Shuffling rather than
inventing text keeps the word multiset, and with it the characters-per-token
ratio, exactly what it was: measured depths move by under 1%, so results
recorded before this change remain comparable. `unique_nonce: false` still asks
for the old byte-identical prompt, for measuring a warm cache deliberately —
which the prefill sweep previously ignored.

## 0.5.0

**Upgrading:** two defaults moved. `run` without `--out` no longer writes
`results/run.json` into the directory you ran it from — it writes into a fresh
`~/.betterbench/runs/<timestamp>-<label>/` instead — and `ab` now saves a file
where it used to only print. A script that reads `results/run.json` from the
working directory should pass `--out results/run.json` explicitly; `--out` has
always won and still does.

### Runs live in `~/.betterbench/runs/`, each in its own versioned directory

`run` (and `ab`, which now saves by default) no longer writes `results/run.json`
into the directory you ran it in. Without `--out`, each run gets its own
directory under `~/.betterbench/runs/` — `$BETTERBENCH_HOME/runs/` when that
variable is set — named `<YYYYMMDD-HHMMSS>-<label>` where the timestamp is when
the run started and the label is the model name (`--name mxfp4-flip` to call it
something else): `results.json` plus the HTML report together, `ab.json` for A/B.
A second run in the same second appends `-2`, so re-running can never overwrite
an earlier result, and `--out PATH` always still wins for scripts. The directory
is allocated once the run clears validation and before it starts measuring, and
its path is printed up front: a run that has nowhere to write fails in its first
second rather than after hours of measurement it can no longer save. `report`/`compare` no longer create a stray
`results/x/` in the working directory.

### Authentication: `--api-key` / `--api-key-a` / `--api-key-b`

Requests went out unauthorised, which is right for a local vLLM/llama.cpp
server but wrong behind a gateway. A key sent on the wire as
`Authorization: Bearer KEY` now authenticates every request — including the
`/v1/models` context probe, which previously would have 401'd and read as
"unknown max context" — and is **never recorded** in the results, so the
JSON stays shareable. `export BETTERBENCH_API_KEY=...` fills in for any
missing key flag, keeping it out of shell history.

### A newer release is announced when there is one

BetterBench now checks once a day whether a newer version has been tagged and
says so after the run, because a benchmark a version behind can be measuring
something the current release already fixed. The check is on a background
thread that is joined **before the first measured request** — it can never be
on the wire while a request to the endpoint under test is being timed — its
answer is cached in `$BETTERBENCH_HOME/update-check.json` for 24 hours, and
every failure is silence rather than an error: it may never be the reason a
benchmark did not run. `--no-update-check` or `BETTERBENCH_NO_UPDATE_CHECK=1`
switches it off.

### `PP t/s` is gone from the single-stream table

The single-stream phase reported a per-category `PP t/s (med)` — prompt tokens ÷ TTFT over the
corpus prompts. On prompts that short, TTFT is dominated by fixed per-request overhead (queue,
tokenize, the first decode step) rather than by prefill work, so the number came out far below
what the server actually does: on the same run, `chat` read 2,021 t/s in the single-stream
table against 4,713 t/s at the 2K depth of the prefill sweep. It was a wrong number in a
table of right ones, so it has been dropped from both the markdown and HTML reports.

The **prefill sweep is unchanged** and remains the place to read prompt processing — cold
prefix cache, synthesised prompts at increasing depth, 1% low / median / 99% high. Nothing
changes in `results.json`: per-run `pp_tps` is still recorded, so older results re-render
under the new layout and no history is lost.

## 0.4.0

### Run one phase at a time

`run` measures three phases — single-stream decode, the prefill depth sweep, the concurrency
sweep — and until now it was all of them or a `--no-*` flag per phase you did not want.
Naming a phase now selects it and only it:

```bash
betterbench run --endpoint ... --model ... --prefill        # prompt processing only
betterbench run --endpoint ... --model ... --decode         # batch = 1 only
betterbench run --endpoint ... --model ... --concurrency    # the sweep only
betterbench run --endpoint ... --model ... --decode --prefill   # both, no sweep
```

With no phase named, nothing changes: all three run, and `--no-prefill` / `--no-concurrency`
work as before. Asking for and switching off the same phase in one command is an error rather
than a silent winner.

- **`--prefill` needs no corpus.** The depth sweep synthesises its own prompts, so a
  prefill-only run no longer exits on a corpus it was never going to read, and skips the
  `/v1/models` context probe when no prefill sweep will use it.
- **A `run_*: false` in a `--config` file is honoured.** `run_concurrency` was overwritten by
  the CLI default on every run, so only `--no-concurrency` could switch the sweep off; the
  config key had no effect. `run_single_stream` joins it as a config field.
- **The report says which phases a result holds.** A partial run's header carries a `phases`
  line, and `passes/cat` — a single-stream number — is dropped from a result with no
  single-stream section instead of describing a phase that never ran.

## 0.3.0

The report now says only what the measurement supports.

### The headline: ITL was wrong on every speculative-decoding server

Through 0.2.3, inter-token latency was derived by multiplying every SSE update gap by one
per-run scalar, `n_chunks / completion_tokens`. Under speculative decoding (MTP, EAGLE,
Medusa, n-gram, DFlash2) several accepted tokens land in one update — they arrived together,
in the same network write, so there is no time *between* them. Applying an average correction
to a chunk-structured distribution keeps the median and destroys both tails.

BetterBench now reports the measured update gap and the tokens per update, and emits no
per-token latency when there is none to emit.

### What moved, and what did not

| metric | changed? |
|---|---|
| `decode t/s`, `total t/s`, `PP t/s`, `TTFT` | **No.** From the server's own `usage` counts over wall clock; they never touched update gaps. Directly comparable to every 0.2.x figure. |
| ITL columns, **one token per update** | Numerically within ~0.2%. 0.2.3 applied a residual sub-threshold rescale even to near-1:1 streams; 0.3.0 reports the raw measured gap. Categories with exactly 1.000 tokens/update are unchanged. |
| ITL columns, **several tokens per update** | **Gone**, replaced by `update p50 / p99 (ms)` + `tok/update`. Every published ITL figure from a speculative rig was an artifact — inflated at the fast end, suppressed at the slow end by the tokens-per-update factor (2.1–7.1× in one archive). |

Old `results.json` files still render: the 0.2.3 scale was a single per-run constant and both
counts were recorded, so the measured gaps are recovered exactly as
`itl_ms × completion_tokens ÷ n_chunks`. No re-running required. `RESULTS_SCHEMA` is now 2.

### Also in this release

- **Sample-size gate wired up.** `enough_samples_for_percentile` was imported and never
  called while three documents claimed under-sampled percentiles were flagged. They are now
  marked `†`, with the shortfall recorded under `sample_gate`. Expect daggers: TTFT p99 fails
  the rule at every pass count the tool offers, and thin categories fail it on the new tail
  metric too — batching by 4× means 4× fewer gap samples.
- **A/B latency row fixed.** It negated the inputs, which made the divisor negative: the `Δ%`
  printed with the opposite sign convention from the decode row directly above it, and the CI
  bounds came out back to front. It also pairs on the measured update gap now, so it works at
  all on a speculative server. The hardcoded `1.0% MDE` and `95% CI` in the A/B report use
  the configured values.
- **Reasoning / answer split and TTFA.** TTFT on a thinking model is time to the first
  *thinking* token. TTFA is the wait a reader feels. A run cut off before `</think>` reports
  `unknown`, never `reasoning_tokens=0, answer_tokens=everything`.
- **`--note KEY=VALUE`.** Image, quant, KV dtype, TP size now travel inside `results.json`.
  `ab` gets an environment block too — it had none.
- **A pytest suite**, and mock-server knobs for tokens-per-update, injected stalls, missing
  usage, reasoning channels and truncation. The batched path was previously untestable.
