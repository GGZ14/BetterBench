# Basalt-bench-compatible BetterBench fixtures

`config/bb-basalt-bench-parity.json` + `config/basalt-bench-corpus/` measure
the three basalt-bench decode fixtures **conv**, **struct** and **prose** through
the OpenAI chat API as a comparable proxy for
`basalt-bench -t conv,struct,prose`. The parity profile keeps the prompt text
unchanged (`unique_nonce: false`) and executes categories in basalt's order
(`conv`, `struct`, `prose`); basalt-bench still sends fixed pre-tokenized prompts
— see the caveats below:

| Category | Prompt | max_tokens | temperature |
|---|---|---:|---:|
| conv | Explain how a B-tree differs from an LSM tree, with a worked example of each. About 600 words. | 1200 | 0.6 |
| struct | Return a JSON array describing eight realistic software deployment checks. Each object must contain check, purpose, expected, and failure_action fields. Return valid JSON only. | 8192 | 0.0 |
| prose | Write an essay on the Odyssey. | 1200 | 0.6 |

Per-prompt `temperature` is a corpus field (`Prompt.temperature`) and overrides
the run temperature; `chat_template_kwargs: {"enable_thinking": false}` matches
basalt-bench's chat-templated prompt with thinking off. Long-output raw
throughput is a separate measurement and is intentionally not part of this
profile.

Example:

```bash
python3 -m betterbench.cli run --no-update-check \
  --endpoint http://127.0.0.1:8080/v1 --model '<your-model>' \
  --corpus config/basalt-bench-corpus --config config/bb-basalt-bench-parity.json \
  --no-html --out results-basalt-fixtures.json
```

## Additive compatibility output

Fresh `run` results include a top-level `compat` object without changing schema 3
or any native BetterBench field. `compat.results` contains one row per fixture
with `test`, `tok_s`, `tokens`, `decode_ms` and the contributing `runs` count;
`compat.weighted` contains the corresponding sums and `Σtokens/Σdecode_ms` rate.
`engine`, `engine_version` and `commit` identify the producing BetterBench tree.
Only successful runs with both token evidence and a positive decode wall enter
these sums. The values are derived from the client HTTP stream, not from
basalt's engine-internal clock, and must not be treated as exact millisecond
parity.

## Remaining caveats (still not identical to basalt-bench)

- BetterBench times the client-side HTTP stream (`client_http_stream`, tunnel
  and client parsing included); basalt-bench reports engine-internal decode
  timing (`decode_ms`, `tok_s`) with speculation statistics. Compare decode
  throughput and ordering, not exact milliseconds.
- Grammar handling differs by fixture and basalt-bench version: the
  inspected tree constrains `conv` with a JSON schema (`--grammar on` by
  default) while `struct` runs unconstrained. BetterBench sends plain chat
  requests for all three. Grammar-constrained output changes decode work.
- basalt-bench sends pre-tokenized chat-templated token IDs from `conv.ids`,
  `struct.ids`, `prose.ids`; BetterBench sends text rendered by the server's
  chat template. Token counts should be checked against `usage.prompt_tokens`.
