# fsagent — a minimal coding-agent harness for a local 30B model

**Stack:** Python 3.11+ (structured for a later Rust port) · llama.cpp `llama-server` · local GGUF 30B · coding agent (read / search / edit / shell).

---

## 1. The thesis

A 30B model is not a small Claude. The bottleneck is **not** reasoning quality and it is **not** raw tokens/sec — it is that a small model produces *structurally invalid work* under load: malformed tool arguments, edits that don't apply, and a collapse in coherence past ~30k context.

So the harness is not a thin pipe to the model. Its job is to **make the model's job structurally impossible to get wrong**:

| Failure mode | Harness answer |
|---|---|
| Malformed tool call JSON | Grammar-constrained decoding (GBNF) — invalid tokens are never sampled |
| Edits that don't apply | Line-anchored edits, not exact-string match; never require reproducing source text |
| Coherence collapse in long context | Hard result truncation + aggressive compaction; keep working context under ~25k |
| Re-reading the same file forever | Read-cache with "unchanged since you read it" responses |
| Infinite tool loops | Turn budget + repeat-call detection |
| Slow turns | Byte-stable prompt prefix so llama.cpp's KV cache hits every turn |

Everything below follows from that table.

---

## 2. Performance model

Wall-clock per task:

```
total ≈ Σ_turns ( TTFT + output_tokens / throughput + tool_exec_time )
```

Design targets to hold, in priority order:

1. **Output tokens per turn** — the dominant cost. Generation is serial. An agent that rewrites a 600-line file to change one line burns ~15s emitting it. Line-anchored edits keep the median tool call under 100 output tokens.
2. **TTFT ≈ cache hit rate** — a warm prefix is ~100ms; a cold 20k-token prefix is seconds. This is entirely under our control (§4).
3. **Turn count** — each turn is a full serial round trip. Reduce with sharper tools and parallel tool calls, not with a bigger model.
4. **Context length** — attention cost grows with context. Turn 40 is genuinely slower than turn 3 at equal output.

Do not optimize any of these by guessing. Phase 0 builds the measurement first.

---

## 3. Model & server

### Candidates to benchmark (do not pick from vibes)

- **MoE 30B-class** (e.g. Qwen3-30B-A3B family) — few active params per token means very high tok/s. Usually the right default for an interactive agent.
- **Dense 32B coder** (e.g. Qwen2.5-Coder-32B class) — better single-shot edit quality, ~3–5× slower per token.

Benchmark both on the §8 eval suite. Optimize for *task success per wall-clock second*, not either alone.

### Quantization

Start at **Q5_K_M or Q6_K, not Q4**. Structured/constrained output degrades faster under quantization than prose does — Q4 measurably raises tool-argument error rates. Only drop to Q4_K_M if VRAM forces it, and re-run the eval when you do.

### Server invocation

```bash
llama-server \
  --model models/agent-30b-Q5_K_M.gguf \
  --ctx-size 32768 \
  --n-gpu-layers 999 \
  --parallel 1 \
  --cache-reuse 256 \
  --host 127.0.0.1 --port 8080
```

Notes:
- `--parallel 1` is deliberate. Multiple slots evict each other's KV cache; one long-lived session slot is what we want.
- Flag names drift between llama.cpp releases — verify against `llama-server --help` for your build and pin the commit in `README`.
- **Use `/completion`, not `/v1/chat/completions`.** The chat endpoint applies a server-side chat template and hides prompt construction from us. We need byte-level control of the prompt for cache stability (§4) and for validating the Rust port (§9). Send `cache_prompt: true` and our own fully-rendered prompt string.

---

## 4. Prompt architecture — the cache contract

The prompt is **three zones, strictly append-only**:

```
[ STATIC PREFIX ]  system prompt + tool schemas + tool-use protocol   ← never changes after boot
[ SESSION PREFIX ] repo root, language, build/test commands           ← written once at session start
[ TRANSCRIPT ]     turn 1 … turn N, appended, never edited            ← grows
```

**Invariants (these are the whole ballgame — enforce them in tests):**

1. No timestamps, no clock, no `cwd`-that-changes, no random IDs anywhere in the static prefix.
2. Tool schemas are serialized in a fixed, sorted order. Adding a tool is a restart, not a hot change.
3. Earlier transcript turns are **never** rewritten, reordered, or re-truncated. Once bytes are in the prompt they are immutable.
4. Compaction (§6) is the *only* sanctioned cache-invalidating event. Treat it as expensive and log it.

A `test_prefix_is_byte_stable` test that boots the harness twice and asserts identical prefix bytes catches ~every accidental regression here.

### Tool-use protocol

Do not fight the model's native chat template — but do own it. Render our own prompt using the model's expected special tokens, and represent tool calls as a single fenced block:

```
<tool_call>
{"name": "read_file", "arguments": {"path": "src/main.py", "offset": 1, "limit": 200}}
</tool_call>
```

The grammar (§5) guarantees this block is well-formed. Tool results come back as a matching `<tool_result>` block with a `tool_call_id`.

---

## 5. Grammar-constrained decoding

This is the single highest-leverage feature and the main reason for choosing llama.cpp.

Build one GBNF grammar at startup as a union over all tools:

```
root        ::= text | toolcall
toolcall    ::= "<tool_call>\n" ( read-call | search-call | edit-call | write-call | shell-call ) "\n</tool_call>"
read-call   ::= "{\"name\": \"read_file\", \"arguments\": {\"path\": " string
                ( ", \"offset\": " integer )? ( ", \"limit\": " integer )? "}}"
...
```

- Generate the grammar **from the same schema objects** the dispatcher uses. One source of truth; a schema change can never desync grammar from validation.
- Literal key names and punctuation are baked into the grammar as terminals — the model does not spend tokens or reliability budget "remembering" JSON syntax.
- Keep a `text` branch so the model can still reason in prose and produce a final answer.
- `grammar.py` is a **pure function**: `list[ToolSchema] -> str`. Golden-file tested. Ports to Rust verbatim.

Expected effect: tool-call parse failures go from a routine occurrence to ~zero. Budget a day for this; it pays for itself immediately.

---

## 6. Tools

**Six tools. Resist adding a seventh.** Small models degrade noticeably as the tool menu grows — each additional tool costs prefix tokens *and* selection accuracy.

| Tool | Signature | Notes |
|---|---|---|
| `read_file` | `(path, offset?, limit?)` | **Always returns line-numbered content.** Default 200 lines. Truncation states the range and remaining line count. |
| `search` | `(pattern, path?, glob?)` | ripgrep subprocess. Cap at 50 matches with `file:line:text` output. |
| `list_dir` | `(path, depth?)` | Depth-capped, respects `.gitignore`. |
| `edit_file` | `(path, start_line, end_line, new_text)` | **Primary edit path.** See below. |
| `write_file` | `(path, content)` | New files only. Refuses to overwrite an existing path. |
| `shell` | `(cmd, timeout?)` | Timeout default 30s. Output capped at 4k chars, head+tail on overflow. |

### The edit tool is the crux

Exact-string find/replace (what large models use) is the wrong choice here: it requires the model to reproduce source text byte-for-byte including indentation, and a 30B drifts on whitespace constantly. Unified diffs are worse — small models are bad at line arithmetic.

**Use line-range replacement**, paired with the line-numbered `read_file`. The model only has to emit the *new* text plus two integers it read directly off the screen.

Hardening, in order of importance:
1. **Staleness check** — reject the edit if the file's content hash changed since the model last read it. Error message tells it to re-read.
2. **Echo-back** — on success, return the edited region ±5 lines of context, re-numbered. The model self-verifies without a second `read_file` call. This kills a whole class of round trips.
3. **Fallback matcher** — if `start_line`/`end_line` don't bracket sensible content, fall back to fuzzy-matching `new_text`'s leading anchor line, whitespace-normalized, and require a *unique* match. Ambiguous → error, never guess.
4. **Auto-indent repair** — if the replacement's base indentation is uniformly off from the replaced region's, correct it and note the correction in the result.

Every tool error message is written **for the model, not for a human log**: state what was wrong and what to do next, concretely. Error text is prompt engineering; treat it as such.

---

## 7. The loop

```
build_prompt(state) -> generate(grammar) -> parse -> policy_check -> dispatch -> append_result -> repeat
```

Controls, all cheap and all necessary:

- **Turn budget** — hard cap (default 40). On exhaustion, force a final-answer generation with the tool grammar branch disabled.
- **Repeat detection** — hash `(tool, args)`. Identical call twice in a row → inject a corrective result rather than executing. Three times → abort turn.
- **Parallel tool calls** — allow the grammar to emit a list of independent read-only calls (`read_file`, `search`, `list_dir`) in one block; execute concurrently. Mutating tools (`edit_file`, `write_file`, `shell`) are always serial and always alone. This is the cheapest turn-count win available.
- **Permissions** — a small `policy.py`: read-only tools auto-approve; `write_file`/`edit_file` auto-approve inside the repo root and refuse outside; `shell` matched against an allowlist of prefixes, otherwise prompts. Keep it a pure predicate `(tool, args) -> Allow | Deny | Ask` so it ports and tests trivially.

### Context management

- Truncate every tool result at ingestion — never let a raw 5k-line file into the transcript.
- Track a read-cache: if the model re-reads an unchanged file, return `unchanged since your read at turn N` instead of the bytes.
- **Compaction** at ~60% of `ctx-size`: summarize turns `1..N-6` into a structured block (goal, files touched, decisions made, current state), keep the last 6 turns verbatim. Log it loudly — it is the one deliberate cache flush.

---

## 8. Evals — build this in Phase 0, not at the end

Without this you cannot tell whether a prompt change helped, and you will spend weeks tuning on vibes.

`evals/tasks/` — 20–30 small tasks on fixture repos, each with a programmatic checker (a test that must pass, a string that must appear, a file that must exist). Mix: single-file edit, multi-file refactor, "find where X is handled", bug fix from a failing test, add a small feature.

Every run emits:

```
task, success, turns, prompt_tokens, output_tokens, wall_clock_s,
tool_call_parse_errors, edit_apply_failures, cache_hit_ratio, compactions
```

`cache_hit_ratio` and `output_tokens` are the two numbers to watch when tuning speed. `edit_apply_failures` is the one to watch when tuning reliability.

---

## 9. Rust portability rules

Python now, Rust later, without a rewrite-from-scratch. Rules, enforced in review:

- **Pure core, thin I/O shell.** `prompt.py`, `grammar.py`, `context.py`, `policy.py`, and the edit-application logic take data and return data. No file I/O, no network, no clock, no globals. These are the modules that port 1:1.
- **Hand-written JSON schemas** in plain dicts. No decorators, no type introspection, no Pydantic magic to derive them. What you write is what Rust gets.
- **All state in `@dataclass` with explicit JSON serialization.** The transcript is a `list[Event]` of tagged variants — that's a Rust enum. Never a bare dict passed around.
- **No async in v1.** Sync loop, `subprocess` for tools, blocking HTTP. Maps cleanly onto `std::process` + `reqwest::blocking`. Add a thread pool for parallel read-only calls; that's `rayon`/`std::thread` later.
- **No dynamic dispatch tricks** — no `**kwargs` fan-out, no monkeypatching, no runtime class construction.
- **Golden-file tests are the port's acceptance criteria.** `tests/golden/` holds `(state.json → expected_prompt.txt)` and `(schemas.json → expected.gbnf)` pairs. The Rust port is done when it reproduces every golden file byte-for-byte. This turns a risky rewrite into a mechanical, verifiable one — it's the single most valuable thing in this plan.

---

## 10. Layout

```
fsagent/
  plan.md
  pyproject.toml
  fsagent/
    types.py        # Event, ToolCall, ToolResult, SessionState  (pure)
    prompt.py       # state -> prompt string                     (pure)
    grammar.py      # schemas -> GBNF                            (pure)
    context.py      # truncation, read-cache, compaction         (pure)
    policy.py       # (tool, args) -> Allow|Deny|Ask             (pure)
    edit.py         # line-range application + fallbacks         (pure)
    llm.py          # llama-server /completion client            (I/O)
    tools/          # fs.py, search.py, shell.py + registry      (I/O)
    loop.py         # the agent loop                             (orchestration)
    cli.py
  tests/
    golden/         # prompt + grammar fixtures — the port contract
  evals/
    tasks/
    run.py
```

---

## 11. Milestones

**Phase 0 — Measurement (½ day).**
`llm.py` against `/completion`, hardcoded prompt, no tools. Record TTFT, tok/s, and cache behaviour across repeated calls. Confirm `cache_prompt` actually works on your build by timing an identical second call. *Nothing else starts until these numbers exist.*

**Phase 1 — Loop skeleton (1 day).**
`types.py`, `prompt.py`, append-only transcript, one tool (`read_file`), unconstrained parsing. Get an end-to-end turn working. Add `test_prefix_is_byte_stable`.

**Phase 2 — Grammar (1 day).**
`grammar.py` + golden tests. Wire the `grammar` field into `/completion`. Measure the drop in parse errors — this is the first big reliability jump.

**Phase 3 — Full tool set (2 days).**
All six tools. `edit_file` with staleness check, echo-back, fuzzy fallback, indent repair. Model-facing error messages. This phase is where the agent becomes actually useful.

**Phase 4 — Evals (1–2 days).**
20+ tasks with checkers, metrics table, a `make eval` that prints the row. Establish the baseline.

**Phase 5 — Tune against the numbers (ongoing).**
Compaction thresholds, truncation limits, parallel reads, turn budget, system-prompt wording, model/quant comparison. Every change justified by an eval delta, never by intuition.

**Phase 6 — Rust port (when Phase 5 plateaus).**
Port the pure modules against the golden files, then the I/O shell. Re-run the same eval suite and require matching success rates.

---

## 12. Open questions to settle early

- **Which model wins on success-per-second?** Unresolvable without Phase 4. Don't commit hardware or prompt style before it.
- **Does the chosen model reliably use `<tool_call>` framing, or does its native template fight us?** Test in Phase 1; if it fights, adopt its native tool syntax and keep the grammar approach unchanged.
- **Is 32k context enough with compaction?** Likely yes for a coding agent, and a smaller window is faster per token. Revisit only if compactions exceed ~2 per task.
- **Does the model handle parallel tool calls at all?** Some small models can't. If not, drop it — it's an optimization, not a foundation.
