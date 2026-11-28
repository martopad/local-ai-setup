# MiniMax M3.1 Flash (mm31): capacity ceilings and the agent lane

These sections come from `docs/strix-gtt-capacity.md`, from before MM31 became experimental. The GTT mechanism, the
124.44 GiB ceiling and the GLM figures are in that document; this file keeps the mm31 measurements.

## 2. mm31 max deployable `--capacity` (the empirical boundary map)

The mm31 serve has no `--context` flag; the context cap is `--capacity`
(default 8256). Admission was probed empirically (fire the pair, watch for READY vs
OOM). Under the new 124.44 GiB GTT, on the parked `strix-mm31:gfx1151-dspark` image
(da51daa0):

| probe | drafter | result | failure mode |
|---|---|---|---|
| 45056 | on | **ADMITTED** (~0.27 GB GTT headroom, session cache auto-off) | — |
| 47104 | on | rejected | host-side `malloc` OOM (drafter staging) |
| 49152 | on | rejected (deterministic, 2×) | `strix-serve: dspark: hipMalloc: out of memory` |
| 49152 | off | ADMITTED (GTT used 116.27 GiB, 8.17 GB headroom) | — |
| 53248 | off | ADMITTED | — |
| 55296 | off | ADMITTED | — |
| **56320** | off | **ADMITTED — off-drafter max** | — |
| 57344 | off | rejected | host-side `malloc` OOM |
| 65536 | off | rejected | host-side `malloc` OOM |

**Max deployable: 45056 with the DSpark drafter (the deployment pattern); 56320 with the
drafter off.**

### Why the boundary is host-side, not GTT-side

At 49152 the pre-drafter load is 116.27 GiB — well under the 124.44 GiB pool — yet the
drafter's `hipMalloc` fails. The binding constraint at ≥47K is **host RAM for CPU
staging**: pinned GTT memory squeezes `MemAvailable` to ~5–8 GB, and the engine's CPU-side
weight/drafter staging (2 GB pinned staging pool + drafter host buffers) then OOMs.
Raising the GTT lifted the device-side headroom but did not lift the host-side ceiling.
Note the drafter's footprint is *not* just its 2.3 GB of weights at high caps — its
device-side allocation grows with the cap (draft KV structures), which is why 49152-on
fails even with 8.17 GB of GTT headroom.


### 3.6 The mm31 agent lane — 2-in-flight, cross-turn prefix cache on by default (2026-11-19)

The mm31 route was cut over from the 1-in-flight 447936 lane (§3.5) to a
2-in-flight **agent lane** so opencode can drive M3.1 as a tool-calling agent on
the pool. Three engine-side facts made this possible, all verified live on the
production launcher (`mm31-swap.sh`, the mmtc image):

- **Structured tool_calls (the parser port).** The live `:gfx1151-upstream` image
  emits MiniMax's native tool-call markers as raw text, so opencode cannot drive
  mm31 as an agent. The `strix-mm31:gfx1151-mmtc` image carries the
  `parse_minimax_m31_output` port (a non-recursive port of the proven vLLM
  `minimax_m3` element parser + the engine's own `to_xml` inverse grammar, adapted
  to `sv::Json`), wired as the mm31 `config.output_parser` + `tool_call_marker`.
  It surfaces the native invoke blocks as structured OpenAI `message.tool_calls`.
  Verified live: a tool request returns `finish_reason: tool_calls` with one
  structured call (`shell`, arg keys `[command]`) and **no** native-marker leak in
  `content`.
- **Cross-turn prefix cache ON by default.** Three launcher-level knobs, set on
  BOTH ranks (the 2-rank peer vote): `--slots 2` (the >=2-slot gate),
  `STRIX_MM_SERVE_PREFIX=1` (chunk-aligned prefix reuse), and
  `STRIX_MM_SERVE_CONVERSATION=1` (parks the conversation so turn >= 2 reuses the
  cached prefix). Only CONVERSATION yields a cross-turn `cached_tokens > 0` hit;
  PREFIX alone reports `prefix_cache:true` but gives `cached_tokens=0` across
  independent turns. Verified live: turn2 `cached_tokens=185`; prefill
  864 → 291 → 244 ms across three cached turns. The separate explicit "session
  cache" stays off (`budget/MemAvailable below one session capture peak`) — that
  is expected; the conversation cache is the one that does cross-turn reuse.
- **The slots=2 OOM ceiling.** slots=2 doubles the per-slot KV arena, so it OOMs
  the serve's `min(MemAvailable, GTT)` budget guard above ~208896 `--capacity`
  (204800 / 208896 READY; 229376 OOMs — binary-searched on this hardware). The
  lane pins `--capacity 204800`, trading the 447936 1-in-flight context for the
  agent capability + the cache. 200K context is ample for the opencode agent loop.
- **Thinking on by default.** mm:think is ON by default (the engine template
  default); the only model-behavior knob is a single off-toggle
  (`chat_template_kwargs.thinking_mode=disabled`, surfaced as the opencode
  `no-thinking` variant) — fast + concise, no reasoning block.

Rollback: the `:gfx1151-upstream` image + the 1-in-flight 447936 lane (§3.3) are
both intact; reverting the role defaults (image → upstream, `--slots 1`, drop the
two cache envs, `--capacity 447936`) restores the old shape without an image rebuild.


### Our own evidence (mm31 agent lane, 2026-11-19, §3.6)

- mmtc image: `localhost/strix-mm31:gfx1151-mmtc` — the upstream engine + the
  `parse_minimax_m31_output` tool-call parser port (built separately on each box,
  prod-owned build context `/home/prod/strix-img-mm31-mmtc/`; the live
  `:gfx1151-upstream` tag is never retagged). m5ai01 tag `568f0a67`, m5ai02 tag
  `9f56dc04`.
- Production launcher smoke (`/home/prod/mm31-prod-smoke.sh` on m5ai01, fires the real
  `/home/prod/mm31-swap.sh`): READY line `slots 2 context 204800` +
  `prefix reuse on (STRIX_MM_SERVE_PREFIX=1 on both ranks)` + `conversation cache on
  (STRIX_MM_SERVE_CONVERSATION=1 on both ranks)`; a tool request → `finish_reason:
  tool_calls`, 1 structured call, no native-marker leak in `content`; a 2-turn
  conversation → turn2 `cached_tokens=185` (prefill 864 → 291 → 244 ms). Evidence in
  `/home/prod/mm31-swap.log` (m5ai01) + `/home/prod/mm31-np-rank1.log` (m5ai02).
- slots=2 OOM ceiling binary-search: 204800 / 208896 READY; 229376 / 245760 OOM
  (`strix-serve: malloc: out of memory`, the serve's `min(MemAvailable, GTT)` budget
  guard — not a kernel OOM, both boxes idle at ~121 GiB host RAM). Isolation: slots=2
  alone OOMs even without the cache envs, so the ceiling is the slots=2 allocation
  itself, not the prefix cache.
- Tool-call parser reference (the logic the port reuses): vLLM
  `vllm.parser.minimax_m3` / `minimax_m3.rs` and llama.cpp PR #24523 — the MiniMax M3
  grammar (a namespace marker prefixing each structural tag; a tool-call block wrapping
  one or more `invoke` tags; each invoke has a `name` attribute + param-as-tag children,
  nested children = object, repeated `item` children = array).
