# Strix Halo GTT pool and capacity ceilings

Status: **2026-11-18.** Both m5 boxes now run
`ttm.pages_limit=ttm.page_pool_size=33554432` in GRUB. The pool's real ceiling on
this hardware/kernel is **124.44 GiB**, not the 128 GiB the page count implies.
Max **admitted** context (1-in-flight default): **GLM-5.3-Flash 1048576** (the engine's startup budget
check; measured under this GTT; §2–§4 below). **Verified-servable (deployable) ceiling — real queries
driven to the ceiling (§2.3): GLM-5.3-Flash ~371K.** The GLM admission ceiling is admission-only: the runtime
cannot actually serve it (GLM's 4 GiB `MemAvailable` watchdog aborts ~512K).

## 1. How the GTT total is actually set

The iGPU's usable pool (`/sys/class/drm/card0/device/mem_info_gtt_total`) is set by
the kernel cmdline params `ttm.pages_limit` / `ttm.page_pool_size` (pages of 4 KiB),
edited on our boxes via `/etc/default/grub` → `grub-mkconfig` (the `GRUB_CMDLINE_LINUX`
line; active entry = `kernel-7.3.0-rc5-strix-gpu-bosgame-20261111c`):

| state | pages | nominal | actual `mem_info_gtt_total` |
|---|---|---|---|
| pre-2026-11-17 | 30720000 | 117.1875 GiB | 125,829,120,000 B (117.1875 GiB) |
| post-2026-11-17 | 33554432 | 128 GiB | **133,611,266,048 B (124.44 GiB)** |

**The kernel clamps the requested pool to available system RAM.** The boot log says it
outright:

```
[3.682921] amdgpu 0000:c5:00.0: Capping GTT to 127421M to not exceed available system memory
[3.682923] amdgpu 0000:c5:00.0:  127421M of GTT memory ready.
```

127,421 MB ≈ 124.44 GiB = `MemTotal` (133,611,266,048 B). This is AMD's over-count
prevention fix (`torvalds/linux@5e70f68`, "prevents GTT from exceeding the backing
physical RAM"). Community boxes that report a full 128-GiB GTT (e.g. Beelink GTR9 Pro
`mem_info_gtt_total = 137,438,953,472`) were on a different kernel where the clamp did
not apply; under our 7.3.0-rc5-strix-gpu-bosgame kernel, **124.44 GiB is the max a 128 GB
box can expose**.

### The pool is shareable when idle

Per AMD's ROCm Strix Halo guide, GTT allocations are *dynamic and not permanently
reserved* — the OS reclaims the memory the GPU is not actively pinning. Verified on our
pool: pool idle ⇒ `mem_info_gtt_used` = 17 MB, `MemAvailable` ≈ 122 GB (full RAM for
builds). Consequence (standing rule): **build with the pool idle** — a loaded engine pins
~116–125 GB and leaves the OS only ~5–8 GB real; never run a heavy parallel C++ build
concurrently with a loaded engine.

## 2. GLM-5.3-Flash max deployable context (2026-11-18)

After the Option-B GTT bump to 124.44 GiB, the two remaining pool routes were re-probed
for their highest deployable context window. Each probe fires the out-of-band probe
pair (distinct container names + logs, production launchers untouched), watches READY vs
reject, and stops. The pool was idle for every probe.

### 2.1 GLM-5.3-Flash (`strix-glm5-serve`, `--capacity`)

The GLM serve exposes `--capacity C` (KV is allocated EAGER at startup, so a too-big
value fails the startup headroom admission, not OOM mid-run). Production runs
`--capacity 131072`. Probed on the live `:gfx1151` image:

| probe `--capacity` | result | device / rank | headroom (ram / gtt) |
|---|---|---|---|
| 131072 (prod) | **ADMITTED** | 100.94 GiB | 19.7–20.4 / 23.24 GiB |
| 163840 | ADMITTED | 105.81 GiB | 14.3–15.3 / 18.37 GiB |
| 180224 | ADMITTED | 108.25 GiB | 12.0–13.9 / 15.93 GiB |
| 188416 | ADMITTED | 109.47 GiB | 11.1–12.7 / 14.71 GiB |
| 190464 | ADMITTED | 109.77 GiB | 10.5–12.3 / 14.41 GiB |
| **191488** | **ADMITTED — max** | 109.92 GiB | 10.6–12.2 / 14.26 GiB |
| 192512 | rejected | (buffers 110.08) | **WATCHDOG: RAM headroom 3.92 < 4.00 GiB** |
| 194560 | rejected | (buffers 110.38) | **WATCHDOG: RAM headroom 3.56 < 4.00 GiB** |
| 196608 | rejected | (buffers 110.69) | **WATCHDOG: RAM headroom 3.84 < 4.00 GiB** |

**Max deployable `--capacity` = 191488** (the Option-B GTT raised it from 131072).

**Failure mode is the GLM engine's own memory watchdog, not a GTT OOM.** The engine
carries a hard floor: `WATCHDOG ABORT (glm memory): RAM headroom X GiB < 4.00 GiB`
where `RAM headroom = MemAvailable` at the moment the GPU has pinned its full working
set (`gtt 116.54/124.44 GiB used` at 192512). Above ~190K the MTP stage's
`hipMalloc` calibration buffers push pinned GTT to ~116.5–117.1 GiB, squeezing
`MemAvailable` below the 4.00 GiB floor. This is a host-RAM-squeezes-staging constraint, here enforced by an explicit watchdog instead of a raw OOM.
The GTT bump is what bought the 131072 → 191488 gain: pre-bump the headroom math closed
at 131072 (the old 117.19 GiB pool left only ~16 GiB GTT headroom at that size).

### 2.2 1-in-flight boundary map (`--slots 1` / `--http-batch 0`, 2026-11-18)

The pool's deployment defaults to **1 in-flight generation at a time** (the single-user
setup): GLM via `--slots 1`. The ceiling was re-probed at 1 in-flight on the 124.44 GiB GTT:

| model | default-slot ceiling | 1-in-flight ceiling | gate at the ceiling |
|---|---|---|---|
| GLM-5.3-Flash | 191488 | **1048576** (the model's full 1M context) | none — admitted with 24.1 GiB GTT / 20.1 GiB RAM headroom |

Probe ladders: GLM `--slots 1` admitted at 196608 → 262144 → 327680 → 393216 → 458752 →
524288 → 589824 → 655360 → 720896 → 786432 → 917504 → 1048576 (GTT headroom fell only
41.9 → 24.1 GiB across that range; the 1-slot KV curve is much flatter than the 8-slot
one, because the retained per-slot bytes of slots 2..N — ~35 GiB of pinned host RAM at
196608 — are gone).

Why the ceilings move (or don't) when 7 slots are dropped:

- **GLM**: the 4 GiB `MemAvailable` watchdog floor binds *pinned host RAM*. The
  dominant term is the retained per-slot bytes (KV arena + MTP staging) of the
  admitted slots. 8 slots at 196608 pin ~117 GiB of GTT → MemAvailable < 4 GiB →
  reject; 1 slot pins ~84 GiB → ~38 GiB headroom → the boundary walks all the way
  to the model's 1M context.

Probe launchers (out-of-band, production launchers untouched):
`/home/prod/glm5-cap-probe-s1-rank{0,1}.sh`, with the desktop-side driver `glm5-probe-s1.sh`.

### 2.3 Deployable context test — the verified-servable ceilings (2026-11-18)

§2.2 measured what the engine *admits* at launch (the startup budget check).
The final production-readiness step is to fire **real queries** with increasing
context and confirm the deployable shape actually *serves* — recording prefill and
decode per context bracket. Admission is necessary but not sufficient: the runtime
can still reject or stall a request that passed admission.

Method: a per-bracket prompt corpus driven through the production launchers
(1-in-flight default: GLM `--slots 1`), each bracket a real `POST /v1/chat/completions`; prefill/decode
read from the serve receipts. Result: the GLM admission ceiling is **admission-only** — the runtime does not actually serve it.

| model | admitted ceiling (§2.2) | **deployable (verified-servable) ceiling** | the runtime gate that actually binds |
|---|---|---|---|
| GLM-5.3-Flash | 1048576 | **~371K** (372,059-token prompt, http=ok) | the 4 GiB `MemAvailable` watchdog aborts 512K (headroom 3.61 < 4.00 GiB) |

Prefill/decode by context bracket (1-in-flight, warm; tok/s):

| model | 8K | 32K | 128K | top verified bracket |
|---|---|---|---|---|
| GLM prefill | 378 | 390 | 355 | 288 @ 371K |
| GLM decode | 31.8 | 31.4 | 31.1 | 31.7 @ 371K |

Prefill degrades gently with context (GLM 378→288); decode holds (GLM ~30–32).

## 3. FAST binary16 (f16) exchange — closed no-op, 4 context shapes

`STRIX_TP2_EXCHANGE_FMT=f16` (the #697 FAST exchange, opt-in) was A/B'd against the
default f32 at four context shapes, cold first request, 256-token greedy, numerics
gate = smoke answer identity:

| shape | prompt (tokens) | f32 wall | f32 tok/s | f16 wall | f16 tok/s | Δ |
|---|---|---|---|---|---|---|
| 8256 (production) | 7,619 | 17,033 ms | 447 | 17,015 ms | 448 | −0.1% |
| 32768 | 25,139 | 62,143 ms | 404.5 | 62,662 ms | 401.2 | −0.8% |
| 45056 (on-drafter max) | 44,579 | 112,160 ms | 397.5 | 113,453 ms | 392.9 | −1.2% |
| 56320 (off-drafter max) | 53,840 | 138,093 ms | 390.0 | 139,366 ms | 386.4 | −0.9% |

All four shapes: noise. The f16 receipt is confirmed in the serve log on every
f16 arm ("prefill identity tp2-xchg-f16 FAST ... under tp2-xchg-f16-v0"); smoke answer
("91" for 7×13) matched on every arm. **Conclusion: the TP2 prefill exchange stays
pipelined behind compute at every shape we can reach — halving the wire bytes is
invisible; the 40 Gbps USB4 link is nowhere near saturated. Hypothesis closed; no
cutover value.** Prefill rate itself falls with context (447 → 390 tok/s, 8K → 56K),
which is compute scaling, not exchange bandwidth.

## 4. What this means for the pool

- The drafter (DSpark) remains a prefill-side no-op and a decode-side net-negative on
  this 2-box USB4 topology (see the DSpark experiment record in project memory #308).
- The deployment now defaults to **1 in-flight** (`--slots 1`). Under that default the *admitted* headroom is
  GLM-5.3-Flash **1048576**. The **verified-servable** ceiling (real queries driven to the top, §2.3) is
  GLM **~371K** — the GLM admission ceiling is admission-only.
- GLM-5.3-Flash: production stays at `--capacity 131072`; under the 8-slot default the
  deployable headroom is **191488** (+47%), and under the 1-in-flight default it extends
  to the model's full 1M context — usable for a long-context GLM lane without a cutover
  decision beyond raising one launcher value. **But the verified-servable ceiling is ~371K**
  (§2.3): the 4 GiB `MemAvailable` watchdog aborts a 512K request at runtime, so the 1M
  admission figure is headroom, not the servable shape.

## 5. Sources

- **AMD ROCm documentation — Strix Halo system optimization** (GTT/TTM semantics,
  "GTT allocations are dynamic and are not permanently reserved", recommended small
  BIOS carve-out + raised TTM limit, `amd-ttm` tool):
  <https://rocm.docs.amd.com/en/latest/how-to/system-optimization/strixhalo.html>
  (7.2 doc revision: <https://rocm.docs.amd.com/en/docs-7.2.0/how-to/system-optimization/strixhalo.html>)
- **Strix Halo HomeLab Wiki — AI Capabilities Overview** (`ttm.pages_limit`/`page_pool_size`
  mechanics, 31457280 = 120 GiB "leaves 8 GiB buffer", deprecated `amdgpu.gttsize`):
  <https://strixhalo.wiki/AI/AI_Capabilities_Overview>
- **dev.webonomic.nl — Setting up unified memory for Strix Halo on Ubuntu**
  (GRUB recipe `ttm.pages_limit=33554432 ttm.page_pool_size=33554432` for 128 GB Halo,
  verification one-liner): <https://dev.webonomic.nl/setting-up-unified-memory-for-strix-halo-correctly-on-ubuntu-25-04-or-25-10>
- **Jeff Geerling — Increasing the VRAM allocation on AMD AI APUs under Linux**
  (grubby variant; `amdgpu.gttsize` deprecation warning):
  <https://www.jeffgeerling.com/blog/2025/increasing-vram-allocation-on-amd-ai-apus-under-linux>
- **Level1Techs — "ROCm can only use half of the unified memory on my Strix Halo"**
  (community confirmation that 128 GB boxes need `ttm.pages_limit`; 31457280 = 120 GB
  working example): <https://forum.level1techs.com/t/rocm-can-only-use-half-of-the-unified-memory-on-my-strix-halo/253152>
- **See Hiong — Running llama.cpp on AMD Strix Halo** (128 GB box configured to
  30,146,560 pages ≈ 115 GiB; GTT/VRAM/TTM layer diagram):
  <https://seehiong.github.io/posts/2026/08/running-llama.cpp-on-amd-strix-halo>
- **ddifofeu — Bosgame Strix Halo 128 GB local-LLM guide** (same BOSGAME board as our
  m5 boxes; 32,505,856-page TTM config running ~100 GiB models):
  <https://github.com/ddifofeu/strix-halo-128gb-llm-guide>
- **botAGI — Strix Halo benchmarks on Beelink GTR9 Pro** (independent 128 GB Strix Halo
  benchmark data; the 128-GTT/`mem_info_gtt_total = 137,438,953,472` data point
  referenced above): <https://github.com/botAGI/strix-halo-llm-benchmarks>
- **Kernel:** `torvalds/linux@5e70f68` — amdgpu GTT cap to backing physical RAM
  (our boot log: "Capping GTT to 127421M to not exceed available system memory").
- **Upstream engine repo — `hyukudan/strix-halo-engine-lab`** (the tree every pool
  engine image is built from):
  - `docs/pair.md` — "Two Strix Halo nodes over USB4": the production pair engines
    (GLM-5.3 TP2).

### Our own evidence (both m5 boxes, 2026-11-17)

- `/proc/cmdline`: `... ttm.pages_limit=33554432 ttm.page_pool_size=33554432`
- `mem_info_gtt_total` = 133,611,266,048 B (was 125,829,120,000 B pre-change)
- `dmesg`: `amdgpu: Capping GTT to 127421M to not exceed available system memory`
- `MemTotal` 130,479,752 kB / `MemAvailable` ≈ 122 GB with the pool idle
- GRUB backups kept: `/etc/default/grub.bak-ttm128`, `/boot/grub/grub.cfg.bak-ttm128`
  (both boxes)

### Our own evidence (deployable-context test, 2026-11-18, §2.3)

- Desktop harness `/tmp/opencode/ctx-test/`: `driver.py` (start pair → ready-gate →
  per-bracket `POST /v1/chat/completions` → stop → idle-verify), `gen.py` (per-bracket
  prompt corpus, capped at 0.90× the engine ceiling so cap-brackets stay admitted),
  `results.jsonl` (the per-bracket receipts: `prompt_tokens`, `prefill_ms`,
  `decode_ms`, `http`, MTP accepted/proposed) and `report.py` (the §2.3 tables).
- Box-side request/response captures: `/home/prod/ctxtest/req_{model}_{label}.json` +
  `resp_{model}_{label}.json`. The GLM 512K/1M `WATCHDOG ABORT (glm memory)` lines are in the per-bracket serve logs on m5ai01/m5ai02.
