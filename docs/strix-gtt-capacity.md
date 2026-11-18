# Strix Halo GTT pool and capacity ceilings

Status: **2026-11-18.** Both m5 boxes now run
`ttm.pages_limit=ttm.page_pool_size=33554432` in GRUB. The pool's real ceiling on
this hardware/kernel is **124.44 GiB**, not the 128 GiB the page count implies.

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

## 2. FAST binary16 (f16) exchange — closed no-op, 4 context shapes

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

## 3. What this means for the pool

- The drafter (DSpark) remains a prefill-side no-op and a decode-side net-negative on
  this 2-box USB4 topology (see the DSpark experiment record in project memory #308).

## 4. Sources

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

### Our own evidence (both m5 boxes, 2026-11-17)

- `/proc/cmdline`: `... ttm.pages_limit=33554432 ttm.page_pool_size=33554432`
- `mem_info_gtt_total` = 133,611,266,048 B (was 125,829,120,000 B pre-change)
- `dmesg`: `amdgpu: Capping GTT to 127421M to not exceed available system memory`
- `MemTotal` 130,479,752 kB / `MemAvailable` ≈ 122 GB with the pool idle
- GRUB backups kept: `/etc/default/grub.bak-ttm128`, `/boot/grub/grub.cfg.bak-ttm128`
  (both boxes)
