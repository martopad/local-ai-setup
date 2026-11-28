# gufo-mm31-arc — archived MiniMax-M3.1-Flash-on-gufo work (ABANDONED path)

Everything in this folder belongs to the **gufo/C3 hand-rolled path** for getting
MiniMax-M3.1-Flash running on the 2-box Strix Halo pool. That path was **abandoned on
2026-11-15**: the pool now runs the published **strix-halo-engine-lab** M3.1 module
(EXL3 3.06bpw, 2-rank TP2 over USB4 STREAM, `localhost/strix-mm31:gfx1151`) instead,
and the on-box gufo C3/q3 artifacts were cleaned up (508 GB reclaimed).

This is kept only as a reference archive. Do not build or deploy from here.

## Contents

| File / dir | What it was |
|---|---|
| `mm31-src-minimax_m3/` | The gufo C++ extension source tree (runner, GPU encoder/kernels, session C-ABI, graph arena, TCP transport, provider). The hand-written HIP kernels that fought the C3 numeric bugs (expert scales, swigluoai, RMSNorm, missing causal mask, transposed RoPE, undersized `b_exp` arena). |
| `mm31-src-minimax_m3.zip` | Zipped copy of the above (51 KB, 23 files) — same content, made for transfer. Redundant with the dir. |
| `mm31-sync.sh` | Checksum-rsync pipeline that pushed the local `mm31-src-minimax_m3/` tree to the m5ai02 build box and relayed the binary to m5ai01. |
| `ggml_dequant_ref.hpp` / `.cpp` | Trusted GGUF dequant reference pulled from the core, used to verify the C3 Q4_K/Q8_0 dequants were bit-exact. |
| `mm31-c3-scale-tensor-dump.txt` | Decisive evidence dump: 342 C3 per-tensor expert `.scale` / `.input_scale` names (F32[128] ≈ 6.5e-05), spanning blk.3–blk.59 × gate/up/down. Confirmed the expert-scale fix. |
| `M3.1-pool-handoff.md` | Self-contained handoff written for a remote-model consultation (gufo/C3 state, diagnostics, option space). |
| `M3.1-pool-handoff_FROM_REMOTE.md` | The remote model's response: identified the 9 kernel defects (missing causal mask, KV-cache reads, router race, RoPE pairing, etc.) that guided the later kernel fixes. |

## Why it was abandoned
The hand-rolled C3 kernels kept producing numerically-garbled output even after the
expert-scale and activation fixes. A web search then surfaced `hyukudan/strix-halo-engine-lab`,
which had already shipped M3.1-Flash for exactly this 2-node Strix Halo pool three days
after the model released, using EXL3 weights that sidestep the GGUF per-expert-scale bug
entirely. The pool migrated to that engine.

If you ever resume gufo-extension work: the source is `mm31-src-minimax_m3/`, the sync
script is `mm31-sync.sh`, and the C3 dequant/quant reference is in the ggml files. The
gufo dev tree on the boxes is at `/home/prod/gufo-lab` (salvage-only; deletable).
