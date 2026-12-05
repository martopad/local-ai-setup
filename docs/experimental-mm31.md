# MM31 (MiniMax M3.1 Flash): experimental

DS41 (DeepSeek V4.1 Flash) is the supported model of this repository. MM31, the MiniMax M3.1 Flash EXL3 pair on the two Strix Halo
nodes, lives on this branch (`experimental/mm31`) and is **not** maintained to the same standard.

| Part | Where |
|---|---|
| Engine wiring (launchers, images, model fetch) | `ansible/roles/strix_mm31/` (gate `strix_mm31_managed`) |
| Catalog, routing and the opencode provider entry | `host_vars/m5ai01.yaml`, `group_vars/all.yaml` |
| Capacity ceilings and the 2-in-flight agent lane | `docs/strix-gtt-capacity-mm31.md` |
| The abandoned hand-rolled (gufo/C3) path | `gufo-mm31-arc/` |

**State.** The pool ran MM31 as a 2-in-flight agent lane (`--slots 2`, cross-turn prefix cache, `--capacity 204800`) on
the published engine's M3.1 module, with the tool-call parser port image.

**Merging.** The branch is built on `main`. Merging it back adds MM31 to the catalog next to DS41.
