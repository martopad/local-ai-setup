# Pool user boundaries and SSH key map (m5ai01 + m5ai02)

Two user contexts on each pool box, with **separate SSH keys per context** on the
desktop (`/home/USER/.ssh/keys/`):

## Accounts

| Account | uid | Login | sudo | Owns / responsible for |
|---|---|---|---|---|
| `root` | 0 | key-only (`root.key`, both boxes) | n/a | bootstrap, forensics, root-store podman, portage, kernel/GRUB, sshd, key management |
| `prod` | 1001 | key-only, **per-box key** | **none on either box** (verified 2026-11-17) | prod-store podman, launcher scripts, llama-swap user unit, `/home/prod` (models, images, launchers) |

Notes:
- `prod` is a dedicated key-only service account: no password login, no sudo on
  m5ai01 **or** m5ai02. Anything requiring privilege escalation (portage, GTT
  config, root-store podman, chown of root-owned files) goes through the root
  path — either root SSH (`root.key`) or, on-box, `sudo -u prod` from root to
  *enter* the prod context.
- The desktop key dir also holds a shared `prod` key: it is **not** authorized on
  either box — the per-box keys are the only prod login path.

## Key map

| Desktop key | Auths as | Target |
|---|---|---|
| `~/.ssh/keys/root.key` | `root@` | m5ai01 **and** m5ai02 (one key, both boxes) |
| `~/.ssh/keys/prod-m5ai01` | `prod@` | m5ai01 only |
| `~/.ssh/keys/prod-m5ai02` | `prod@` | m5ai02 only |

The (private) Ansible inventory encodes the prod connections
(`ansible_user: prod` + per-box `ansible_private_key_file`). Key paths are
your own: see `docs/ssh-config.example` for host aliases.

### Box-to-box keys (peer relay paths)

| Holder | Key file | Reaches | Note |
|---|---|---|---|
| prod@m5ai01 | `/home/prod/.ssh/id_ed25519_m5ai02` | `prod@m5ai02` | pubkey registered in m5ai02's prod `authorized_keys` |
| prod@m5ai02 | `/home/prod/.ssh/id_ed25519_m5ai01` (= desktop `prod-m5ai01`) | `prod@m5ai01` | the desktop's `prod-m5ai01` pubkey is already registered on m5ai01's prod; added to m5ai02 2026-11-17 |
| root@m5ai02 | `/root/.ssh/id_ed25519` | `root@m5ai01` | the root relay leg (dspark/upstream image relays); NOT authorized for `prod@m5ai01` |

Bulk relay convention: run the rsync **on the source box** (it cannot address
two remote endpoints from the desktop). Prefer the prod→prod leg so relayed
files land `prod:prod`-owned; if the root leg is used, `chown prod:prod` the
landing files afterward (root-created artifacts are root-owned).

## Boundary rules — which context runs what

| Operation | Context / command form |
|---|---|
| Root-store podman (`load`/`save`/`prune`/`images`) | root: `ssh -i .../root.key root@m5ai0X 'podman ...'` |
| Prod-store podman, launchers, llama-swap user unit | prod: `ssh -i .../prod-m5ai0X prod@m5ai0X '...'` |
| Portage / kernel / GRUB / sshd | root only |
| chown of `/home/prod` files (root-created artifacts) | root: `chown prod:prod ...` (see ownership pitfall) |

## Gotchas (hard-won)

1. **Verify prod-store containers from the prod context.** Root's `podman ps`
   queries the root store and silently shows nothing for prod-store containers —
   checking a prod-launched rank via root SSH gives a false negative. Use the
   prod key.
2. **prod's podman is rootless and env-sensitive.** Entering the prod context
   from root (`sudo -u prod`) leaks root's environment and breaks prod podman
   unless you pass `HOME=/home/prod XDG_RUNTIME_DIR=/run/user/1001`.
   Logging in **as** prod via its key is clean by construction (logind session):
   `HOME=/home/prod`, `XDG_RUNTIME_DIR=/run/user/1001` are set, cwd is
   `/home/prod` — no env acrobatics, no `/root`-cwd background-shell deaths.
3. **Ownership boundary.** Files created through root SSH land root-owned.
   Prod-side consumers (ansible prod-connection tasks, the PLE reclaim check,
   launcher log writes) need `prod:prod` — chown across the boundary after any
   root-side staging.

## Stale-comment fix

the m5ai01 inventory comment historically said "become tasks
(portage, GTT config) go through prod's NOPASSWD sudo" — that was never true on
m5ai02 and is also wrong on m5ai01 (no sudo on either box, verified
2026-11-17). System/become work goes through the root path.
