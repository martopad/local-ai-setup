# opencode-sandbox: the userland opencode runs in under opencode-pod (rootless podman).
# opencode itself is NOT in the image: the host's install is mounted read-only at run time,
# so host upgrades apply without a rebuild. The binary is glibc-linked, hence Debian.
#   podman build -t localhost/opencode-sandbox:1 -f Containerfile .
FROM docker.io/library/debian:trixie-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash ca-certificates coreutils curl diffutils file findutils git gzip jq less make patch \
      procps python3 python3-pip python3-venv ripgrep sed tar unzip xz-utils \
 && rm -rf /var/lib/apt/lists/*
ENV LANG=C.UTF-8
