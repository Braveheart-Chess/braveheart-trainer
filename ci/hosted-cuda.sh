#!/usr/bin/env bash
# One disposable GitHub-hosted CPU runner. No publisher credentials or registry write.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
python3 -B scripts/managed/hosted.py preflight
work=$(mktemp -d "$RUNNER_TEMP/trainer-cuda.XXXXXXXX")
export CUDA_BASE_DIR="$work/base" TRANSFER="$work/jaws-gpu-transfer"
TRANSFER_SHA256=$(python3 -B scripts/managed/hosted.py client-pin)
export TRANSFER_SHA256
export GIT_TERMINAL_PROMPT=0 GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
export DOCKER_CONFIG="$work/docker" CARGO_HOME="$work/cargo" RUSTUP_TOOLCHAIN=1.100.0
mkdir "$DOCKER_CONFIG" "$CARGO_HOME" "$CUDA_BASE_DIR"
# Fetch only public inputs. Stop before compilation on any identity mismatch.
python3 -B scripts/managed/hosted.py prepare "$work"
rustup toolchain install "$RUSTUP_TOOLCHAIN" --profile minimal --no-self-update
for manifest in Cargo.toml trainer/Cargo.toml; do
  cargo fetch --locked --target x86_64-unknown-linux-gnu --manifest-path "$manifest"
done
(
  git clone --quiet --depth 1 --branch v0.16.0 https://github.com/Jaws-Platform/worker.git "$work/worker"
  cd "$work/worker"
  test "$(git rev-parse HEAD)" = d6308c74e948076b36ca21036ad8bb3749b84fbf
  export GOTOOLCHAIN=go1.27.5 CGO_ENABLED=0 GOOS=linux GOARCH=amd64 GOENV=off GOWORK=off
  go build -trimpath -buildvcs=false -mod=readonly -o "$TRANSFER" ./cmd/jaws-gpu-transfer
  printf '%s  %s\n' "$TRANSFER_SHA256" "$TRANSFER" | sha256sum --check --strict
)
skopeo copy --preserve-digests "docker://$CUDA_RUNTIME" "oci:$CUDA_BASE_DIR/layout:runtime"
python3 -B scripts/managed/hosted.py base "$work"
# docker-container supports the OCI exporter independently of the runner's image store.
builder="trainer-${work##*.}"
builder=$(printf '%s' "$builder" | tr '[:upper:]' '[:lower:]')
docker buildx create --name "$builder" --driver docker-container --driver-opt "image=$BUILDKIT_IMAGE" --bootstrap
trap 'docker buildx rm "$builder" >/dev/null' EXIT
export BUILDX_BUILDER="$builder" CUDA_PATH="$work/toolkit" PATH="$work/toolkit/probe/bin:$PATH"
export CARGO_NET_OFFLINE=true GIT_ALLOW_PROTOCOL=file
export RUSTFLAGS="--remap-path-prefix=$work=/trainer-build --remap-path-prefix=$PWD=/trainer"
export TRAINER_CPU_BUILD=1
bash ci/build-managed-image.sh "$work/out" >"$work/private-build.log" 2>&1 || {
  echo "Managed image build failed. No build output will be uploaded." >&2
  exit 1
}
python3 -B scripts/managed/hosted.py seal "$work"
