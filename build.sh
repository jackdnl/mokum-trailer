#!/usr/bin/env bash
# Run in a new directory. No files are installed globally.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
dest=${1:-bloodshot}
rev=5de403854dd238a0c7e8acc22bc5391adccbd67c
mkdir "$dest"
cd "$dest"
git init -q
git remote add origin https://github.com/anomalyco/bloodshot.git
git fetch --depth 1 origin "$rev"
git checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$rev"
git apply --check "$root/engine/look.patch"
git apply "$root/engine/look.patch"
cp -R "$root/engine/src/." src/
if [[ $(uname -s) == Linux ]]; then
    export WGPU_HOME="${WGPU_HOME:-$HOME/.local/opt/wgpu-29}"
    export BLOOD_CC="${BLOOD_CC:-$root/tools/wgpu-cc}"
fi
./scripts/bloodshot setup
./scripts/bloodshot build mokum_film
