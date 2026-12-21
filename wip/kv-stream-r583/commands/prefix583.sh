#!/bin/bash
# prefix583.sh (2026-12-21): stew's per-block build gate for the kv-stream patch set on r583: build each prefix of
# kn/kvs-fold-r583 (patches 1..6 on stew675-r583) with HIP gfx1201 AND Vulkan on, in one build folder (incremental,
# shared ccache). Targets: llama-server, test-backend-ops. -j6, nice 15. One line per prefix in prefix583.log.
set -u
W=$HOME/ml/runs/pr-builds-2026-12-19/kvsprefix; REPO=$HOME/store/code/katalystnord/llama.cpp-kvstream
for i in $(seq 1 360); do pgrep -x ninja >/dev/null || break; sleep 10; done
pgrep -x ninja >/dev/null && { echo "another build still running after 1 h, not starting"; exit 1; }
mkdir -p $W/src
for k in 1 2 3 4 5 6; do
  c=$(git -C $REPO rev-list --reverse stew675-r583..kn/kvs-fold-r583 | sed -n ${k}p)
  GIT_INDEX_FILE=$W/src.index git -C $REPO --work-tree=$W/src read-tree --reset -u $c
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e CCACHE_DIR=/ccache -e CCACHE_BASEDIR=/src -v $HOME/ml/ccache-hip:/ccache -v $W/src:/src:ro -v $W:/w -w /w katalyst/rocm-build:10.2-gfx1201-vulkan bash -c '
R=/opt/rocm/core-10.2
[ -f /w/build/build.ninja ] || nice -n 15 cmake -S /src -B /w/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DGPU_TARGETS=gfx1201 -DAMDGPU_TARGETS=gfx1201 -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DGGML_HIP_NO_VMM=OFF -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DCMAKE_PREFIX_PATH=$R -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang -DCMAKE_BUILD_RPATH="$R/lib" -DCMAKE_INSTALL_RPATH="$R/lib"
nice -n 15 cmake --build /w/build -j6 --target llama-server test-backend-ops' > $W/build-p$k.log 2>&1
  rc=$?
  echo "prefix $k $(git -C $REPO log -1 --format='%h %s' $c | cut -c1-70): rc $rc, errors $(grep -c 'error:' $W/build-p$k.log)"
done
echo "== done $(date +%T)"
