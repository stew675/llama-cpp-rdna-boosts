#!/bin/bash
# prefix4-reconf.sh (2026-12-21): prefix 4 of kn/kvs-fold-r583 again with a fresh cmake configure. prefix583.sh
# configured once, and ggml-hip globs ggml-cuda/*.cu at configure time, so patch 4's new .cu files (no CMake change)
# were not in the build. Waits for the running build first.
for i in $(seq 1 720); do pgrep -x ninja >/dev/null || pgrep -f "[a]fter-prefix.sh" >/dev/null || break; sleep 10; done
W=$HOME/ml/runs/pr-builds-2026-12-19/kvsprefix; REPO=$HOME/store/code/katalystnord/llama.cpp-kvstream
c=$(git -C $REPO rev-list --reverse stew675-r583..kn/kvs-fold-r583 | sed -n 4p)
GIT_INDEX_FILE=$W/src.index git -C $REPO --work-tree=$W/src read-tree --reset -u $c
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e CCACHE_DIR=/ccache -e CCACHE_BASEDIR=/src -v $HOME/ml/ccache-hip:/ccache -v $W/src:/src:ro -v $W:/w -w /w katalyst/rocm-build:10.2-gfx1201-vulkan bash -c '
R=/opt/rocm/core-10.2
nice -n 15 cmake -S /src -B /w/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON -DGPU_TARGETS=gfx1201 -DAMDGPU_TARGETS=gfx1201 -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DGGML_HIP_NO_VMM=OFF -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DCMAKE_PREFIX_PATH=$R -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang -DCMAKE_BUILD_RPATH="$R/lib" -DCMAKE_INSTALL_RPATH="$R/lib" >/dev/null
nice -n 15 cmake --build /w/build -j6 --target llama-server test-backend-ops' > $W/build-p4b.log 2>&1
rc=$?
echo "prefix 4 (fresh configure) $(git -C $REPO log -1 --format=%h $c): rc $rc, errors $(grep -c 'error:' $W/build-p4b.log)"
