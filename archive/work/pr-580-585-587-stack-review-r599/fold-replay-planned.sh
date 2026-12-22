set -e
cd /home/stew675/promo-chain
declare -A MAP
for f in mmb.cuh mmq-moe-kq-f16.cu mmq-moe-kq.cu mmq-moe-kq.cuh mmq-config.cuh; do
  MAP["ggml/src/ggml-cuda/$f"]=0006
done
for f in moe-expert-cache.cu ggml-cuda-moe-cache-hooks.cu mm.cu mmb.cu mmq.cu mmq.cuh ggml-cuda-try-fuse.cu; do
  MAP["ggml/src/ggml-cuda/$f"]=0012
done
for sha in $(git rev-list --reverse master..promo-r598); do
  block=$(git show -s --format='%s' $sha | sed -n 's/^rdna-boosts: block \([0-9][0-9][0-9][0-9]\):.*/\1/p')
  echo "=== replay $block ==="
  git cherry-pick --no-commit "$sha" >/dev/null
  if [ "$block" = "0006" ]; then
    python3 - <<'PY'
p='ggml/src/ggml-cuda/moe-expert-cache.h'
s=open(p).read()
anchor='bool moe_cache_upload_pageable(void * dst, const void * src_host, size_t size, void * stream, int device);\n'
add='''
// Prefill zero-copy L1 hot experts (`MOE_PREFILL_ZERO_COPY_L1=1`, default on, 0 disables).
// When prefill staging (`moe_cache_stage_used_table`, `moe_cache_stage_table`, or `moe_cache_gather_host`)
// stages an eligible table whose L1 arena holds hot experts, it skips the VRAM-to-VRAM D2D copies of those
// L1-resident experts into `dst` and registers `(device, dst)` with the immutable L1 arena + per-expert slot
// map (`prs_dev`: >= 0 arena slot, < 0 read from staged `dst`).
// `moe_cache_has_prefill_l1_staged()` is a lock-free atomic fast-path check (zero mutex overhead when
// inactive).  `moe_cache_get_prefill_l1()` resolves `(arena, prs_dev, prs_slots, expert_stride)` for
// MMQ and MMB routed GEMM / GLU consumers.  `moe_cache_materialize_prefill_l1()` fills any skipped L1 slots
// into `dst` on `stream` before an unsupported consumer or D2D drain reads `dst`, guaranteeing 0 possibility
// of uninitialized reads on fallback paths or other architectures.
struct moe_cache_l1_src {
    const char *    arena;
    const int32_t * prs;
    int             slots;
    size_t          stride;
};
bool moe_cache_has_prefill_l1_staged();
bool moe_cache_get_prefill_l1(const struct ggml_tensor * weight_cpy, int device,
                              const void ** arena_out, const int32_t ** prs_dev_out,
                              int * prs_slots_out, size_t * expert_stride_out,
                              bool count_hit = true);
void moe_cache_materialize_prefill_l1(const void * weight_data, int device, void * stream);
'''
assert anchor in s, 'anchor not found'
assert 'struct moe_cache_l1_src' not in s, 'already inserted'
s=s.replace(anchor, anchor+add,1)
open(p,'w').write(s)
PY
  fi
  if [ "$block" = "0012" ]; then
    python3 - <<'PY'
p='ggml/src/ggml-cuda/moe-expert-cache.h'
s=open(p).read()
old='''                                                  struct ggml_tensor * ids_cpy,
                                                  struct ggml_tensor * gate_cpy);

enum moe_cache_serve_status moe_cache_fusion_launched'''
new='''                                                  struct ggml_tensor * ids_cpy,
                                                  struct ggml_tensor * gate_cpy,
                                                  bool keep_prefill_l1 = false);

enum moe_cache_serve_status moe_cache_fusion_launched'''
assert old in s, 'fusion_serve anchor not found'
s=s.replace(old,new,1)
# Move the l1 declarations inserted at 0006 to below stage_table (final header order).
l1_start = '// Prefill zero-copy L1 hot experts (`MOE_PREFILL_ZERO_COPY_L1=1`, default on, 0 disables).'
l1_end = 'void moe_cache_materialize_prefill_l1(const void * weight_data, int device, void * stream);\n'
i = s.index(l1_start); j = s.index(l1_end, i) + len(l1_end)
l1 = s[i:j]
s = s[:i] + s[j:]
while l1.startswith('\n'): l1 = l1[1:]
s = s.replace('void * stream, int device);\n\n\n// Fill a whole-table', 'void * stream, int device);\n\n// Fill a whole-table', 1)
anchor2 = '                           void * order_event);\n'
k = s.index(anchor2) + len(anchor2)
s = s[:k] + '\n' + l1 + s[k:]
open(p,'w').write(s)
PY
  fi
  for path in "${!MAP[@]}"; do
    if [ "${MAP[$path]}" = "$block" ]; then
      pf="/tmp/ourfiles/$(echo "$path" | tr '/' '__').patch"
      echo "  apply $path"
      if ! git apply --3way --whitespace=nowarn "$pf"; then
        echo "APPLY FAILED: $block $path"
        git status --short | head -30
        exit 1
      fi
    fi
  done
  git add -A
  GIT_COMMITTER_NAME="$(git show -s --format='%an' $sha)" \
  GIT_COMMITTER_EMAIL="$(git show -s --format='%ae' $sha)" \
  GIT_COMMITTER_DATE="$(git show -s --format='%ad' --date=raw $sha)" \
  git commit -C "$sha" >/dev/null
done
echo "=== done ==="
git log --oneline -3
git diff --stat promo-r599 HEAD
