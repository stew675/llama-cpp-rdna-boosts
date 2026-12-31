#!/usr/bin/env bash
# Validate the delivery set against release.json -- the cheap gate that runs
# on every push/PR, before the expensive container matrix.
#
# release.json divides the delivery into three ranges (r288, see AGENTS.md):
#   patches/00xx-*.patch   official supported blocks (16) -- `n_blocks`, what v<N> names
#   patches/03xx-*.patch   TEMPORARY default-applied blocks (0300-0399) -- `n_temporary`
#   optional/*/01xx-*.patch OPTIONAL artifacts (0100 today) -- `n_optional`, never default
# `n_default` is the default apply count (00xx + 03xx).
#
# Checks (no compiler, no Docker, ~1 minute):
#   1. every patches/*.patch matches the sha256 recorded in release.json,
#      every optional/*/01xx-*.patch matches its recorded sha256, and the
#      recorded counts agree with the files
#   2. rdna-boosts-all.patch matches its recorded sha256 (when present)
#   3. the DEFAULT set applies STRICTLY (git am, no 3-way fallback) on a fresh
#      codeload tarball of release.json.base, in order 0000-0018 then 0300
#   4. the reconstructed base tree equals release.json.base_tree
#   5. the applied tree and commit count equal release.json.tree / n_default
#   6. EVERY block commit's tree is free of conflict markers and carries a block
#      subject (r138: a resolution slip committed `<<<<<<<` inside block 10's tree and
#      a fix landed one block late in block 08's tree; both are compile errors only in
#      that block's own tree, so the tip built fine -- see "per-block build gate")
#   7. no file the delivery ADDS calls a POSIX-only function outside a
#      Windows-excluding preprocessor region (issue #231: two `close()` calls added
#      to moe-expert-cache.cu in r143 are a hard compile error with HIP on Windows,
#      and no gate on a Linux box can see it -- scripts/check-windows-portability.sh)
#   8. every optional/*/01xx-*.patch still applies STRICTLY (git am, no 3-way) on
#      the DEFAULT applied tree, each one alone produces its recorded tree, and
#      all of them applied in NUMERIC order produce release.json.optional_tree
#      (`TODO` #324 / r285: two artifacts had silently gone stale for 40+
#      releases because "rebase it every release" was a policy with no
#      instrument -- a consumer's `--include-optional` then refused the artifact
#      at apply time, which is the worst place to learn it).  The numeric order
#      is the contract `apply-all.sh --include-optional-all` gives a consumer.
#   9. every block is RECONCILED against the block it replaces: no file, define,
#      env var, option or block that the previous release's set carried may be
#      missing from this one without a decision row in
#      patches/FILE-SET-RETIREMENTS.tsv (`TODO` #358, INVARIANTS r331: the r328
#      re-base silently dropped block 00's ggml-alloc.c half and r328/r329
#      shipped without it).  A build cannot see that class -- the missing hunks
#      live inside other files and compile fine.  The old side is the newest
#      `v*` tag before HEAD; a SHALLOW clone (the hosted CI checkout) does not
#      have it and the check says SKIP -- tier 2 (`scripts/validate-gpu.sh`,
#      a full clone) and the release flow run it for real, and a full clone with
#      no resolvable tag is a FAIL, not a skip.
#  10. every system symbol the delivery's own lines call reaches its declaring
#      header through the file's include closure, and no delivery line guards a
#      `#if` on a macro such a header declares (issue #348: the r328 re-base left
#      <sys/mman.h> behind in server-task.cpp when take() moved to
#      server-slot-sched.cpp, and `#if defined(__linux__) && defined(MADV_HUGEPAGE)`
#      then compiled the huge-page branch out of every Linux build for twelve
#      releases -- LLAMA_SERVER_CACHE_HUGEPAGE did nothing.  Not a file, define,
#      env var or option, so check 9 cannot see it; a build cannot either.
#      scripts/check-system-headers.py, INVARIANTS r342).
#  11. the applied tree carries no crash dump, no measurement artifact and no oversized blob in
#      what the delivery adds: `gpucore*`, `core.*`, `*.gpu`, `*.dmp`, `perf.data*`, `rocprof*` by
#      name, and a delivery-added `*.log` / `*.kld` / `*.tar*` / `*.zst` / `*.o` / `*.so` / `*.gguf`
#      or > 8 MiB file (scripts/check-tree-hygiene.sh).  The 2026-12-01 re-cut found FOUR
#      `gpucore.*.gpu` dumps (1.78 GB) staged by a fixup's `git add -A` and sitting in the release
#      tree: the build compiles, every gate passes, `preserve.py` counts them as delivery files, and
#      the only symptom is a tree that is gigabytes too large (TRAPS.md T-12).
#  12. no delivery line passes an unparenthesized braced initializer list containing a top-level
#      comma to a macro invocation (`assert(p.types == std::vector<T>{A, B})`, issue #544): a
#      non-variadic `assert(expr)` on the reporter's libc splits the argument at the brace comma
#      (scripts/check-macro-brace-init.py).
#  13. no hub header (ggml.h, ggml-backend.h, llama.h, common.cuh, fattn-mma-f16.cuh,
#      common/common.h, the llama model/graph headers, ...) changed COSMETICALLY against the
#      previous release (comments or whitespace only): ccache hashes dependency contents, so
#      such an edit forces a full-tree rebuild for zero behaviour (issues #571/#604;
#      scripts/check-hub-header-churn.py).  A real code change is reported, not failed;
#      --strict fails both.
#  16. no raw host allocation / registration primitive lives outside the unified host
#      allocator (`ggml_host_alloc`): the campaign archive/work/host-memory-unification's U6
#      census check (scripts/check-host-alloc.py), with an explicit allowlist for the
#      documented exclusions.  File-backed registrations are not allowlisted: the
#      mapped-weights pin is a real mlock.
#  14. the default-on numeric register (scripts/numeric-defaults.tsv) is valid and every
#      default-on mechanism whose recorded reaching point exceeds 0.005 mean KLD or falls below
#      98.0 % same-top-p names its maintainer exception (AGENTS.md default-on numeric policy;
#      scripts/check-numeric-policy.py).
#  15. EVERY block commit's diff is whitespace-clean under git's default whitespace rules
#      (trailing whitespace, space-before-tab, blank line at EOF): the classes `git am` reports
#      as `warning: N lines add whitespace errors` at a consumer's apply time.  A warning on every
#      apply is a defect in the delivered set, and the r658 block 0000 tree carried a blank line
#      at EOF (scripts/check-patch-whitespace.sh).
#
# Checks 3-5 are the ones that would have caught the 2026-09-13 CI break (a
# stale fork point) in a minute instead of after three failed matrix jobs.
#
# Usage: ./validate-set.sh [workdir]
#   workdir  scratch directory (default: mktemp -d).  Removed on success;
#            kept with the apply log on failure for triage.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$REPO_DIR/release.json"
UPSTREAM_TARBALL="https://codeload.github.com/ggml-org/llama.cpp/tar.gz"

command -v jq >/dev/null || { echo "ERROR: jq is required" >&2; exit 1; }
command -v curl >/dev/null || { echo "ERROR: curl is required" >&2; exit 1; }
[ -f "$MANIFEST" ] || { echo "ERROR: $MANIFEST not found (run scripts/make-release.sh)" >&2; exit 1; }

base="$(jq -r '.base' "$MANIFEST")"
base_tree="$(jq -r '.base_tree // empty' "$MANIFEST")"
tree="$(jq -r '.tree // empty' "$MANIFEST")"
tip="$(jq -r '.tip  // empty' "$MANIFEST")"
n_blocks="$(jq -r '.n_blocks' "$MANIFEST")"          # official 00xx only
n_default="$(jq -r '.n_default // empty' "$MANIFEST")"
n_temporary="$(jq -r '.n_temporary // empty' "$MANIFEST")"
n_optional="$(jq -r '.n_optional // 0' "$MANIFEST")"
optional_tree="$(jq -r '.optional_tree // empty' "$MANIFEST")"
[ -n "$base" ] && [ "$base" != "null" ] || { echo "ERROR: release.json has no base" >&2; exit 1; }
[ -n "$n_default" ] || n_default="$(jq -r '.patches | length' "$MANIFEST")"

fail() { echo "FAIL: $*" >&2; exit 1; }

echo "==> release.json: base=$base official=$n_blocks temporary=${n_temporary:-?} default=$n_default optional=$n_optional"
echo "    tree=${tree:-<unset>} optional_tree=${optional_tree:-<unset>}"

echo "==> verifying artifact checksums and counts"
while IFS=$'\t' read -r name want; do
  [ -f "$REPO_DIR/patches/$name" ] || fail "missing patches/$name"
  got="$(sha256sum "$REPO_DIR/patches/$name" | awk '{print $1}')"
  [ "$got" = "$want" ] || fail "patches/$name sha256 mismatch (have $got, want $want)"
done < <(jq -r '.patches | to_entries[] | [.key, .value] | @tsv' "$MANIFEST")

# The recorded counts are what the tooling (apply-all, make-release, CI) branches on, so a
# manifest whose numbers disagree with its own maps is a trap: verify them against the files.
have_default="$(jq -r '.patches | length' "$MANIFEST")"
[ "$have_default" -eq "$n_default" ] || fail "release.json n_default $n_default != $(printf '%s' "$have_default") recorded patches"
have_official="$(jq -r '.patches | keys | map(select(test("^00[0-9][0-9]-"))) | length' "$MANIFEST")"
have_temp="$(jq -r '.patches | keys | map(select(test("^03[0-9][0-9]-"))) | length' "$MANIFEST")"
[ "$have_official" -eq "$n_blocks" ] || fail "release.json n_blocks $n_blocks != $have_official official (00xx) patches"
[ -z "$n_temporary" ] || [ "$have_temp" -eq "$n_temporary" ] || fail "release.json n_temporary $n_temporary != $have_temp temporary (03xx) patches"
[ "$((have_official + have_temp))" -eq "$n_default" ] || fail "official $have_official + temporary $have_temp != n_default $n_default"
n_optional_files="$(find "$REPO_DIR/optional" -mindepth 2 -maxdepth 2 -name '01[0-9][0-9]-*.patch' | wc -l)"
[ "$n_optional_files" -eq "$n_optional" ] || fail "release.json n_optional $n_optional != $n_optional_files optional patches"
echo "    $have_default default patch files OK ($have_official official + $have_temp temporary)"
echo "    $n_optional_files optional patch file(s) OK"

while IFS=$'\t' read -r name want; do
  p="$(find "$REPO_DIR/optional" -mindepth 2 -maxdepth 2 -name "$name" | head -1)"
  [ -n "$p" ] || fail "release.json records optional/$name but the file is missing"
  got="$(sha256sum "$p" | awk '{print $1}')"
  [ "$got" = "$want" ] || fail "optional/${p#"$REPO_DIR"/optional/} sha256 mismatch (have $got, want $want)"
done < <(jq -r '.optional // {} | to_entries[] | [.key, .value.sha256] | @tsv' "$MANIFEST")

all_name="$(jq -r '.all_patch.name // empty' "$MANIFEST")"
all_sha="$(jq -r '.all_patch.sha256 // empty' "$MANIFEST")"
if [ -n "$all_name" ] && [ -n "$all_sha" ] && [ -f "$REPO_DIR/$all_name" ]; then
  got="$(sha256sum "$REPO_DIR/$all_name" | awk '{print $1}')"
  [ "$got" = "$all_sha" ] || fail "$all_name sha256 mismatch (have $got, want $all_sha)"
  echo "    $all_name OK"
fi
echo "    $(jq -r '.patches | length' "$MANIFEST") default patch files OK"

WORK="${1:-$(mktemp -d)}"
cleanup() { [ "${KEEP:-0}" -eq 1 ] || rm -rf "$WORK"; }
trap cleanup EXIT

src="$WORK/llama-src"
mkdir -p "$src"
echo "==> downloading llama.cpp $base"
curl -fsSL -o "$WORK/llama.tar.gz" "${UPSTREAM_TARBALL}/${base}"
tar -xzf "$WORK/llama.tar.gz" -C "$src" --strip-components=1

cd "$src"
git init -q .
git config user.email "validate@rdna-boosts.invalid"
git config user.name "rdna-boosts validate"
# -f: keep upstream-tracked files that match .gitignore; a plain `git add -A`
# silently drops them and the base tree is not the canonical upstream tree.
git add -A -f
git commit -q -m "llama.cpp $base (base)"

if [ -n "$base_tree" ]; then
  got="$(git rev-parse HEAD^{tree})"
  [ "$got" = "$base_tree" ] || fail "base tree mismatch (have $got, want $base_tree)"
  echo "==> base tree OK ($base_tree)"
fi

echo "==> applying the DEFAULT set (strict git am: official 00xx, then temporary 03xx)"
if ! bash "$REPO_DIR/scripts/apply-all.sh" . > "$WORK/apply.log" 2>&1; then
  echo "FAIL: apply-all.sh failed" >&2
  cat "$WORK/apply.log" >&2
  KEEP=1
  exit 1
fi
if ! grep -q "applied cleanly (strict git am)" "$WORK/apply.log"; then
  echo "FAIL: strict git am did not succeed (3-way fallback engaged)" >&2
  cat "$WORK/apply.log" >&2
  KEEP=1
  exit 1
fi

count="$(git rev-list --count HEAD)"
[ "$count" -eq "$((n_default + 1))" ] || fail "commit count $count != $((n_default + 1)) (base + n_default)"
if [ -n "$tree" ]; then
  got="$(git rev-parse HEAD^{tree})"
  [ "$got" = "$tree" ] || fail "applied tree mismatch (have $got, want $tree)"
fi
# The TREE is the contract (above).  release.json.tip names the commit the personal fork's
# rdna-boosts branch carries, and applying the set to a REAL checkout of `.base` reproduces
# it exactly (apply-all.sh pins the committer identity and date).  This script cannot check
# that: it materialises the base from the commit tarball into a fresh repository, so the
# base commit id differs from upstream's and, since a commit id includes its parent, every
# applied commit id differs by construction.  Printed for information; the tip is checked
# against the real base by scripts/fork-refresh.sh.
if [ -n "$tip" ]; then
  echo "==> applied tip $(git rev-parse --short=9 HEAD) (informational: this base is a fresh tarball commit with a fresh date, so the applied ids differ from release.json .tip $tip and from run to run by construction; the tip check lives in scripts/fork-refresh.sh)"
fi

# Every block tree, not just the tip: a resolution slip or a misplaced fix shows up as a
# compile error in ONE block's tree, and the tip can still be perfect (r138 hit both).
echo "==> checking every block commit for whitespace errors (git am warnings)"
bash "$REPO_DIR/scripts/check-patch-whitespace.sh" "$src" "HEAD~$n_default..HEAD" \
  || fail "whitespace errors in the block commits (see above): a consumer's git am would warn
     'N lines add whitespace errors'.  Fix the block commit and re-cut the patches."

echo "==> scanning every block tree for conflict markers / subject drift"
# The base is materialized from a tarball, so its commit sha need not exist here; the chain is
# exactly the last n_default commits (the count above already matched).
chain="$(git rev-list --reverse "HEAD~$n_default"..HEAD 2>/dev/null || true)"
[ -n "$chain" ] || fail "cannot enumerate the applied block chain"
bad=0
for c in $chain; do
  csub="$(git log -1 --format=%s "$c")"
  case "$csub" in
    "rdna-boosts: block 0300:"*) ;;
    rdna-boosts:*block*) ;;
    *) echo "FAIL: commit ${c:0:12} is not a block commit: $csub" >&2; bad=1; continue ;;
  esac
  hits="$(git grep -I -l -e '^<<<<<<< ' -e '^=======$' -e '^>>>>>>> ' "$c" -- . 2>/dev/null || true)"
  if [ -n "$hits" ]; then
    echo "FAIL: conflict markers in $csub (${c:0:12}):" >&2
    printf '        %s\n' $hits >&2
    bad=1
  fi
done
[ "$bad" -eq 0 ] || fail "block-chain scan failed (see above)"

# The delivery repo's OWN files, not just the applied block trees (r208): 7112063b shipped
# wip/CAMPAIGNS.md with two leftover `<<<<<<< HEAD` lines, because the scan above only ever looks
# at the applied tree in $src.  A tracked file of this repo is what a consumer reads first, so the
# same marker check runs here too (cheap, no checkout needed).
echo "==> scanning the delivery repo's tracked files for conflict markers"
repo_hits="$(git -C "$REPO_DIR" grep -I -l -e '^<<<<<<< ' -e '^=======$' -e '^>>>>>>> ' -- . 2>/dev/null || true)"
[ -z "$repo_hits" ] || { echo "FAIL: conflict markers in the delivery repo:" >&2; printf '        %s\n' $repo_hits >&2; fail "delivery-repo marker scan failed (see above)"; }

# optional/ artifacts: an artifact is cut against the DEFAULT tree and must apply strictly on top of
# it (`optional/README.md`).  Nothing enforced that between releases until r285 (`TODO` #324): both
# artifacts had drifted 40+ releases, so `apply-all.sh --include-optional` could not produce a verified
# tree from either.  Since r288 the artifacts are 01xx blocks applied in NUMERIC order (0100 before
# 0101 was one until r513) and each records the tree it produces alone; the cumulative order is the contract a consumer
# gets from `--include-optional-all`.
shopt -s nullglob
_opt_files=( "$REPO_DIR"/optional/*/01[0-9][0-9]-*.patch )
shopt -u nullglob
OPTIONAL_PATCHES=()
while IFS= read -r _line; do
  [ -n "$_line" ] && OPTIONAL_PATCHES+=( "${_line#*$'\t'}" )
done < <( for _p in "${_opt_files[@]}"; do
              printf '%s\t%s\n' "$(basename "$_p" | cut -c1-4)" "$_p"
          done | LC_ALL=C sort -n )
APPLIED_TIP="$(git rev-parse HEAD)"
if [ "${#OPTIONAL_PATCHES[@]}" -eq 0 ]; then
  echo "==> optional/: no artifacts to check"
else
  echo "==> checking ${#OPTIONAL_PATCHES[@]} optional artifact(s) on the applied DEFAULT tree (strict git am)"
  for p in "${OPTIONAL_PATCHES[@]}"; do
    name="$(basename "$p")"
    git checkout -q -B validate-opt "$APPLIED_TIP"
    if ! git am "$p" >/dev/null 2>&1; then
      git am --abort >/dev/null 2>&1 || true
      git checkout -q "$APPLIED_TIP"
      fail "optional/$name does not apply strictly on the default tree ${tree:-$APPLIED_TIP}
       it was cut against an older release tree: re-cut it against THIS tree (optional/README.md), or
       archive it to archive/work/<name>/ if its premise is gone -- do not relax the strict apply"
    fi
    bash "$REPO_DIR/scripts/check-patch-whitespace.sh" "$src" "HEAD^..HEAD" \
      || { git checkout -q "$APPLIED_TIP"; fail "optional/$name has whitespace errors (see above)"; }
    got="$(git rev-parse HEAD^{tree})"
    want="$(jq -r --arg n "$name" '.optional[$n].tree // empty' "$MANIFEST")"
    [ -n "$want" ] || { git checkout -q "$APPLIED_TIP"; fail "release.json has no .optional.$name.tree"; }
    [ "$got" = "$want" ] || { git checkout -q "$APPLIED_TIP"; fail "optional/$name applied tree $got != recorded $want"; }
    echo "    optional/$name OK (alone -> $(git rev-parse --short=9 HEAD^{tree}))"
  done

  echo "==> checking the cumulative optional order (numeric: ${OPTIONAL_PATCHES[0]##*/} ...)"
  git checkout -q -B validate-optional "$APPLIED_TIP"
  for p in "${OPTIONAL_PATCHES[@]}"; do
    if ! git am "$p" >/dev/null 2>&1; then
      git am --abort >/dev/null 2>&1 || true
      git checkout -q "$APPLIED_TIP"
      fail "optional artifact $(basename "$p") does not apply on top of the numeric predecessor"
    fi
  done
  if [ -n "$optional_tree" ]; then
    got="$(git rev-parse HEAD^{tree})"
    [ "$got" = "$optional_tree" ] || { git checkout -q "$APPLIED_TIP"; fail "cumulative optional tree $got != release.json optional_tree $optional_tree"; }
    echo "    cumulative optional tree OK ($optional_tree)"
  fi
  git checkout -q "$APPLIED_TIP"
fi

# Windows portability lint (issue #231): a POSIX-only call in a file the delivery adds is a hard
# compile error with HIP on Windows, and nothing on a Linux box can compile it.  Cheap (~1 s) and
# scoped to added files, so it is CI-clean by construction; see the script header for the scope.
echo "==> scanning the files the delivery adds for Windows-hostile POSIX calls"
bash "$REPO_DIR/scripts/check-windows-portability.sh" --root "$src" --diff-from "HEAD~$n_default" \
  || fail "Windows portability scan failed (see above)"

# Macro brace-initializer lint (issue #544): a non-variadic assert/macro splits a braced initializer
# list containing a comma into two arguments; the reporter's Clang/libc rejected the r540 test line
# while this box's variadic glibc hid it.  Cheap and scoped to the delivery's lines.
echo "==> scanning the delivery's lines for unparenthesized brace initializers in macro arguments"
command -v python3 >/dev/null || fail "python3 is required by scripts/check-macro-brace-init.py"
python3 "$REPO_DIR/scripts/check-macro-brace-init.py" --root "$src" --diff-from "HEAD~$n_default" \
  || fail "macro brace-initializer scan failed (see above): a macro argument contains a braced
     initializer list with a top-level comma; parenthesize the list (e.g. std::vector<T>({A, B}))"

# Unified host-allocation census (archive/work/host-memory-unification U6): every host allocation/registration
# the device copies to/from must go through ggml_host_alloc; the only raw primitives are its own core and
# the explicitly allowlisted exclusions (documented in the script header).
echo "==> scanning for raw host allocation/registration primitives outside ggml_host_alloc"
command -v python3 >/dev/null || fail "python3 is required by scripts/check-host-alloc.py"
python3 "$REPO_DIR/scripts/check-host-alloc.py" --root "$src" \
  || fail "host-allocation census failed (see above): route the raw host allocation/registration through
     ggml_host_alloc (ggml/src/ggml-host-alloc.h), or add a reasoned allow entry only for a documented
     exclusion in scripts/check-host-alloc.py -- file-backed cudaHostRegister is never allowlisted"

# Credit (AGENTS.md, "Credit for external contributions"): every handle a block note names must be registered in
# CONTRIBUTORS.md, and every claimed credit form must really be in that block's patch.  STRICT since r370, when the
# message-only re-cut paid the accumulated trailer debt (all 19 block trees unchanged): a contribution that lands
# without its trailer now fails the delivery validation, which is the point of the policy.
echo "==> checking the credit register against the shipped patches"
bash "$REPO_DIR/scripts/check-credit.sh" --strict \
  || fail "credit check failed (see above): AGENTS.md, Credit for external contributions / CONTRIBUTORS.md"

# 9. The re-base file-set reconciliation (TODO #358, INVARIANTS r331).  This is the only check that can
# see a block that landed FEWER FILES than the patch it replaces -- a missing file's hunks inside other
# files compile fine, so neither this script's apply nor any build notices.  It compares the delivery's
# own patches (not $src) against the previous release, so it runs here, in the delivery repo.
echo "==> reconciling every block against the release it replaces (TODO #358)"
if ! command -v python3 >/dev/null; then
  fail "python3 is required by scripts/check-rung-file-sets.py"
fi
# A hosted CI checkout is shallow and has no previous-release tag: say SKIP there (tier 2 and the release
# flow run it against a full clone).  A FULL clone with no resolvable tag is a real defect, so no skip.
if [ "$(git -C "$REPO_DIR" rev-parse --is-shallow-repository 2>/dev/null || echo false)" = "true" ]; then
  python3 "$REPO_DIR/scripts/check-rung-file-sets.py" --repo "$REPO_DIR" --allow-skip \
    || fail "file-set reconciliation failed (see above)"
else
  python3 "$REPO_DIR/scripts/check-rung-file-sets.py" --repo "$REPO_DIR" \
    || fail "file-set reconciliation failed: a file/symbol/block the previous release carried is missing
       from this set.  Restore it, or record the retirement in patches/FILE-SET-RETIREMENTS.tsv
       (TODO #358, INVARIANTS r331)."
fi

echo "==> checking hub-header churn against the previous release (issues #571/#604)"
if [ "$(git -C "$REPO_DIR" rev-parse --is-shallow-repository 2>/dev/null || echo false)" = "true" ]; then
  python3 "$REPO_DIR/scripts/check-hub-header-churn.py" --repo "$REPO_DIR" --allow-skip \
    || fail "hub-header churn check failed (see above)"
else
  python3 "$REPO_DIR/scripts/check-hub-header-churn.py" --repo "$REPO_DIR" \
    || fail "hub-header churn check failed: a hub header changed only cosmetically vs the previous
       release.  Restore its bytes; comment/whitespace edits still invalidate every dependent object
       through ccache (issue #571)."
fi

echo "==> checking that every system symbol the delivery calls reaches its header (issue #348)"
command -v python3 >/dev/null || fail "python3 is required by scripts/check-system-headers.py"
python3 "$REPO_DIR/scripts/check-system-headers.py" --root "$src" --diff-from "HEAD~$n_default" \
  || fail "system-header check failed (see above): a delivery line uses a symbol from a header the
     file does not include, or guards an #if on a system macro -- guard the OS (#if defined(__linux__))
     so a missing include is a compile error, and add the include (issue #348, INVARIANTS r342)."

echo "==> checking the applied tree for crash dumps, measurement artifacts and oversized blobs"
# The window is the applied chain itself (HEAD~n_default): everything the delivery adds to the base.
ROOT="$src" DIFF_FROM="HEAD~$n_default" bash "$REPO_DIR/scripts/check-tree-hygiene.sh" \
  || fail "tree hygiene failed (see above): a crash dump, a measurement artifact (log/KLD/archive/object)
     or an oversized blob is in the delivery's additions.  Remove it and .gitignore the path; a
     release tree carries source, prompts and docs only (TRAPS.md T-12)."

echo "==> checking block closure (no block may depend on a later block)"
command -v python3 >/dev/null || fail "python3 is required by scripts/check-block-closure.py"
# T6 wired this in, T7 must ZERO it.  The rule: no block may reference a symbol, header, #define, struct field,
# CLI option or environment variable that a LATER block introduces -- that is what makes each block applicable
# and testable on its own, and what keeps a rung's gate ladder from being partly vacuous.
#
# THE RATCHET (the maintainer's middle path, 2026-11-29): the count may not GROW.  The r382 set reads 32
# inversions -- the first figure, 49, was CORRECTED on 2026-11-29 (decision 0b) because the instrument was wrong in
# both directions: 26 of the 49 were a name in a comment or a string, an upstream symbol a block merely rewrites, or
# two locals sharing a spelling, and 9 real rows were hidden by a filter that subtracted any name a patch's context
# lines mentioned.  Every one of the 32 is real.  A gate that is red from the day it is wired is a gate people learn to
# skip, and T7 would lose the signal for "I introduced this one", so: default = the ratchet (fail only above 32,
# i.e. a NEW inversion fails immediately); BLOCK_CLOSURE_STRICT=1 = `--strict` (zero), which is T7's acceptance
# form; and lowering `RATCHET_VIOLATIONS` in check-block-closure.py is part of the commit that removes an
# inversion.
if [ "${BLOCK_CLOSURE_STRICT:-0}" = "1" ]; then
  python3 "$REPO_DIR/scripts/check-block-closure.py" --patches "$REPO_DIR/patches" --strict \
    || fail "block closure failed: a block references something a LATER block introduces (see above).
       Fix the order, or record a decision row in patches/BLOCK-CLOSURE-ALLOW.tsv (block<TAB>what<TAB>reason)."
else
  python3 "$REPO_DIR/scripts/check-block-closure.py" --patches "$REPO_DIR/patches" \
    || fail "block closure: a NEW inversion was introduced (the count grew above the ratchet).  Fix the order
       or record a decision row in patches/BLOCK-CLOSURE-ALLOW.tsv."
fi

echo "==> checking that every block rung's tree parses (a construct must not be split across blocks)"
# TODO #422: a block is a LAYER, so one TU may receive hunks from several blocks.  The failure mode that no build
# can see: block N adds `if (x) {` and block N+3 adds the matching `}`, so every rung in between holds a file that
# does not parse while the SHIPPED tree (the last rung) balances.  Cost: a `git am`/rebase conflict whose cause is
# hundreds of lines away, and gate-per-block-build.sh blaming the wrong block.  RATCHET, like block closure: fail
# only when the count GROWS; BLOCK_SYNTAX_STRICT=1 requires zero, which is the re-cut's acceptance form
# (scripts/recut-chain.py is the repair tool -- ownership only, the tip tree cannot move).
command -v python3 >/dev/null || fail "python3 is required by scripts/check-block-syntax.py"
if [ "${BLOCK_SYNTAX_STRICT:-0}" = "1" ]; then
  python3 "$REPO_DIR/scripts/check-block-syntax.py" --repo "$src" --base "HEAD~$n_default" --strict \
    || fail "a block rung's tree does not parse (strict): a construct is split across blocks.  Re-cut with
       scripts/recut-chain.py, or move the closing line into the block that opens the construct."
else
  python3 "$REPO_DIR/scripts/check-block-syntax.py" --repo "$src" --base "HEAD~$n_default" \
    || fail "a NEW construct split across blocks was introduced (the count grew above the ratchet).
       Re-cut with scripts/recut-chain.py, or move the closing line into the block that opens the construct
       (TODO #422)."
fi

echo "==> checking the default-on numeric policy register (AGENTS.md, TODO #474)"
command -v python3 >/dev/null || fail "python3 is required by scripts/check-numeric-policy.py"
python3 "$REPO_DIR/scripts/check-numeric-policy.py" \
  || fail "default-on numeric policy check failed (see above): an over-limit default-on row must be
     class=exception with a recorded decision, exact rows must be bit-identical, and family-switch/
     exception rows need numeric base/control PPL (scripts/numeric-defaults.tsv)."

echo "==> OK: base $base, $n_blocks official + ${n_temporary:-0} temporary = $n_default default blocks, $n_optional optional; applied tree ${tree:-$got}"
