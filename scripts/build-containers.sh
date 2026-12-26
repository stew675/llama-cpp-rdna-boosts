#!/usr/bin/env bash
# Build (and optionally push) the rdna-boosts ROCm container images LOCALLY.
#
# The release images are built on the maintainer's box, not on GitHub Actions.
# The old tag-driven CI matrix took ~5 h for two ROCm lines and, because a
# failed/timed-out build never wrote the registry cache, every retry was cold
# again.  This box has 16 cores and the ROCm toolchains are already present, so
# the same build is minutes-to-tens-of-minutes and a failure logs immediately.
#
# The script reconstructs the canonical patched tree from release.json (the
# single source of truth), asserts its git tree hash, builds the `full`,
# `light` and `server` targets per ROCm line with the SAME build args the CI
# matrix used, applies the SAME registry tags, and (with --push) pushes them to
# GHCR.  Nothing here builds on GitHub Actions; the fast CI workflows
# (validate.yml + the tag-triggered Release assets) are unaffected.
#
# Usage:
#   ./scripts/build-containers.sh [options]
#
#   --src DIR          source tree / build context (default $HOME/llama-src)
#   --llama DIR        llama.cpp checkout to borrow the canonical tip from
#                      (default $HOME/llama.cpp); used for a fast worktree
#   --image IMAGE      registry image base (default
#                      ghcr.io/stew675/llama-cpp-rdna-boosts)
#   --rocm "10.2"      ROCm release lines to build.  DEFAULT 10.2 ONLY (the maintainer's ruling,
#                      2026-12-02): 7.14.1 is retired from the release so a cold builder pays one
#                      line's compile instead of two.  It is still buildable on request
#                      (--rocm 7.14.1), and 7.2 is manual-only/slow.
#   --arch LIST        AMDGPU_TARGETS override, e.g. gfx1201 for a fast smoke
#                      build; default = the Dockerfile's ROCm arch set
#                      (eleven: gfx1030 gfx1100 gfx1101 gfx1102 gfx1103
#                      gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201 --
#                      issue #404/#158; the per-arch library loop, the
#                      collective module and the image's arch label all take
#                      the SAME list, and `.devops/check-module-arches.sh`
#                      fails the build if the shipped module does not cover it)
#   --check-module     build `libggml-multi-ar.so` for the arch list this run would ship and grade its coverage, then
#                      exit.  No container engine, no image: the module is ~850 KiB for eleven architectures and its
#                      two translation units are ccache-friendly (10 s warm here), so this is the cheap instrument that
#                      catches a short or hardcoded arch list BEFORE a 40-minute image build.  It grades the FILE's
#                      device code (what a launch needs) -- it does NOT replace the image's own guard, because a module
#                      built by a different ROCm line is not the module that ships (the image builds its own, and the
#                      guard runs on the final file in three stages).
#   --targets "full"   image targets to build.  DEFAULT `full` ONLY (the maintainer's ruling,
#                      2026-12-02): `full` carries every binary plus the Python tooling with the
#                      server as its entrypoint, and the three targets shared 8 of their layers,
#                      so shipping one costs ~0.72 GiB less than three and removes the choice.
#                      `--targets "light server"` still builds the older shapes on request.
#   --push             push the built tags to the registry
#   --prune            after a successful --push, remove the locally built
#                      images and dangling build layers (the base images and
#                      the ccache store are kept)
#   --cleanup          (default, with --push) prune the GHCR package's versions
#                      outside the rolling window, so the registry does not
#                      accumulate every manifest ever pushed.  Always keeps the
#                      current release's base tags and --keep-days of history.
#   --no-cleanup       skip the registry prune
#   --keep-days N      registry retention window in days (default 7; one
#                      release cycle, so the previous base survives as a
#                      rollback)
#   --prepare-only     prepare + verify the source tree, then exit
#   --list-tags        print the registry tags this configuration would build/push, then exit
#                      (no source prep, no build; the single source of truth for tag names)
#   --verify-only      check that every expected tag for the current release RESOLVES in the
#                      registry, then exit 0 (all present) / 1 (missing or unverifiable).  No
#                      source prep, no build.  This is what makes "the images were published"
#                      checkable after the fact instead of inferred from a push's exit status
#                      (GitHub issue #364)
#   --force            recreate --src if it is not the release tree
#   --no-cache         pass --no-cache to the container engine
#   -h, --help         this help
#
# Typical release (10.2 only -- the default):
#   gh auth refresh -h github.com -s write:packages   # once
#   gh auth token | podman login ghcr.io -u stew675 --password-stdin
#   ./scripts/build-containers.sh --push
#   ./scripts/build-containers.sh --verify-only       # after the worker finishes: prove it landed
#
# Fast smoke (no push):
#   ./scripts/build-containers.sh --rocm 10.2 --arch gfx1201 --targets server
#
# The module's arch coverage, without an image (issue #453: the r463 and r467 images both shipped a
# one-architecture module while serving eleven):
#   ./scripts/build-containers.sh --check-module
#
# Push hardening (2026-12-15): each push is bounded and retried, because a degraded network path to
# ghcr.io left podman's push stalled on a retransmitting TCP socket for tens of minutes to hours
# (r535-r540).  Env:
#   CONTAINER_PUSH_TIMEOUT      per-attempt timeout seconds (default 900)
#   CONTAINER_PUSH_ATTEMPTS     attempts per tag before failing (default 2)
#   CONTAINER_PUSH_RETRY_DELAY  seconds between attempts (default 30)
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$REPO_DIR/release.json"
DOCKERFILE="$REPO_DIR/.devops/rdna-rocm.Dockerfile"
DOCKERIGNORE="$REPO_DIR/.devops/dockerignore"
UPSTREAM_TARBALL="https://codeload.github.com/ggml-org/llama.cpp/tar.gz"

SRC="${LLAMA_SRC_DIR:-$HOME/llama-src}"
LLAMA_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
IMAGE="${CONTAINER_IMAGE:-ghcr.io/stew675/llama-cpp-rdna-boosts}"
ROCM_LINES="10.2"
ARCH=""
TARGETS="full"
PUSH=0
PRUNE=0
CLEANUP=1        # GHCR retention runs on --push; --no-cleanup disables it
KEEP_DAYS=7
PREPARE_ONLY=0
LIST_TAGS=0
VERIFY_ONLY=0
CHECK_MODULE=0
FORCE=0
NO_CACHE=""
PUSH_TIMEOUT="${CONTAINER_PUSH_TIMEOUT:-900}"
PUSH_ATTEMPTS="${CONTAINER_PUSH_ATTEMPTS:-2}"
PUSH_RETRY_DELAY="${CONTAINER_PUSH_RETRY_DELAY:-30}"

usage() { sed -n '2,/^set -euo pipefail$/p' "$0" | sed '$d'; }
die() { echo "ERROR: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
    case "$1" in
        --src)          SRC="$2"; shift 2 ;;
        --llama)        LLAMA_DIR="$2"; shift 2 ;;
        --image)        IMAGE="$2"; shift 2 ;;
        --rocm)         ROCM_LINES="$2"; shift 2 ;;
        --arch)         ARCH="$2"; shift 2 ;;
        --targets)      TARGETS="$2"; shift 2 ;;
        --push)         PUSH=1; shift ;;
        --prune)        PRUNE=1; shift ;;
        --cleanup)      CLEANUP=1; shift ;;
        --no-cleanup)   CLEANUP=0; shift ;;
        --keep-days)    KEEP_DAYS="$2"; shift 2 ;;
        --prepare-only) PREPARE_ONLY=1; shift ;;
        --list-tags)    LIST_TAGS=1; shift ;;
        --verify-only)  VERIFY_ONLY=1; shift ;;
        --check-module) CHECK_MODULE=1; shift ;;
        --force)        FORCE=1; shift ;;
        --no-cache)     NO_CACHE="--no-cache"; shift ;;
        -h|--help)      usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [ "$PRUNE" -eq 1 ] && [ "$PUSH" -ne 1 ]; then
    die "--prune requires --push (refusing to delete images that were not published)"
fi
if [ "$VERIFY_ONLY" -eq 1 ] && { [ "$PUSH" -eq 1 ] || [ "$LIST_TAGS" -eq 1 ]; }; then
    die "--verify-only does not build, push or list; run it on its own"
fi
case "$KEEP_DAYS" in ''|*[!0-9]*) die "--keep-days must be a non-negative integer (got: $KEEP_DAYS)" ;; esac
case "$PUSH_TIMEOUT" in ''|*[!0-9]*|0) die "CONTAINER_PUSH_TIMEOUT must be a positive integer (got: $PUSH_TIMEOUT)" ;; esac
case "$PUSH_ATTEMPTS" in ''|*[!0-9]*|0) die "CONTAINER_PUSH_ATTEMPTS must be a positive integer (got: $PUSH_ATTEMPTS)" ;; esac
case "$PUSH_RETRY_DELAY" in ''|*[!0-9]*) die "CONTAINER_PUSH_RETRY_DELAY must be a non-negative integer (got: $PUSH_RETRY_DELAY)" ;; esac

command -v jq >/dev/null || die "jq is required"
[ -f "$MANIFEST" ] || die "$MANIFEST not found"
[ -f "$DOCKERFILE" ] || die "$DOCKERFILE not found"
[ -f "$DOCKERIGNORE" ] || die "$DOCKERIGNORE not found"

# An engine is only needed to BUILD; `--list-tags` and `--verify-only` read the manifest and the registry only,
# so they must work on a box without podman/docker (a CI check, a laptop with skopeo).
if command -v podman >/dev/null; then
    ENGINE=podman
elif command -v docker >/dev/null; then
    ENGINE=docker
else
    ENGINE=""
fi

base="$(jq -r .base "$MANIFEST")"
tip="$(jq -r .tip "$MANIFEST")"
tree="$(jq -r .tree "$MANIFEST")"
release="$(jq -r .release "$MANIFEST")"
n_blocks="$(jq -r .n_blocks "$MANIFEST")"          # official 00xx blocks (the label / release identity)
n_default="$(jq -r '.n_default // .n_blocks' "$MANIFEST")"
for x in base tip tree release; do
    v="$(eval "echo \$$x")"
    [ -n "$v" ] && [ "$v" != "null" ] || die "release.json is missing .$x"
done

# PROVENANCE (issue #272 follow-up): the fork-point tags (and the fork point in `version`/`revision`) could not
# say WHICH release an image carried -- a reporter testing a "newer fork image" could not tell r218 from r219.
# Every image now also gets a `<tag>-<release>` tag, and the image labels name the release (and its canonical
# tip) instead of only the fork point, so `docker inspect` answers the question.  The fork-point tags stay for
# compatibility and are what the GHCR retention keep-rule matches.
echo "==> release ${release} (fork point ${base} -> tip ${tip}, ${n_blocks} official + 0300 temporary = ${n_default} default patches, tree ${tree})"
echo "==> engine=${ENGINE:-<none: list-tags/verify-only do not build>}  image=${IMAGE}  src=${SRC}"

remove_src() {
    if [ -e "$SRC/.git" ] && [ -d "$LLAMA_DIR/.git" ]; then
        git -C "$LLAMA_DIR" worktree remove --force "$SRC" 2>/dev/null && return 0
    fi
    rm -rf "$SRC"
}

verify_src() {
    local have
    have="$(git -C "$SRC" rev-parse HEAD^{tree} 2>/dev/null || true)"
    [ "$have" = "$tree" ] || die "source at $SRC has tree ${have:-<none>}, expected $tree"
}

prepare_src() {
    if [ -d "$SRC" ]; then
        if git -C "$SRC" rev-parse --git-dir >/dev/null 2>&1; then
            local have
            have="$(git -C "$SRC" rev-parse HEAD^{tree} 2>/dev/null || true)"
            if [ "$have" = "$tree" ]; then
                echo "==> reusing prepared source at $SRC (tree $tree)"
                return 0
            fi
            [ "$FORCE" -eq 1 ] || die "$SRC is not the release tree (have ${have:-none}); --force to recreate"
        else
            [ "$FORCE" -eq 1 ] || die "$SRC exists and is not a git checkout; --force to recreate"
        fi
        echo "==> removing stale $SRC"
        remove_src
    fi

    if [ -d "$LLAMA_DIR/.git" ] && git -C "$LLAMA_DIR" cat-file -e "${tip}^{commit}" 2>/dev/null; then
        echo "==> creating worktree $SRC at $tip (borrowed from $LLAMA_DIR)"
        git -C "$LLAMA_DIR" worktree add --detach "$SRC" "$tip"
    else
        echo "==> reconstructing $SRC from the ${base} tarball + apply-all.sh"
        mkdir -p "$SRC"
        curl -fsSL -o "$SRC/.llama-base.tar.gz" "${UPSTREAM_TARBALL}/${base}"
        tar -xzf "$SRC/.llama-base.tar.gz" -C "$SRC" --strip-components=1
        rm -f "$SRC/.llama-base.tar.gz"
        git -C "$SRC" init -q .
        git -C "$SRC" add -A -f
        git -C "$SRC" -c user.email=ci@rdna-boosts.invalid -c user.name="rdna-boosts" \
            commit -q -m "llama.cpp ${base} (base)"
        RDNA_BRANCH=rdna-boosts bash "$REPO_DIR/scripts/apply-all.sh" "$SRC"
    fi
    verify_src
}

rocm_full() { case "$1" in 7.2) echo 7.2.4;; 7.14.1) echo 7.14.1;; 10.2) echo 10.2.0;; *) return 1;; esac; }
rocm_suffix() { case "$1" in 7.2) echo complete;; 7.14.1|10.2) echo full;; *) return 1;; esac; }

validate_rocm() {
    local v
    for v in $ROCM_LINES; do
        rocm_full "$v" >/dev/null || die "unsupported ROCm release line: $v (7.2, 7.14.1, 10.2; 10.1 was retired 2026-11-23 -- its hipBLASLt 1.4 carries the per-start solution container, GREEDY-PURITY.md §44)"
        if [ "$v" = "7.2" ]; then
            echo "WARNING: ROCm 7.2 (-complete) builds are much slower; expect a long build" >&2
        fi
        if [ "$v" = "7.14.1" ]; then
            echo "NOTE: ROCm 7.14.1 is retired from the release (2026-12-02, cold-builder cost); building it" >&2
            echo "      on request only -- no release tag is expected to carry its images any more" >&2
        fi
    done
}

tags_for() { # $1=target  $2=rocm-line
    case "$1" in
        full)
            # `full` is THE published image (one shape: every binary + the Python tooling, server entrypoint),
            # so it owns the moving aliases too
            local t="$IMAGE:full-rocm-$2 $IMAGE:full-rocm-$2-$base $IMAGE:full-rocm-$2-$release $IMAGE:rocm-$2 $IMAGE:rocm-$2-$release"
            [ "$2" = "10.2" ] && t="$t $IMAGE:latest"
            echo "$t" ;;
        light)  echo "$IMAGE:light-rocm-$2 $IMAGE:light-rocm-$2-$base $IMAGE:light-rocm-$2-$release" ;;
        server) echo "$IMAGE:server-rocm-$2 $IMAGE:server-rocm-$2-$base $IMAGE:server-rocm-$2-$release" ;;
        *) die "unknown target: $1" ;;
    esac
}

# every tag this configuration builds and pushes, one per line
all_tags() {
    local v t tag
    for v in $ROCM_LINES; do
        for t in $TARGETS; do
            for tag in $(tags_for "$t" "$v"); do echo "$tag"; done
        done
    done
}

# Push one tag under a BOUNDED per-attempt timeout with bounded retries.  A degraded network path to
# ghcr.io can leave `podman push` stalled on a retransmitting TCP socket for tens of minutes to hours
# (2026-12-15: r535-r540 each died that way with `use of closed network connection`, or sat until a
# reboot); podman's internal retry is pinned to 1 so this loop owns the timeout and emits a clear line.
push_tag() { # $1=full tag reference
    local tag="$1" n=1 rc=0
    local -a retry_args=()
    [ "${ENGINE:-}" = podman ] && retry_args=(--retry 1)
    while :; do
        echo "==> pushing $tag (attempt $n/$PUSH_ATTEMPTS, timeout ${PUSH_TIMEOUT}s)"
        rc=0
        timeout --signal=TERM --kill-after=30 "$PUSH_TIMEOUT" \
            "$ENGINE" push "${retry_args[@]}" "$tag" || rc=$?
        if [ "$rc" -eq 0 ]; then
            return 0
        fi
        if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
            echo "ERROR: push of $tag timed out after ${PUSH_TIMEOUT}s (stalled registry connection)" >&2
        else
            echo "ERROR: push of $tag failed (rc=$rc)" >&2
        fi
        if [ "$n" -ge "$PUSH_ATTEMPTS" ]; then
            return "$rc"
        fi
        n=$((n + 1))
        echo "==> retrying $tag in ${PUSH_RETRY_DELAY}s"
        sleep "$PUSH_RETRY_DELAY"
    done
}

# Does the image REF resolve in the registry?  Prints `PRESENT <digest>` / `ABSENT` / `UNKNOWN` and returns
# 0 / 1 / 2.  REF is a FULL reference (`registry/repo:tag`, what `tags_for` emits).
#
# Why this exists (GitHub issue #364): the r358 release images never appeared, and the only evidence was a
# reporter's `manifest unknown` a day later -- because the build loop treated a push's exit status as proof of
# publication.  A push can succeed into a registry view nobody reads, a tag can be missing after a partial run,
# and a stale worker can fail before it pushes anything at all.  So ask the REGISTRY, per tag.
#
# ABSENT is only reported on a definite "there is no such manifest" (a 404-equivalent from the registry API) --
# an unreachable registry, an auth failure or a timeout reads UNKNOWN, never PASS (this repo's tooling rule: say
# UNKNOWN rather than guess).  `skopeo inspect` is used when available because it is registry-agnostic and reads
# the same credential files the push used; otherwise ghcr.io is probed directly over its v2 API with an anonymous
# pull token (the package is public), which needs only curl + jq.  The digest is carried because a MOVING tag
# (`latest`, `rocm-10.2`, `server-rocm-7.14.1`) that exists but still points at the PREVIOUS release is the
# other half of the issue #364 report, and only a digest comparison sees it.
registry_probe() { # $1=full image reference (registry/repo:tag)
    local ref="$1" out code token digest
    if command -v skopeo >/dev/null 2>&1; then
        if out="$(timeout 120 skopeo inspect --no-tags --retry-times 3 "docker://$ref" 2>&1)"; then
            digest="$(printf '%s' "$out" | jq -r '.Digest // empty' 2>/dev/null || true)"
            echo "PRESENT ${digest:--}"; return 0
        fi
        case "$out" in
            *"manifest unknown"*|*"name unknown"*|*"not found"*) echo ABSENT; return 1 ;;
            *) echo UNKNOWN; return 2 ;;
        esac
    fi
    case "$ref" in
        ghcr.io/*)
            # the token scope is per REPOSITORY (`owner/repo`), never per tag: `ref` carries the tag, so strip it
            local path="${ref#ghcr.io/}"
            path="${path%%:*}"
            token="$(timeout 60 curl -fsSL \
                "https://ghcr.io/token?scope=repository:${path}:pull&service=ghcr.io" 2>/dev/null \
                | jq -r '.token // empty' 2>/dev/null || true)"
            [ -n "$token" ] || { echo UNKNOWN; return 2; }
            code="$(timeout 90 curl -s -o /dev/null -D - -w '%{http_code}' \
                -H "Authorization: Bearer $token" \
                -H 'Accept: application/vnd.oci.image.manifest.v1+json, application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.v2+json, application/vnd.docker.distribution.manifest.list.v2+json' \
                "https://ghcr.io/v2/${path}/manifests/${ref##*:}" 2>/dev/null || true)"
            digest="$(printf '%s' "$code" | sed -n 's/^[Dd]ocker-[Cc]ontent-[Dd]igest: *//p' | tr -d '\r' | sed -n '1p')"
            code="$(printf '%s' "$code" | tail -1)"
            case "$code" in
                200) echo "PRESENT ${digest:--}"; return 0 ;;
                404) echo ABSENT; return 1 ;;
                *)   echo UNKNOWN; return 2 ;;
            esac ;;
    esac
    echo UNKNOWN; return 2
}

short_digest() { local d="${1#sha256:}"; echo "sha256:${d:0:12}"; }

# Assert every tag THIS release owes is present AND that each moving tag resolves to this release's image.
# Returns 1 on any MISSING / STALE (defect) or UNKNOWN (unverifiable -- a check must not pass on ignorance).
verify_published() {
    local tag state kind digest missing=0 unknown=0 stale=0 total=0 mod_bad=0
    local -A digests=()
    echo "==> verifying the ${release} tags resolve in the registry ($IMAGE)"
    for tag in $(all_tags); do
        total=$((total + 1))
        state="$(registry_probe "$tag" || true)"
        kind="${state%% *}"
        case "$kind" in
            PRESENT) digest="${state#PRESENT }"; digests["$tag"]="$digest"
                     echo "    PRESENT  $tag  $(short_digest "$digest")" ;;
            ABSENT)  echo "    MISSING  $tag  (manifest unknown)"; missing=$((missing + 1)) ;;
            *)       echo "    UNKNOWN  $tag  (registry unreachable, auth refused or probe timed out)"; unknown=$((unknown + 1)) ;;
        esac
    done

    # A moving tag that exists but still points at the PREVIOUS release is the symptom the reporter also named
    # (`latest` and `server-rocm-7.14.1` still reported r353).  Every `X-<release>` tag must share its digest
    # with the moving `X`; `latest` must be the 10.2 server image of this release.
    for tag in "${!digests[@]}"; do
        case "$tag" in
            *-"$release") kind="${tag%-"$release"}"
                if [ -n "${digests[$kind]:-}" ] && [ "${digests[$kind]}" != "${digests[$tag]}" ] \
                   && [ "${digests[$kind]}" != "-" ] && [ "${digests[$tag]}" != "-" ]; then
                    echo "    STALE    $kind  ($(short_digest "${digests[$kind]}") != ${release} $(short_digest "${digests[$tag]}"))"
                    stale=$((stale + 1))
                fi ;;
        esac
    done
    local lt="$IMAGE:latest" ref="$IMAGE:server-rocm-10.2-$release"
    if [ -n "${digests[$lt]:-}" ] && [ -n "${digests[$ref]:-}" ] \
       && [ "${digests[$lt]}" != "${digests[$ref]}" ] \
       && [ "${digests[$lt]}" != "-" ] && [ "${digests[$ref]}" != "-" ]; then
        echo "    STALE    latest  ($(short_digest "${digests[$lt]}") != server-rocm-10.2-${release} $(short_digest "${digests[$ref]}"))"
        stale=$((stale + 1))
    fi

    # THE MODULE'S ARCHITECTURE COVERAGE, asked of the ARTEFACT.  Issue #453's second half: the r463 and r467 images
    # both shipped a `libggml-multi-ar.so` built for ONE architecture (`gfx1030`, the head of the default list) while
    # serving eleven, and every tag resolved perfectly the whole time -- a registry query cannot see inside a `.so`.
    # The image grades itself: its `io.github.stew675.rdna-boosts.arches` label says which architectures it serves, and
    # the same script the Dockerfile runs at build time reads the module out of the image and checks it.  One pull, of
    # the published `full` image of the 10.2 line.
    local mod_ref="$IMAGE:full-rocm-10.2-$release" tmp_obj="" arch_list="" rc=0
    if ! command -v "${ENGINE:-podman}" >/dev/null 2>&1; then
        echo "    UNKNOWN  module coverage of $mod_ref  (no container engine to read the file out of the image)"
        unknown=$((unknown + 1))
    elif [ "${digests[$mod_ref]:-ABSENT}" = "ABSENT" ]; then
        echo "    MISSING  module coverage of $mod_ref  (no image to grade)"
        missing=$((missing + 1))
    else
        # The list is read with the IMAGE's OWN llvm-objdump, inside the container.  Not with the host's: a host with
        # no ROCm install (the worker) has none, and a guard that reads "carries nothing" on a MISSING TOOL is a false
        # negative -- r468's first --verify-only run failed a CORRECT eleven-architecture image that way.
        #
        # THE PULL IS ITS OWN STEP, AND IT IS BOUNDED.  `podman run` pulls a missing image implicitly, and a registry
        # blob request that never completes has no short read timeout: on 2026-12-11 an r479 `--verify-only` on the
        # primary box sat 4.5 min with 6.8 GB written and a FLAT staging dir, asleep on a registry socket, inside
        # `timeout 3600` -- i.e. up to an hour of a release step looking like "nothing running".  So: announce the
        # pull, bound it separately (CONTAINER_PULL_TIMEOUT, default 900 s), then run with `--pull=never` so the
        # graded run cannot hide a second one.  A pull that fails or times out is an UNKNOWN, not a hang: this step
        # grades a published artefact, and the worker that BUILT it grades it on the box whose store already holds
        # the layers (that is the r479 path this box took).
        tmp_obj="$(mktemp)"
        if ! timeout "${CONTAINER_PULL_TIMEOUT:-900}" "${ENGINE:-podman}" pull --quiet "$mod_ref" >&2; then
            echo "    UNKNOWN  module coverage of $mod_ref  (the image is not local and the pull failed or hit" \
                 "CONTAINER_PULL_TIMEOUT=${CONTAINER_PULL_TIMEOUT:-900}s; pull it by hand, then re-run)"
            unknown=$((unknown + 1))
            rm -f "$tmp_obj"
            tmp_obj=""
        elif timeout 3600 "${ENGINE:-podman}" run --rm --pull=never \
                --entrypoint /opt/rocm/llvm/bin/llvm-objdump "$mod_ref" \
                --offloading /app/libggml-multi-ar.so >"$tmp_obj" 2>/dev/null && [ -s "$tmp_obj" ]; then
            arch_list="$(timeout 120 "${ENGINE:-podman}" image inspect \
                --format '{{index .Labels "io.github.stew675.rdna-boosts.arches"}}' "$mod_ref" 2>/dev/null || true)"
            [ "$arch_list" = "<no value>" ] && arch_list=""
            rc=0
            "$REPO_DIR/.devops/check-module-arches.sh" --arch-list-from "$tmp_obj" - "$arch_list" 2>&1 \
                | sed 's/^/    /' || rc=$?
            if [ "$rc" -eq 0 ]; then
                echo "    MODULE   $mod_ref  (covers '${arch_list:-the default list}')"
            elif [ "$rc" -eq 2 ]; then
                echo "    UNKNOWN  module coverage of $mod_ref  (this host cannot read the module's device code)"
                unknown=$((unknown + 1))
            else
                echo "    MODULE   $mod_ref  DOES NOT COVER THE ARCHITECTURES THE IMAGE SERVES -- rebuild it (issue #453)" >&2
                mod_bad=$((mod_bad + 1))
            fi
        else
            echo "    UNKNOWN  module coverage of $mod_ref  (the image's llvm-objdump could not read /app/libggml-multi-ar.so)"
            unknown=$((unknown + 1))
        fi
        [ -n "$tmp_obj" ] && rm -f "$tmp_obj"
    fi

    if [ "$missing" -gt 0 ] || [ "$unknown" -gt 0 ] || [ "$stale" -gt 0 ] || [ "$mod_bad" -gt 0 ]; then
        echo "==> FAILED: $missing missing, $stale stale, $mod_bad module-coverage, $unknown unverifiable, $((total - missing - unknown))/$total present (release ${release})" >&2
        return 1
    fi
    echo "==> OK: all $total tags for ${release} resolve and every moving tag carries this release"
}

# Build the collective module for the arch list this run would ship, and grade its coverage (see the usage text for
# why this is a cheap instrument and not a substitute for the image's own guard).
check_module() {
    local arch_list dir mod ccache_flags=() rocm_dir toolchain=()
    if [ -n "$ARCH" ]; then
        arch_list="$ARCH"
    else
        arch_list="$(sed -n "s/^ARG ROCM_DOCKER_ARCH='\{0,1\}\([^']*\)'\{0,1\}$/\1/p" "$DOCKERFILE" | head -1)"
    fi
    [ -n "$arch_list" ] || die "no ROCM_DOCKER_ARCH in $DOCKERFILE and no --arch given"
    command -v ccache >/dev/null 2>&1 && ccache_flags=(
        -DCMAKE_HIP_COMPILER_LAUNCHER=ccache -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache)
    # Depend mode + namespace: see scripts/scratch-tree.sh (issue #659).
    export CCACHE_DEPEND="${CCACHE_DEPEND:-1}"
    export CCACHE_NAMESPACE="${CCACHE_NAMESPACE:-rdna-boosts-hip-depend}"
    # The tree's headers must come before /usr/include, exactly as ~/bin/build-llama-rocm does it: Fedora keeps a
    # complete ROCm 7.1 install there, clang injects its own --hip-path/include AFTER it, and 7.1's amd_hip_bf16.h
    # calls __ocml_* intrinsics that a 10.2 clang no longer declares -- the module then fails to compile for gfx1030
    # with "use of undeclared identifier '__ocml_log2_f32'".  `-isystem` wins over /usr/include; `-I` does not.
    rocm_dir="${ROCM_DIR:-/opt/rocm-10.2.0-gfx120X}"
    [ -d "$rocm_dir" ] || rocm_dir="${ROCM_PATH:-}"
    [ -n "$rocm_dir" ] && [ -d "$rocm_dir" ] || die "no ROCm tree found (set ROCM_DIR=/opt/rocm-<version>-gfxNNN)"
    toolchain=(-DCMAKE_HIP_FLAGS="-isystem$rocm_dir/include")
    [ -x "$rocm_dir/lib/llvm/bin/clang" ] && toolchain+=(-DCMAKE_HIP_COMPILER="$rocm_dir/lib/llvm/bin/clang")

    prepare_src
    dir="$SRC/build-multi-ar-check"
    echo "==> building libggml-multi-ar.so for: $arch_list (ROCm $rocm_dir)"
    cmake -S "$SRC" -B "$dir" -DGGML_HIP=ON -DGGML_HIP_RCCL=ON \
        -DAMDGPU_TARGETS="${arch_list// /;}" \
        -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON \
        -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF "${ccache_flags[@]}" "${toolchain[@]}" \
        >"$SRC/build-multi-ar-check-configure.log" 2>&1 \
        || die "configure failed (see $SRC/build-multi-ar-check-configure.log)"
    cmake --build "$dir" -j"$(nproc)" --target ggml-multi-ar \
        || die "the module did not build"
    mod="$(ls -1 "$dir/bin/libggml-multi-ar.so" "$dir/ggml/src/ggml-hip/libggml-multi-ar.so" 2>/dev/null | head -1)"
    [ -n "$mod" ] || die "no libggml-multi-ar.so in $dir"
    echo "==> grading $mod ($(du -h "$mod" | cut -f1))"
    "$REPO_DIR/.devops/check-module-arches.sh" "$mod" "$arch_list" || die "the module does not cover $arch_list"
    echo "==> OK: a module built for this arch list covers every architecture in it"
    echo "    (the image builds its OWN module from its own ROCm line and re-grades the shipped file in three stages)"
}

# The line set is refused BEFORE any source prep: a retired line must fail in a second with the reason
# (issue #364 -- that message existed, but only after minutes of prep, and only in a worker's own log).
validate_rocm

if [ "$LIST_TAGS" -eq 1 ]; then
    all_tags
    exit 0
fi

if [ "$VERIFY_ONLY" -eq 1 ]; then
    verify_published || exit 1
    exit 0
fi

if [ "$CHECK_MODULE" -eq 1 ]; then
    check_module || exit 1
    exit 0
fi

[ -n "$ENGINE" ] || die "neither podman nor docker is installed (needed to build; --list-tags/--verify-only do not)"

prepare_src
cp -f "$DOCKERIGNORE" "$SRC/.dockerignore"
echo "==> wrote build-context .dockerignore"
# the collective module's architecture guard: ONE implementation, run by the Dockerfile in three stages and by
# `--verify-only` against the published image.  It travels in the context because the context is the llama.cpp tree.
cp -f "$REPO_DIR/.devops/check-module-arches.sh" "$SRC/check-module-arches.sh"
echo "==> wrote build-context check-module-arches.sh"

if [ "$PREPARE_ONLY" -eq 1 ]; then
    echo "==> prepare-only: $SRC is ready (tree $tree)"
    exit 0
fi

avail_kb="$(df -Pk "$SRC" | awk 'NR==2 {print $4}')"
if [ "${avail_kb:-0}" -lt 60000000 ]; then
    echo "WARNING: only $((avail_kb/1024/1024)) GiB free on the source filesystem; the two full lines plus build layers can need ~80-120 GiB" >&2
fi

BUILD_DATE="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

for v in $ROCM_LINES; do
    rocm_version="$(rocm_full "$v")"
    suffix="$(rocm_suffix "$v")"
    for t in $TARGETS; do
        tags="$(tags_for "$t" "$v")"
        targs=()
        for tag in $tags; do targs+=(-t "$tag"); done

        barg=(
            --build-arg "ROCM_VERSION=$rocm_version"
            --build-arg "AMDGPU_VERSION=$rocm_version"
            --build-arg "ROCM_IMAGE_SUFFIX=$suffix"
            --build-arg "BUILD_DATE=$BUILD_DATE"
            --build-arg "APP_VERSION=$base"
            --build-arg "APP_REVISION=$base"
            --build-arg "RELEASE_TAG=$release"
            --build-arg "RELEASE_TIP=$tip"
            --build-arg "RELEASE_BLOCKS=$n_blocks"
        )
        [ -n "$ARCH" ] && barg+=(--build-arg "ROCM_DOCKER_ARCH=$ARCH")

        # the Dockerfile's default matrix, read from the file so the log names what was really built
        # (an arch-less build used to print no arch at all, which made "does this image carry gfx1102?"
        # unanswerable from the worker's log -- issue #404)
        arch_eff="$ARCH"
        if [ -z "$arch_eff" ]; then
            arch_eff="$(sed -n "s/^ARG ROCM_DOCKER_ARCH='\{0,1\}\([^']*\)'\{0,1\}$/\1/p" "$DOCKERFILE" | head -1)"
        fi

        echo
        echo "==> [$v/$t] building (ROCm $rocm_version-$suffix, arch ${arch_eff:-<Dockerfile default>})"
        echo "    tags: $tags"
        time "$ENGINE" build $NO_CACHE \
            -f "$DOCKERFILE" --target "$t" \
            "${barg[@]}" "${targs[@]}" "$SRC"

        if [ "$PUSH" -eq 1 ]; then
            for tag in $tags; do
                push_tag "$tag"
            done
        fi
    done
done

echo
if [ "$PUSH" -eq 1 ]; then
    # A push's exit status is NOT proof of publication (issue #364: the r358 images never existed while the
    # build exits before them looked fine).  Ask the registry about every tag this release owes, on the box
    # that pushed them, BEFORE the local prune and the registry retention run -- so a missing tag fails the
    # build/push step loudly (the worker's watcher then files the failure issue) instead of turning up in a
    # user report a day later.
    echo "==> verifying every pushed tag resolves in the registry (a push that returns 0 is not proof)"
    verify_published || die "one or more expected tags do not resolve in the registry -- the images are NOT fully published.  Re-check with: scripts/build-containers.sh --verify-only"
    echo "==> pushed:"
else
    echo "==> built (not pushed; pass --push to publish):"
fi
all_tags | sed 's/^/    /'

# Optional local cleanup: drop the images we just built, stale buildah working
# containers and their pinned intermediate images, but keep the (expensive) base
# images and the ccache store so the next build does not re-pull or recompile
# from cold.  `podman image prune -f` alone cannot remove the intermediates:
# every build leaves external buildah working containers behind, and they pin
# the old build-stage images (2026-12-25: 107 stale containers / ~44 GiB).
if [ "$PRUNE" -eq 1 ]; then
    echo
    echo "==> pruning locally built images for $IMAGE (base images + ccache store kept)"
    imgs="$("$ENGINE" images --format '{{.Repository}}:{{.Tag}}' | grep -F "$IMAGE:" || true)"
    if [ -n "$imgs" ]; then
        # shellcheck disable=SC2086
        "$ENGINE" rmi -f $imgs
    fi
    if [ "$ENGINE" = podman ] && [ -f "$REPO_DIR/scripts/cleanup-podman.py" ]; then
        python3 "$REPO_DIR/scripts/cleanup-podman.py" --engine "$ENGINE" \
            || echo "WARNING: local podman cleanup failed; continuing" >&2
    fi
    "$ENGINE" image prune -f
fi

# Registry retention: GHCR keeps every manifest ever pushed (an index plus one
# version per architecture, and the manifest a moving tag left behind).  Prune
# outside the rolling window, always keeping the current release's base tags so
# the images just pushed can never be deleted.  A GitHub bulk-delete throttle is
# a warning, not a failure: the images are published either way.  Requires the
# `delete:packages` token scope (gh auth refresh -h github.com -s delete:packages).
if [ "$PUSH" -eq 1 ] && [ "$CLEANUP" -eq 1 ]; then
    echo
    echo "==> pruning GHCR versions outside the last $KEEP_DAYS days (base $base kept)"
    if ! python3 "$REPO_DIR/scripts/cleanup-ghcr.py" \
            --package "${IMAGE##*/}" --keep-days "$KEEP_DAYS" --keep-base "$base" --apply; then
        echo "WARNING: GHCR cleanup failed; the images are pushed.  Re-run:" >&2
        echo "  scripts/cleanup-ghcr.py --package ${IMAGE##*/} --keep-days $KEEP_DAYS --keep-base $base --apply" >&2
    fi
fi
