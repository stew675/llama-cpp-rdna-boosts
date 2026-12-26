#!/usr/bin/env bash
# Release container-image watcher for a dedicated build worker (e.g. `radiance`).
#
# Why this exists: the ROCm release images are built and pushed LOCALLY, not in CI
# (a tag-driven matrix took ~5 h and a failed run wrote no cache).  On the primary
# box that ties up the machine for tens of minutes per release.  This script lets a
# separate, beefier worker poll the delivery repo for a new release tag and run
# `scripts/build-containers.sh --push` in the background (cron or a systemd timer).
#
# It fetches tags, finds the newest release tag (`v<blocks>-<base>-r<N>`) BY TAG
# CREATION DATE, and if it differs from the last successfully pushed tag, exports that
# tag into a private directory (never checking out the shared delivery checkout) and
# runs the exported `scripts/build-containers.sh`.  The creation-date sort
# matters: a version sort (`-v:refname`) mis-orders tags across a re-base, because the
# base SHA is part of the tag name (`v12-<base>-rN`) and the next base need not sort
# higher.  The tag *pattern* must not pin the block count: the release id's `v<blocks>`
# component changed from `v12-` to `v13-` with the V2.0 (13-block) set at r107 and to
# `v14-` with the V2.1 (14-block) set at r109, and a hardcoded `v12-*` glob then
# silently reports "up to date" forever (it did for r107
# and r108, caught 2026-10-22).  A `flock` prevents two builds at once and a state
# file stops a tag being rebuilt.  See CONTAINERS.md, "Offload the image build".
#
# Env (all optional):
#   RDNA_REPO     delivery repo checkout      (default $HOME/llama-cpp-rdna-boosts)
#   LLAMA_DIR     llama.cpp checkout          (default $HOME/llama.cpp; passed as LLAMA_CPP_DIR)
#   STATE_DIR     state + logs                (default $HOME/.cache/rdna-containers)
#   ROCM_LINES    ROCm release lines to OVERRIDE the tag's own default with.  Leave it unset:
#                 the line list is a property of the release, so it comes from the tag's
#                 scripts/build-containers.sh (see the note at the assignment below).
#   BUILD_EXTRA   extra args for build-containers.sh (e.g. "--no-cleanup")
#   FORCE_TAG     build this tag even if it equals the last-built marker
#   MAX_ATTEMPTS  failed attempts before this tag stops being retried automatically
#                 (default 3).  A release that keeps failing must not rebuild forever:
#                 cron is every 10 min and one build is 10-40 min, so an unfixed
#                 failure pins the box indefinitely.
#   KEEP_LOGS     build logs to keep in STATE_DIR (default 10; one is ~8 MB)
#   NOTIFY        file/update a GitHub issue when a tag fails or parks (default 1; 0 = log only)
#   NOTIFY_REPO   repo to file it in (default: this checkout's `origin`, via gh).  The issue closes
#                 itself on the next successful build of the same tag.
#   BUILD_TIMEOUT overall build+push timeout seconds (default 14400 = 4 h; a last-resort bound around
#                 the tag's own script, which bounds each push itself).
#   SUPERSEDE_ABORT  abort a running build when a newer release tag appears (default 1; when
#                 FORCE_TAG is set the default is 0 so an explicit rebuild is not cancelled;
#                 set SUPERSEDE_ABORT=1/0 to override either way).
#   SUPERSEDE_POLL   seconds between tag checks while a build runs (default 60).
#
# THE FAILURE SIGNAL (GitHub issue #364): a failed tag used to be visible only in this script's own
# watch.log.  From r354 to r358 every build died in 4 s, cron wrote "has failed 3 times; not retrying"
# every 10 minutes for a day, and nobody saw it -- a reporter did.  A failure, a park and a recovery are
# now all filed as an issue, exactly once per state change (no 10-minute comment storm).
#
# Exit: 0 = nothing to do, a build succeeded, or this tag already failed MAX_ATTEMPTS
#            times (reported in the log); 1 = a build/push failed and may be retried.
set -euo pipefail

# cron has a minimal PATH and no login session; rootless podman needs XDG_RUNTIME_DIR.
export PATH="$HOME/.local/bin:$HOME/bin:/usr/local/bin:/usr/bin:/bin"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"

# GHCR credential: keep a PERSISTENT copy so cron never depends on the login
# session's temporary $XDG_RUNTIME_DIR/containers/auth.json (it is lost on
# logout/reboot).  Refresh it from the gh token on every run.  `gh auth status`
# must be authenticated with write:packages (push) and delete:packages (prune).
export REGISTRY_AUTH_FILE="${REGISTRY_AUTH_FILE:-$HOME/.config/containers/auth.json}"
if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
    mkdir -p "$(dirname "$REGISTRY_AUTH_FILE")"
    gh auth token | podman login --authfile "$REGISTRY_AUTH_FILE" ghcr.io \
        -u "${GHCR_USER:-stew675}" --password-stdin >/dev/null 2>&1 || true
fi

RDNA_REPO="${RDNA_REPO:-$HOME/llama-cpp-rdna-boosts}"
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
STATE_DIR="${STATE_DIR:-$HOME/.cache/rdna-containers}"
# The ROCm line set is NOT defaulted here, and it is passed through only when the operator sets it.
# `build-containers.sh` in the checked-out TAG owns the default, so a worker whose copy of THIS file is
# stale can no longer pin a retired line: on 2026-11-23 (r359-wip) the delivery dropped ROCm 10.1 and
# made build-containers.sh REFUSE it, while the radiance worker still ran a copy from 2026-11-07 that
# hardcoded "7.14.1 10.1" and always passed `--rocm` explicitly.  Every release from r354 to r358 died
# ~4 s in with `unsupported ROCm release line: 10.1` and never published an image; nobody saw it because
# the only trace was this script's own watch.log (GitHub issue #364, found by a reporter).  Never
# re-introduce a line list default here -- the tag is the source of truth.
ROCM_ARGS=()
if [ -n "${ROCM_LINES:-}" ]; then
    ROCM_ARGS=(--rocm "$ROCM_LINES")
fi
BUILD_EXTRA="${BUILD_EXTRA:-}"
NOTIFY="${NOTIFY:-1}"
FORCE_TAG="${FORCE_TAG:-}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-3}"
KEEP_LOGS="${KEEP_LOGS:-10}"
BUILD_TIMEOUT="${BUILD_TIMEOUT:-14400}"

log() { echo "$(date -Is) $*"; }
case "$BUILD_TIMEOUT" in ''|*[!0-9]*|0) log "ERROR: BUILD_TIMEOUT must be a positive integer (got: $BUILD_TIMEOUT)"; exit 2 ;; esac
SUPERSEDE_ABORT="${SUPERSEDE_ABORT:-}"
if [ -z "$SUPERSEDE_ABORT" ]; then
    if [ -n "$FORCE_TAG" ]; then SUPERSEDE_ABORT=0; else SUPERSEDE_ABORT=1; fi
fi
case "$SUPERSEDE_ABORT" in 0|1) ;; *) log "ERROR: SUPERSEDE_ABORT must be 0 or 1 (got: $SUPERSEDE_ABORT)"; exit 2 ;; esac
SUPERSEDE_POLL="${SUPERSEDE_POLL:-60}"
case "$SUPERSEDE_POLL" in ''|*[!0-9]*|0) log "ERROR: SUPERSEDE_POLL must be a positive integer (got: $SUPERSEDE_POLL)"; exit 2 ;; esac

[ -d "$RDNA_REPO/.git" ] || { log "ERROR: not a git checkout: $RDNA_REPO"; exit 1; }
mkdir -p "$STATE_DIR"
EXPORT_DIR=""
cleanup_export() { [ -n "${EXPORT_DIR:-}" ] && rm -rf "$EXPORT_DIR" 2>/dev/null || true; }
trap cleanup_export EXIT

# One build at a time.
exec 9>"$STATE_DIR/.lock"
if ! flock -n 9; then
    log "another watcher/build is running; skipping"
    exit 0
fi

cd "$RDNA_REPO"

# Newest release tag by creation date.  `grep || true` keeps a tagless repo (or a fetch race) from
# tripping `set -o pipefail` and exiting before the caller can log anything.
latest_release_tag() {
    git tag -l --sort=-creatordate \
        | { grep -E '^v[0-9]+-[0-9a-f]+-r[0-9]+$' || true; } \
        | sed -n '1p'
}

if [ -n "$FORCE_TAG" ]; then
    tag="$FORCE_TAG"
else
    # `--force`: a RELEASE tag can legitimately be re-pointed -- the release flow tags, then lands a
    # trailing record commit and moves the tag onto it (r165 and r166 both did).  A plain `--tags`
    # fetch then REFUSES the update ("! [rejected] v... -> v... (would clobber existing tag)"), exits
    # 1, and under `set -e` kills this watcher on that line with no log output at all -- so every
    # later run died the same way and the new tag was never built (observed 2026-10-28, r166: 40 min
    # of silent 1-second runs, no line in watch.log).  The remote tag is the source of truth for a
    # release, so force it, and make a real fetch failure loud instead of silent.
    if ! git fetch --quiet --tags --force origin; then
        log "ERROR: git fetch --tags --force origin failed"
        exit 1
    fi
    # -creatordate, not -v:refname: the base SHA is in the tag name, so a re-base to a
    # "lower" base would otherwise be missed.  Release tags are annotated, so this is
    # the release order.
    # release tags are v<blocks>-<base>-r<N>; do NOT pin the block count (v12 -> v13 broke this)
    # `sed -n '1p'`, not `| head -1`: with `set -o pipefail`, head exits after the first line and
    # sends SIGPIPE to grep/git, so the whole pipeline returns 141 and `set -e` kills the watcher
    # BEFORE it logs anything.  That is silent under cron (the log simply stops), and it is what
    # stopped r232 and r233 from ever being built (2026-11-07: every run died on this line, rc 141).
    tag="$(latest_release_tag)"
    [ -n "$tag" ] || { log "no v<blocks>-<base>-r<N> release tag found"; exit 0; }
fi

built="$(cat "$STATE_DIR/last-built" 2>/dev/null || true)"
if [ "$tag" = "$built" ]; then
    log "up to date ($tag)"
    exit 0
fi

# A tag that keeps failing is not retried forever (see MAX_ATTEMPTS).  The counter is per
# tag, so a new release is always attempted; clearing the file (or FORCE_TAG) revives it.
FAILED_FILE="$STATE_DIR/failed-$tag"
ISSUE_FILE="$STATE_DIR/issue-$tag"
LOG="$STATE_DIR/build-$tag.log"
attempt=$(( $(cat "$FAILED_FILE" 2>/dev/null || echo 0) + 1 ))

# ---- the failure signal (GitHub issue #364) -------------------------------------------------------
# One issue per tag, titled "Release container images not published: <tag>", created on the first failure,
# commented only on a STATE CHANGE (a retry attempt that fails again is not news; a 10-minute comment storm
# from cron is worse than silence), and commented + closed on the next successful build.  Every gh call is
# bounded and non-fatal: a missing/expired token must never turn a build outcome into a script failure.
issue_title() { echo "Release container images not published: $tag"; }

notify_repo() {
    [ -n "${NOTIFY_REPO:-}" ] && { echo "$NOTIFY_REPO"; return 0; }
    timeout 60 gh repo view --json nameWithOwner -q .nameWithOwner 2>/dev/null || true
}

open_issue() { # $1=repo $2=title -> number, or empty
    timeout 90 gh issue list -R "$1" --state open --search "in:title \"$2\"" \
        --json number,title --jq ".[] | select(.title == \"$2\") | .number" 2>/dev/null | sed -n '1p' || true
}

signal() { # $1=state (failed|parked|recovered)  $2=one-line detail
    [ "$NOTIFY" = 1 ] || return 0
    local state="$1" detail="$2" repo title num seen mark body
    if ! command -v gh >/dev/null 2>&1; then
        log "WARNING: gh not installed; '$state' is recorded only in this log"
        return 0
    fi
    repo="$(notify_repo)"
    if [ -z "$repo" ]; then
        log "WARNING: cannot resolve the GitHub repo; '$state' is recorded only in this log (NOTIFY_REPO=... to pin it)"
        return 0
    fi
    title="$(issue_title)"
    # Reuse the recorded issue number before searching: if the maintainer DELETED the issue, reuse makes the
    # next comment fail with a warning instead of silently re-filing a fresh issue on every failure.
    num="$(cat "$ISSUE_FILE" 2>/dev/null || true)"
    case "$num" in ''|*[!0-9]*) num="" ;; esac          # never hand a URL/message to `gh issue comment`
    if [ -z "$num" ]; then
        num="$(open_issue "$repo" "$title")"
        case "$num" in ''|*[!0-9]*) num="" ;; esac
        if [ -n "$num" ]; then echo "$num" > "$ISSUE_FILE"; fi
    fi

    if [ "$state" = "recovered" ]; then
        if [ -n "$num" ]; then
            body="Recovered: **$tag** is published.

$detail

\`$0\` on \`$(hostname)\` cleared the failure marker; this issue closes itself."
            timeout 90 gh issue comment -R "$repo" "$num" --body "$body" >/dev/null 2>&1 \
                && timeout 90 gh issue close -R "$repo" "$num" --reason completed >/dev/null 2>&1 \
                && log "closed issue #$num ($title)" || log "WARNING: could not close issue #$num"
        fi
        rm -f "$STATE_DIR/notify-$tag" "$ISSUE_FILE"
        return 0
    fi

    # Suppress a repeat of the same state at the same attempt (cron runs every 10 minutes).
    mark="$state/attempt-$attempt"
    seen="$(cat "$STATE_DIR/notify-$tag" 2>/dev/null || true)"
    body="The release container images for **$tag** have NOT been published.

| | |
|---|---|
| state | \`$state\` |
| tag | \`$tag\` |
| host | \`$(hostname)\` |
| attempt | $attempt/$MAX_ATTEMPTS |
| detail | $detail |
| build log | \`$LOG\` |

"
    if [ "$state" = "parked" ]; then
        body+="This tag will **not be retried automatically** (\`MAX_ATTEMPTS=$MAX_ATTEMPTS\`).  Fix the cause, then:

\`\`\`bash
rm -f \"$FAILED_FILE\"
FORCE_TAG=$tag $0
\`\`\`
"
    else
        body+="It will be retried by cron (every 10 minutes, up to $MAX_ATTEMPTS attempts).  The last lines of the build log:

\`\`\`
$(tail -40 "$LOG" 2>/dev/null || echo '<no log>')
\`\`\`
"
    fi
    body+="
This issue is the container-build failure signal (GitHub issue #364); it closes itself when the tag publishes."

    if [ -z "$num" ]; then
        if num="$(printf '%s' "$body" | timeout 120 gh issue create -R "$repo" --title "$title" --body-file - 2>/dev/null | sed -n 's|.*/issues/\([0-9]*\).*|\1|p' | sed -n '1p')"; then
            case "$num" in
                ''|*[!0-9]*) log "WARNING: gh issue create returned no issue number (the issue may still have been filed)"; num="" ;;
                *)           log "filed issue #$num ($title)"; echo "$num" > "$ISSUE_FILE" ;;
            esac
        else
            log "WARNING: could not file the failure issue ($title)"
        fi
    elif [ "$seen" != "$mark" ]; then
        printf '%s' "$body" | timeout 120 gh issue comment -R "$repo" "$num" --body-file - >/dev/null 2>&1 \
            && log "commented on issue #$num ($state, attempt $attempt)" \
            || log "WARNING: could not comment on issue #$num (it may have been deleted; not re-filing)"
    fi
    echo "$mark" > "$STATE_DIR/notify-$tag"
    return 0
}

if [ -f "$FAILED_FILE" ] && [ "$attempt" -gt "$MAX_ATTEMPTS" ]; then
    if [ "$(cat "$STATE_DIR/notify-$tag" 2>/dev/null || true)" != "parked/attempt-$attempt" ]; then
        log "ERROR: $tag has failed $((attempt - 1)) times; not retrying (fix it, then remove $FAILED_FILE)"
        signal parked "failed $((attempt - 1)) times; automatic retries are exhausted"
    fi
    exit 0
fi

log "new release $tag (last built: ${built:-none}); building (attempt $attempt/$MAX_ATTEMPTS)"

# Every failure path counts the same way, so a tag that can never build stops being retried
# (MAX_ATTEMPTS).  Exits 1 while attempts remain, so cron/`set -e` still reports the failure.
fail() {
    echo "$attempt" > "$FAILED_FILE"
    local newer=""
    if [ -z "$FORCE_TAG" ]; then
        # A newer release tag may have been pushed while this (long) build ran -- refresh before deciding
        # whether this failure is already superseded.  Bounded: a flaky GitHub connection must not delay
        # the failure report for long.
        timeout 60 git fetch --quiet --tags --force origin >/dev/null 2>&1 || true
        newer="$(latest_release_tag)"
    fi
    if [ -n "$newer" ] && [ "$newer" != "$tag" ]; then
        log "ERROR: $* (attempt $attempt/$MAX_ATTEMPTS); not built -- superseded by $newer, no failure issue filed"
        exit 1
    fi
    log "ERROR: $* (attempt $attempt/$MAX_ATTEMPTS); not built"
    signal failed "$*"
    exit 1
}

# Materialise the tag's own tree into a private export and run its scripts from there.
# NEVER `git checkout` the shared delivery checkout: another process (the release flow or
# the validation cron) may switch it mid-build.  That is how r641 applied r642's patches
# under r641's release.json and failed its tree assertion (WORKLOG 261225.034).
if ! git fetch --quiet --tags --force origin; then
    fail "git fetch --tags --force origin failed"
fi
want_rev="$(git rev-parse --verify -q "${tag}^{commit}" || true)"
[ -n "$want_rev" ] || fail "cannot resolve $tag to a commit"
EXPORT_DIR="$(mktemp -d "$STATE_DIR/src-$tag.XXXXXX")" || fail "cannot create export dir for $tag"
if ! git archive --format=tar "$want_rev" | tar -x -C "$EXPORT_DIR"; then
    fail "cannot export $tag ($want_rev) to $EXPORT_DIR"
fi
[ -f "$EXPORT_DIR/scripts/build-containers.sh" ] || fail "exported $tag has no scripts/build-containers.sh"
log "$tag exported at $want_rev to $EXPORT_DIR"

# LLAMA_DIR is forwarded so build-containers.sh can borrow the canonical tip when
# present; otherwise it reconstructs the tree from the base tarball + the patches.
# --prune keeps the local disk bounded: after a successful push it removes the
# images just built and any dangling build layers, but keeps the ROCm base images
# and the ccache store (both bounded: ~20 GB/base and CCACHE_MAXSIZE=80G).  A
# failed push aborts before the prune (build-containers.sh is `set -e`), so a
# broken image is left for inspection.
# --force: `--src` is a DISPOSABLE materialized tree, so a stale one (a previous
# release's tree) must never silently block a new release's build -- recreate it.
#
# `set -m` runs the background job in its own process group, so a superseded build can
# terminate timeout, podman/buildah and every compiler as one tree.
set -m
build_args=(env "LLAMA_CPP_DIR=$LLAMA_DIR" timeout --signal=TERM --kill-after=60 "$BUILD_TIMEOUT"
            ./scripts/build-containers.sh "${ROCM_ARGS[@]}" --push --prune --force)
if [ -n "$BUILD_EXTRA" ]; then
    # preserve the caller's intentional word splitting of BUILD_EXTRA
    # shellcheck disable=SC2206
    build_args+=( $BUILD_EXTRA )
fi
( cd "$EXPORT_DIR" && exec "${build_args[@]}" ) >"$LOG" 2>&1 &
build_pid=$!
set +m

# Abort a long build as soon as a newer release tag exists: tags arrive faster than a
# full 11-arch recompile, and finishing a superseded image only delays the current tip.
aborted_by=""
if [ "$SUPERSEDE_ABORT" = 1 ]; then
    next_poll=$((SECONDS + SUPERSEDE_POLL))
    while kill -0 "$build_pid" 2>/dev/null; do
        sleep 5
        kill -0 "$build_pid" 2>/dev/null || break
        [ "$SECONDS" -ge "$next_poll" ] || continue
        next_poll=$((SECONDS + SUPERSEDE_POLL))
        if timeout 60 git fetch --quiet --tags --force origin >/dev/null 2>&1; then
            newer="$(latest_release_tag)"
            if [ -n "$newer" ] && [ "$newer" != "$tag" ]; then
                aborted_by="$newer"
                break
            fi
        fi
    done
fi

if [ -n "$aborted_by" ]; then
    log "new release $aborted_by superseded $tag during the build; aborting (log: $LOG)"
    kill -TERM -- "-$build_pid" 2>/dev/null || kill -TERM "$build_pid" 2>/dev/null || true
    for _ in $(seq 1 45); do
        kill -0 -- "-$build_pid" 2>/dev/null || break
        sleep 1
    done
    kill -KILL -- "-$build_pid" 2>/dev/null || true
    wait "$build_pid" 2>/dev/null || true
    cleanup_export
    EXPORT_DIR=""
    log "aborted $tag (superseded by $aborted_by); not counting it as a failure"
    exit 0
fi

rc=0
if wait "$build_pid"; then rc=0; else rc=$?; fi

if [ "$rc" -eq 0 ]; then
    echo "$tag" > "$STATE_DIR/last-built"
    rm -f "$FAILED_FILE"
    # Keep the log directory bounded (one build log is ~8 MB).
    ls -1t "$STATE_DIR"/build-*.log 2>/dev/null | tail -n +$((KEEP_LOGS + 1)) | xargs -r rm -f
    log "$tag pushed (log: $LOG)"
    # A previous failure for this tag is closed here.  A tag that was never failed has no issue, so nothing is
    # filed on the ordinary path.  The evidence quoted is the END of the build log, which is where the pushing
    # script's own `--verify-only` summary lands ("OK: all N tags for <release> resolve ...") -- the watcher does
    # not re-implement that check, it carries the tag's own verdict.
    signal recovered "Last lines of the build log:

\`\`\`
$(tail -10 "$LOG" 2>/dev/null || echo '<no log>')
\`\`\`"
else
    tail -20 "$LOG" >&2 || true
    if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
        fail "$tag build/push exceeded BUILD_TIMEOUT=${BUILD_TIMEOUT}s (log: $LOG)"
    fi
    fail "$tag build/push failed (log: $LOG)"
fi
