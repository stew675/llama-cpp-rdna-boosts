#!/usr/bin/env bash
# Back up the expert-bundles campaign patch set into wip/expert-bundles/patches/,
# record a manifest/snapshot row, commit in the delivery repo, and push the
# campaign branch (delivery repo + personal fork).  Run from anywhere.
#
# Usage:
#   wip/expert-bundles/backup-session.sh SESSION_ID [--no-push] [--no-fork-push] [--also PATH]...
#
# Env overrides:
#   LLAMA_DIR   code checkout            (default: $HOME/llama.cpp)
#   LLAMA_BASE  base ref in the fork     (default: rdna-boosts)
#   LLAMA_BRANCH campaign code branch    (default: wip/expert-bundles)
#   DELIV_BRANCH delivery campaign branch(default: wip/expert-bundles)
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DELIV_REPO="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
SESSION="${1:-session-$(date +%y%m%d-%H%M%S)}"
if [[ $# -gt 0 ]]; then shift; fi

LLAMA_DIR="${LLAMA_DIR:-${HOME}/llama.cpp}"
LLAMA_BASE="${LLAMA_BASE:-rdna-boosts}"
LLAMA_BRANCH="${LLAMA_BRANCH:-wip/expert-bundles}"
DELIV_BRANCH="${DELIV_BRANCH:-wip/expert-bundles}"
DO_PUSH=1
DO_FORK_PUSH=1
EXTRA_PATHS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-push) DO_PUSH=0 ;;
        --no-fork-push) DO_FORK_PUSH=0 ;;
        --also)
            shift
            [[ $# -gt 0 ]] || { echo "backup-session: --also needs a path" >&2; exit 2; }
            EXTRA_PATHS+=("$1")
            ;;
        -h|--help)
            sed -n '2,20p' "$0"
            exit 0
            ;;
        *) echo "backup-session: unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

die() { echo "backup-session: $*" >&2; exit 1; }

command -v git >/dev/null || die "git not found"
command -v sha256sum >/dev/null || die "sha256sum not found"
[[ -d "${DELIV_REPO}/.git" ]] || die "not a git repo: ${DELIV_REPO}"
[[ -d "${LLAMA_DIR}/.git" ]] || die "not a git repo: ${LLAMA_DIR}"

deliv_branch_now="$(git -C "${DELIV_REPO}" branch --show-current)"
[[ "${deliv_branch_now}" == "${DELIV_BRANCH}" ]] || \
    die "delivery repo is on '${deliv_branch_now}', expected '${DELIV_BRANCH}'"
llama_branch_now="$(git -C "${LLAMA_DIR}" branch --show-current)"
[[ "${llama_branch_now}" == "${LLAMA_BRANCH}" ]] || \
    die "code repo is on '${llama_branch_now}', expected '${LLAMA_BRANCH}'"

if [[ -n "$(git -C "${LLAMA_DIR}" status --porcelain)" ]]; then
    die "code repo ${LLAMA_DIR} has uncommitted changes; commit them before backing up"
fi

git -C "${LLAMA_DIR}" rev-parse --verify --quiet "${LLAMA_BRANCH}" >/dev/null || \
    die "code branch '${LLAMA_BRANCH}' not found in ${LLAMA_DIR}"
git -C "${LLAMA_DIR}" rev-parse --verify --quiet "${LLAMA_BASE}" >/dev/null || \
    die "base ref '${LLAMA_BASE}' not found in ${LLAMA_DIR}"

BASE_SHA="$(git -C "${LLAMA_DIR}" merge-base "${LLAMA_BASE}" "${LLAMA_BRANCH}")"
BASE_TREE="$(git -C "${LLAMA_DIR}" rev-parse "${BASE_SHA}^{tree}")"
TIP_SHA="$(git -C "${LLAMA_DIR}" rev-parse "${LLAMA_BRANCH}")"
TIP_TREE="$(git -C "${LLAMA_DIR}" rev-parse "${LLAMA_BRANCH}^{tree}")"
N_COMMITS="$(git -C "${LLAMA_DIR}" rev-list --count "${BASE_SHA}..${TIP_SHA}")"

RELEASE_JSON="${DELIV_REPO}/release.json"
release_field() {
    python3 - "${RELEASE_JSON}" "$1" <<'PY'
import json, sys
try:
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        d = json.load(f)
    v = d.get(sys.argv[2], "")
    print(v if isinstance(v, str) else json.dumps(v))
except Exception:
    print("")
PY
}

NOW="$(date -Is)"
REL_RELEASE="$(release_field release)"
REL_BASE="$(release_field base)"
REL_TREE="$(release_field tree)"
REL_TIP="$(release_field tip)"

TMPDIR="$(mktemp -d)"
trap 'rm -rf "${TMPDIR}"' EXIT

if [[ "${N_COMMITS}" -gt 0 ]]; then
    git -C "${LLAMA_DIR}" format-patch --full-index --binary -o "${TMPDIR}" "${BASE_SHA}..${TIP_SHA}" >/dev/null
    git -C "${LLAMA_DIR}" diff --binary "${BASE_SHA}..${TIP_SHA}" > "${TMPDIR}/campaign-net.patch"
else
    printf 'No campaign commits yet on %s relative to %s (%s).\n' \
        "${LLAMA_BRANCH}" "${LLAMA_BASE}" "${BASE_SHA}" > "${TMPDIR}/README.md"
fi

PATCH_DIR="${SCRIPT_DIR}/patches"
mkdir -p "${PATCH_DIR}"
SNAP_TSV="${PATCH_DIR}/SNAPSHOTS.tsv"
if [[ ! -f "${SNAP_TSV}" ]]; then
    printf 'date\tsession\tbase_sha\ttip_sha\ttip_tree\tcommits\tnet_patch_sha256\n' > "${SNAP_TSV}"
fi

# Replace the cumulative patch files, keeping SNAPSHOTS.tsv and the directory itself.
find "${PATCH_DIR}" -maxdepth 1 -type f \( -name '*.patch' -o -name 'MANIFEST.md' -o -name 'README.md' \) -delete
cp -a "${TMPDIR}/." "${PATCH_DIR}/"

NET_SHA=""
if [[ -f "${PATCH_DIR}/campaign-net.patch" ]]; then
    NET_SHA="$(sha256sum "${PATCH_DIR}/campaign-net.patch" | awk '{print $1}')"
fi

{
    echo "# Campaign patch manifest — ${SESSION}"
    echo
    echo "| field | value |"
    echo "|---|---|"
    echo "| generated | ${NOW} |"
    echo "| session | ${SESSION} |"
    echo "| delivery branch | ${DELIV_BRANCH} |"
    echo "| delivery release.json | release \`${REL_RELEASE}\`, base \`${REL_BASE}\`, tree \`${REL_TREE}\`, tip \`${REL_TIP}\` |"
    echo "| code base ref | \`${LLAMA_BASE}\` @ \`${BASE_SHA}\` (tree \`${BASE_TREE}\`) |"
    echo "| code branch | \`${LLAMA_BRANCH}\` @ \`${TIP_SHA}\` (tree \`${TIP_TREE}\`) |"
    echo "| campaign commits | ${N_COMMITS} |"
    echo "| net patch sha256 | \`${NET_SHA:-none}\` |"
    echo
    if [[ "${N_COMMITS}" -gt 0 ]]; then
        echo "## Apply"
        echo
        echo "On a checkout at the code base tree (\`${BASE_SHA}\`), apply the series strictly:"
        echo
        echo '```bash'
        echo "git am ${PATCH_DIR#"${DELIV_REPO}"}/000*.patch"
        echo "# or apply the net diff: git apply ${PATCH_DIR#"${DELIV_REPO}"}/campaign-net.patch"
        echo '```'
        echo
        echo "## Files"
        echo
        echo '```text'
        git -C "${LLAMA_DIR}" diff --stat "${BASE_SHA}..${TIP_SHA}"
        echo '```'
    else
        echo "No campaign commits yet on the code branch (setup/baseline only)."
    fi
    echo
    echo "## Patch checksums"
    echo
    echo '```text'
    (cd "${PATCH_DIR}" && sha256sum ./*.patch 2>/dev/null || true)
    echo '```'
} > "${PATCH_DIR}/MANIFEST.md"

if [[ -z "${NET_SHA}" ]]; then NET_SHA="none"; fi
if ! tail -n +2 "${SNAP_TSV}" | awk -F'\t' -v s="${SESSION}" -v t="${TIP_SHA}" '$2==s && $4==t {found=1} END{exit !found}'; then
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${NOW}" "${SESSION}" "${BASE_SHA}" "${TIP_SHA}" "${TIP_TREE}" "${N_COMMITS}" "${NET_SHA}" >> "${SNAP_TSV}"
fi

echo "backup-session: wrote ${N_COMMITS} commit(s) to ${PATCH_DIR} (base ${BASE_SHA}, tip ${TIP_SHA})"

git -C "${DELIV_REPO}" add -A "${SCRIPT_DIR}"
for p in "${EXTRA_PATHS[@]}"; do
    git -C "${DELIV_REPO}" add -A -- "${p}"
done

if git -C "${DELIV_REPO}" diff --cached --quiet; then
    echo "backup-session: no delivery-repo changes to commit"
else
    git -C "${DELIV_REPO}" commit -m "campaign(expert-bundles): ${SESSION} backup" >/dev/null
    echo "backup-session: committed delivery repo snapshot"
fi

if [[ "${DO_PUSH}" -eq 1 ]]; then
    deliv_url="$(git -C "${DELIV_REPO}" remote get-url origin)"
    case "${deliv_url}" in
        *stew675/llama-cpp-rdna-boosts*) ;;
        *) die "refusing to push delivery repo: origin is '${deliv_url}'" ;;
    esac
    git -C "${DELIV_REPO}" push -u origin "${DELIV_BRANCH}"
    echo "backup-session: pushed ${DELIV_BRANCH} to origin"

    if [[ "${DO_FORK_PUSH}" -eq 1 ]]; then
        fork_url="$(git -C "${LLAMA_DIR}" remote get-url origin)"
        case "${fork_url}" in
            *stew675/llama.cpp*)
                git -C "${LLAMA_DIR}" push -u origin "${LLAMA_BRANCH}"
                echo "backup-session: pushed ${LLAMA_BRANCH} to personal fork"
                ;;
            *)
                echo "backup-session: WARNING: code repo origin is '${fork_url}', not the personal fork; skipping fork push" >&2
                ;;
        esac
    fi
else
    echo "backup-session: --no-push set; push skipped"
fi
