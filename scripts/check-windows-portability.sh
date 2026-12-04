#!/usr/bin/env bash
# Fail if the delivery adds a POSIX-only call or a windows.h keyword-macro identifier outside a
# Windows-excluding preprocessor region.
#
# WHY THIS EXISTS (issues #231 and #306):
#   The delivery's host-side CUDA code is built with HIP *on Windows* too (clang-cl + the MSVC STL),
#   where <unistd.h>/<fcntl.h> do not exist and `close`, `pread`, `open`, `fsync`, ... are undeclared.
#   `ggml/src/ggml-cuda/moe-expert-cache.cu` is consciously portable: every file call goes through five
#   helpers (`pool_open_file`, `pool_fd_align`, `pool_pread`, `pool_aligned_alloc`, `pool_close_file`;
#   issue #130) with a POSIX branch (`open`/`pread`/`posix_memalign`) and a Windows branch
#   (`CreateFileA`/`ReadFile`/`_aligned_malloc`, and `pool_aligned_free` with it; the disk tier became real
#   there in r227).  The helpers are what keep a POSIX-only call out of the Windows build.
#   r143 then added two direct `close()` calls in `pool_free_locked` / `moe_cache_forget_all` teardown,
#   which is a hard compile error on Windows and invisible to every gate we can run here: there is no
#   Windows runner, so the only other detector is a reporter's build log (#231 was exactly that).
#   r131 and earlier were clean; the calls arrived with a feature, not with the portability contract.
#
# WHAT IT CHECKS:
#   For each scanned file, walk the preprocessor conditional stack and evaluate every condition with
#   `_WIN32`/`_MSC_VER` defined (unknown macros are three-valued, known non-Windows platform macros are
#   false, and a `#define NAME 0|1` that is only reached on Windows is learned into the table).  A line
#   is "compiled on Windows" unless an enclosing branch is provably not taken there.  In such a line, a
#   call to an unambiguous POSIX-only identifier is a Windows build error -- unless it is qualified
#   (`obj.close()`, `x->open()`, `Klass::close()`) or part of a longer name (`pool_close_file()`), which
#   is why this is a reviewable lint and not a compiler.  Comments and literals are stripped first, so a
#   documented `close(fd)` is not a finding.
#
#   The mmap family is in the call list for the same reason as `close` (GitHub issue #426): r421's
#   `LLAMA_KV_STAGE_MLOCK` block grew an `mlock()` in `ggml-cuda.cu`'s stage-mirror growth path with the
#   `#if defined(__linux__)` sitting on the `munmap` fallback BELOW it instead of around it, and the tree
#   shipped through r421 without this lint saying a word -- `mlock`/`munlock`/`madvise` were simply not in
#   the list, so the only detector was a reporter's Windows build log.  Everything `<sys/mman.h>` declares
#   that a delivery line could call is now listed; the guard belongs on the OS (`__linux__`), never on the
#   macro a header declares (the r342 moved-include rule).
#
#   It also rejects a POSIX-only TYPE name (`ssize_t`) on a Windows-compiled line, which the call list
#   cannot carry: `(ssize_t) first` is a type in a cast, not a function, and the MSVC/UCRT headers never
#   declare it (PR #352: block 17's state-move VERIFY printed `%zd` through it in llama-context.cpp, and
#   the shipping tree stopped `src/CMakeFiles/llama.dir/llama-context.cpp.obj` on a Windows build).
#   It also rejects a local, parameter or member named `near`, `far`, `pascal` or `cdecl` on a line
#   compiled on Windows: <windows.h>/<minwindef.h> defines those as empty or calling-convention macros,
#   so `const bool near = ...` expands to `const bool = ...` and is a hard compile error (issue #306,
#   `moe-expert-cache.cu` in r273).  `min`/`max` are deliberately not checked -- NOMINMAX is defined
#   before every windows.h include in this tree and upstream calls them as functions.
#
#   It also rejects `.native()` MIXED WITH A NARROW STRING on a Windows-compiled line: `path::value_type`
#   is `wchar_t` under `_WIN32`, so `native()` returns `std::wstring`, and a `std::string` declaration
#   initialised from it (or a narrow literal concatenated/compared beside it) is a hard compile error
#   with both the MSVC STL and a MinGW libstdc++ (issue #409: block 0001's `ggml_backend_variant_serves`
#   and the arch-probe skip in `ggml_backend_load_all_variants`).  A whole expression kept in `fs::path`
#   (upstream's own `.native() + .native()` concatenation) is fine, and a narrow conversion goes through
#   the file's own `path_str()` helper; `u8path("...")` and `L"..."` are not narrow operands.
#
#   SCOPE: by default the files the delivery **adds** (git `--diff-filter=A`) inside ggml/, src/,
#   common/, tools/ and tests/, **plus the lines the delivery inserts into a file it merely edits or
#   renames**.  The second half is the point: the exclusion of edited upstream files is right for the
#   code upstream wrote -- module-local names collide with POSIX ones (hexagon's `mmap(bool)`, vulkan's
#   `Klass::close()`, zDNN's unguarded `sysconf` on a backend Windows never builds) -- but a POSIX call
#   *the delivery inserts* into such a file is ours and upstream's Windows CI never builds the delivery.
#   r279 shipped one that way: `setenv`/`unsetenv` in `tests/test-llama-archs.cpp` (block 11, reported in
#   PR #310), a hard compile error for a Windows build that includes the tests.  So an edited file is
#   parsed in full (an upstream `#ifdef _WIN32` above an inserted line still excludes it) and only the
#   inserted lines are *reported*.  Use `--modified-too` for the whole-file sweep; read its output, it
#   is not CI-clean by construction.
#
#   It also rejects a MISSING `<stdexcept>` in a file the delivery ADDS: a `std::runtime_error` (or any
#   other `std::*_error`) needs that header, libstdc++ and libc++ happen to pull it in transitively through
#   <string>/<stdexcept>-users and the MSVC STL does not, so the same file compiles here and fails there
#   with `no member named 'runtime_error' in namespace 'std'` (issue #406: block 14's
#   `src/llama-kv-region.cpp`; `src/llama-expert-gtt.cpp` had it too).  An EDITED upstream file is not
#   judged: upstream's own exception use is upstream's include question, and a delivery line added beside
#   it inherits whatever that file already does.
#
# WHAT IT IS NOT: a Windows compiler. It cannot see most types that differ under MSVC (the decidable
#   exceptions are the POSIX-only type names and the `path::native()` narrow use above) or a
#   `std::min<int64_t>` mangling clash (issue #217) -- those still need a build log.  (A missing
#   `#include` is only caught in the narrow, decidable form above.)
#
# Usage:
#   ./check-windows-portability.sh [options]
#
# Options / environment:
#   --root DIR          ROOT        tree to scan (default: this repo's ../llama.cpp, the fork checkout)
#   --diff-from REV     DIFF_FROM   window (`git diff --diff-filter=AMRT REV..HEAD`).  Default:
#                                   release.json's `.base` when that commit exists in ROOT, else every
#                                   tracked file.
#   --all                           every tracked source file (implies --all-paths)
#   --modified-too                  judge edited upstream files WHOLE, not only the lines inserted into
#                                   them (review sweep; upstream code makes it noisy by construction)
#   --path SPEC         PATHS       path prefix filter (repeatable; default: ggml/ src/ common/ tools/
#                                   tests/)
#   --self-test                     prove the native()/narrow-string rule is not vacuous: a fixture with
#                                   the pre-fix shapes must be reported and a fixture with the fixed ones
#                                   must be clean (no ROOT needed)
#   -h, --help
#
# Exit: 0 = clean, 1 = findings, 2 = usage/prerequisite error.
#
# The caller that matters is scripts/validate-set.sh (tier-1 CI, no compiler): it runs this on the
# freshly applied tree with `--diff-from HEAD~n_default`, so only what the delivery adds or inserts is
# judged -- added files whole, edited files on their inserted lines.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${ROOT:-$REPO_DIR/../llama.cpp}"
DIFF_FROM="${DIFF_FROM:-}"
SCAN_ALL=0
MODIFIED_TOO=0
SELF_TEST=0
declare -a PATHS=()

usage() { sed -n '2,/^set -uo/p' "${BASH_SOURCE[0]}" | sed 's/^# \?//; /^set -uo/d'; exit "${1:-0}"; }

while [ $# -gt 0 ]; do
    case "$1" in
        --root)         ROOT="$2"; shift 2 ;;
        --diff-from)    DIFF_FROM="$2"; shift 2 ;;
        --all)          SCAN_ALL=1; shift ;;
        --modified-too) MODIFIED_TOO=1; shift ;;
        --self-test)    SELF_TEST=1; shift ;;
        --path)         PATHS+=("$2"); shift 2 ;;
        -h|--help)      usage 0 ;;
        *)              echo "unknown argument: $1" >&2; usage 2 ;;
    esac
done

command -v git >/dev/null || { echo "ERROR: git is required" >&2; exit 2; }
command -v python3 >/dev/null || { echo "ERROR: python3 is required" >&2; exit 2; }

if [ "$SELF_TEST" = 1 ]; then
    # Both ways, every run: the pre-fix shapes MUST be reported (the rule is not vacuous) and the fixed
    # shapes MUST be clean (the rule does not fire on the correct idiom) -- the same contract the #406
    # <stdexcept> clause was self-tested with.  A fixture, not a compiler: the shapes are the ones issue
    # #409 shipped, and the rule's boundary is deliberate -- a source shape is a narrow DECLARATION fed by
    # native(), or a narrow literal beside it (a `std::string`-returning function whose return line is a
    # bare native() needs types, so it is left to the compiler).
    tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
    git -C "$tmp" init -q
    mkdir -p "$tmp/ggml/src"
    cat > "$tmp/ggml/src/broken.cpp" <<'EOF'
#include <filesystem>
#include <string>
namespace fs = std::filesystem;
static std::string file_copy(const fs::path & candidate) {
    const std::string file = candidate.filename().native();
    return file;
}
static std::string prefix_of(const std::string & name) {
    return fs::u8path("libggml-").native() + name + "-";
}
static bool is_probe(const fs::path & candidate, const std::string & name) {
    return candidate.stem().native() == fs::u8path("libggml-").native() + name + "-arch";
}
EOF
    git -C "$tmp" add -A
    out="$(bash "${BASH_SOURCE[0]}" --root "$tmp" --all 2>&1)"
    rc=$?
    if [ "$rc" = 0 ] || ! grep -q "mix fs::path::native() with a narrow string" <<<"$out"; then
        echo "SELF-TEST FAIL: the pre-fix fixture was not reported" >&2
        printf '%s\n' "$out" >&2
        exit 1
    fi
    n_broken="$(grep -c 'ggml/src/broken\.cpp:' <<<"$out" || true)"
    if [ "$n_broken" != 3 ]; then
        echo "SELF-TEST FAIL: expected 3 reported lines in the pre-fix fixture, got $n_broken" >&2
        printf '%s\n' "$out" >&2
        exit 1
    fi
    rm -f "$tmp/ggml/src/broken.cpp"
    cat > "$tmp/ggml/src/fixed.cpp" <<'EOF'
#include <filesystem>
#include <string>
namespace fs = std::filesystem;
static std::string path_str_ish(const fs::path & p) { return p.u8string(); }
static std::string file_of(const fs::path & candidate) {
    return path_str_ish(candidate.filename());
}
static std::string prefix_of(const std::string & name) {
    return path_str_ish(fs::u8path("libggml-")) + name + "-";
}
static bool is_probe(const fs::path & candidate, const std::string & name) {
    fs::path probe = fs::u8path("libggml-");
    probe += fs::u8path(name);
    probe += fs::u8path("-arch");
    return candidate.stem() == probe;
}
static fs::path join_native(const fs::path & a, const fs::path & b) {
    return a.native() + b.native();
}
EOF
    git -C "$tmp" add -A
    if ! out="$(bash "${BASH_SOURCE[0]}" --root "$tmp" --all 2>&1)"; then
        echo "SELF-TEST FAIL: the fixed fixture was reported (a false positive)" >&2
        printf '%s\n' "$out" >&2
        exit 1
    fi
    echo "SELF-TEST PASS: 3 pre-fix shapes reported, the fixed shapes (path_str(), fs::path compare," 
    echo "               the .native()+.native() path idiom) clean"
    exit 0
fi

[ -d "$ROOT" ] || { echo "ERROR: --root $ROOT is not a directory" >&2; exit 2; }

if [ ${#PATHS[@]} -eq 0 ]; then
    PATHS=(ggml/ src/ common/ tools/ tests/)
fi

# Default the diff window to the delivery's fork point when the tree carries it (a fresh
# ../llama.cpp checkout does; the tarball tree validate-set.sh builds passes --diff-from).
WINDOW=""
if [ -z "$DIFF_FROM" ] && [ "$SCAN_ALL" = 0 ] && [ -f "$REPO_DIR/release.json" ] \
        && command -v jq >/dev/null 2>&1; then
    _base="$(jq -r '.base // empty' "$REPO_DIR/release.json" 2>/dev/null || true)"
    if [ -n "$_base" ] && git -C "$ROOT" cat-file -e "$_base^{commit}" 2>/dev/null; then
        DIFF_FROM="$_base"
    fi
fi

declare -a FILES=()
MASK_FILE=""
if [ -n "$DIFF_FROM" ]; then
    git -C "$ROOT" cat-file -e "$DIFF_FROM^{commit}" 2>/dev/null \
        || { echo "ERROR: --diff-from $DIFF_FROM not in $ROOT" >&2; exit 2; }
    if [ "$MODIFIED_TOO" = 1 ]; then
        FILTER="ACMRT"
        WINDOW="added/modified since $DIFF_FROM (whole edited files: read the output, upstream code is in it)"
    else
        FILTER="AMRT"
        WINDOW="added since $DIFF_FROM, plus the lines inserted into an edited file"
    fi
    mapfile -t FILES < <(git -C "$ROOT" diff --name-only --diff-filter="$FILTER" "$DIFF_FROM"..HEAD 2>/dev/null)

    # Reporting masks (`--diff-from` only, and not with --modified-too): an *added* file is judged whole,
    # an *edited* file only on the lines the delivery inserts.  This is reporting-only -- the Python side
    # still walks the whole file, so an upstream `#ifdef _WIN32` above an inserted line keeps excluding
    # it.  Without the mask the lint is blind to a POSIX call inserted into an upstream file, which is
    # how r279's `setenv` in tests/test-llama-archs.cpp shipped (PR #310).
    if [ "$MODIFIED_TOO" = 0 ]; then
        MASK_FILE="$(mktemp)"
        trap 'rm -f "$MASK_FILE"' EXIT
        for f in "${FILES[@]}"; do
            [ -n "$f" ] || continue
            [ -f "$ROOT/$f" ] || continue
            # added (or copied) in this window: every line is reportable, so no mask entry
            if git -C "$ROOT" diff --name-only --diff-filter=AC "$DIFF_FROM"..HEAD -- "$f" 2>/dev/null \
                    | grep -qxF "$f"; then
                continue
            fi
            ranges=$(git -C "$ROOT" diff --no-color -U0 "$DIFF_FROM"..HEAD -- "$f" 2>/dev/null \
                | sed -n 's/^@@ -[0-9]*\(,[0-9]*\)\{0,1\} +\([0-9]*\)\(,\([0-9]*\)\)\{0,1\} @@.*/\2 \4/p' \
                | awk '{ n = ($2 == "") ? 1 : $2; if (n > 0) printf "%d-%d,", $1, $1+n-1 }')
            printf '%s\t%s\n' "$f" "${ranges%,}" >> "$MASK_FILE"
        done
    fi
else
    mapfile -t FILES < <(git -C "$ROOT" ls-files)
    WINDOW="tracked"
fi

declare -a SCAN=()
for f in "${FILES[@]}"; do
    [ -n "$f" ] || continue
    [ -f "$ROOT/$f" ] || continue
    case "$f" in
        *.c|*.cc|*.cpp|*.cu|*.cuh|*.h|*.hpp|*.inl) ;;
        *) continue ;;
    esac
    for p in "${PATHS[@]}"; do
        case "$f" in
            "$p"*) SCAN+=("$f"); break ;;
        esac
    done
done

if [ ${#SCAN[@]} -eq 0 ]; then
    echo "==> Windows portability scan: no C/C++ file selected ($WINDOW) -- clean"
    exit 0
fi

echo "==> Windows portability scan: ${#SCAN[@]} $WINDOW C/C++ file(s) in $ROOT"

ROOT="$ROOT" MASK_FILE="$MASK_FILE" DIFF_FROM="$DIFF_FROM" python3 - "${SCAN[@]}" <<'PY'
import os
import re
import sys

root = os.environ["ROOT"]
diff_from = os.environ.get("DIFF_FROM", "")

# Unambiguous POSIX-only calls.  Deliberately NOT read/write/stat/rename/socket/usleep-as-a-name:
# those are also member functions or local helpers (`ofs.write`, `buf.read`), so a textual lint
# cannot decide them and a false failure in CI is worse than a missed one.
POSIX = (
    "open", "close", "pread", "pread64", "pwrite", "fsync", "fdatasync", "unlink",
    "fstat", "lstat", "opendir", "readdir", "closedir", "access", "mkdir",
    "posix_memalign", "posix_fadvise", "posix_fallocate", "fallocate", "copy_file_range",
    "ftruncate", "mkstemp", "symlink", "readlink", "sysconf", "getpid", "dlopen", "dlsym",
    "mmap", "munmap", "usleep",
    # the raw-mapping family beside mmap: `mlock`/`munlock`/`madvise` are POSIX and a `#if defined(__linux__)`
    # is the only correct guard for them (GitHub issue #426, see the header).
    "mlock", "munlock", "mlock2", "mlockall", "munlockall",
    "madvise", "mprotect", "msync", "mincore",
    # the environment pair: the MSVC CRT (clang-cl under the Windows HIP SDK) has neither, only
    # `_putenv`/`_putenv_s`/`getenv`.  r279's `tests/test-llama-archs.cpp` used these ungated and broke a
    # Windows build of the tests (PR #310).  `putenv` is POSIX too (MSVC's is the deprecated `_putenv`).
    "setenv", "unsetenv", "putenv",
)
CALL_RE = re.compile(r"(?<![.>:\w])(" + "|".join(POSIX) + r")\s*\(")

# Macros that are false under `_WIN32`; every other unknown macro stays three-valued.
# Platform macros that are false under `_WIN32`.  Keep this list to *platform* macros: a feature or
# compiler macro (`__HIP_PLATFORM_AMD__`, `__CUDACC__`) is true on a Windows HIP build, so treating it as
# non-Windows would silently stop checking that region (a false negative, the worse direction).
NON_WINDOWS_MACROS = {
    "__linux__", "__unix__", "__APPLE__", "__MACH__", "__FreeBSD__", "__NetBSD__", "__OpenBSD__",
    "__DragonFly__", "__HAIKU__", "__ANDROID__", "__gnu_linux__", "__linux", "linux",
    "__sun", "__sun__", "__hpux", "__sgi", "_AIX", "__AIX__", "__serenity__",
    "_POSIX_VERSION", "_POSIX_MAPPED_FILES", "_POSIX_C_SOURCE", "_GNU_SOURCE", "__USE_MISC",
}
WINDOWS_MACROS = {"_WIN32", "_WIN64", "_MSC_VER", "__MINGW32__", "__MINGW64__", "_WIN32_WINNT"}


def is_non_windows_macro(name):
    """Is `name` a platform macro that is false under `_WIN32`?

    The `_POSIX_*` option-group family (declared by <unistd.h> on POSIX and by nothing on Windows) is matched
    by PREFIX rather than enumerated: the enumerated list kept losing members, and a lost member makes a
    POSIX call behind that guard look Windows-compiled -- a FALSE FINDING, the direction that costs a review
    and invites someone to "fix" the list wrongly.  `_POSIX_MEMLOCK_RANGE` was exactly that: once `mlock`
    joined the call list it reported upstream's own guarded `mlock(addr_l, size_l)` in src/llama-mmap.cpp as
    a delivery defect.  Keep the explicit set for the non-`_POSIX_` names.
    """
    return name in NON_WINDOWS_MACROS or name.startswith("_POSIX_")

T, F, U = True, False, None


def strip_comments_and_literals(text, keep_literals=False):
    """Blank out comments and string/char literals, preserving line structure.

    keep_literals=True blanks only the comments: the `.native()`-vs-narrow-string rule has to see the
    literals, because a narrow literal beside a `native()` operand is what makes the line fail.
    """
    out = []
    i, n = 0, len(text)
    state = "code"
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if state == "code":
            if c == "/" and nxt == "/":
                state = "line"
                out.append("  ")
                i += 2
                continue
            if c == "/" and nxt == "*":
                state = "block"
                out.append("  ")
                i += 2
                continue
            if c == '"':
                state = "str"
                out.append(c if keep_literals else " ")
                i += 1
                continue
            if c == "'":
                state = "chr"
                out.append(c if keep_literals else " ")
                i += 1
                continue
            out.append(c)
            i += 1
        elif state == "line":
            out.append("\n" if c == "\n" else " ")
            if c == "\n":
                state = "code"
            i += 1
        elif state == "block":
            if c == "*" and nxt == "/":
                state = "code"
                out.append("  ")
                i += 2
                continue
            out.append("\n" if c == "\n" else " ")
            i += 1
        else:                                   # string / char literal
            quote = '"' if state == "str" else "'"
            if c == "\\" and i + 1 < n:
                out.append(c + nxt if keep_literals else "  ")
                i += 2
                continue
            if c == "\n":                        # unterminated: resynchronise
                state = "code"
                out.append("\n")
                i += 1
                continue
            if c == quote:
                state = "code"
            out.append(c if keep_literals else " ")
            i += 1
    return "".join(out)


class Parser:
    """Three-valued evaluator for a preprocessor condition, with `_WIN32` pinned."""

    def __init__(self, expr, macros=None, win=True):
        self.toks = self.tokenize(expr)
        self.pos = 0
        self.win = win
        self.macros = macros if macros is not None else {}

    @staticmethod
    def tokenize(expr):
        toks = []
        i, n = 0, len(expr)
        while i < n:
            c = expr[i]
            if c.isspace():
                i += 1
                continue
            if expr.startswith("defined", i) and not (
                    i + 7 < n and (expr[i + 7].isalnum() or expr[i + 7] == "_")):
                i += 7
                while i < n and expr[i].isspace():
                    i += 1
                if i < n and expr[i] == "(":
                    j = expr.find(")", i)
                    if j < 0:
                        j = n
                    toks.append(("defined", expr[i + 1:j].strip()))
                    i = j + 1
                else:
                    j = i
                    while j < n and (expr[j].isalnum() or expr[j] == "_"):
                        j += 1
                    toks.append(("defined", expr[i:j]))
                    i = j
                continue
            if expr.startswith("&&", i) or expr.startswith("||", i):
                toks.append(("op", expr[i:i + 2]))
                i += 2
                continue
            if c in "!()":
                toks.append(("op", c))
                i += 1
                continue
            if c.isdigit():
                j = i
                while j < n and expr[j].isalnum():
                    j += 1
                toks.append(("num", expr[i:j]))
                i = j
                continue
            if c.isalpha() or c == "_":
                j = i
                while j < n and (expr[j].isalnum() or expr[j] == "_"):
                    j += 1
                toks.append(("id", expr[i:j]))
                i = j
                continue
            i += 1                               # unknown character: skip
        return toks

    def peek(self):
        return self.toks[self.pos] if self.pos < len(self.toks) else (None, None)

    def take(self):
        t = self.peek()
        self.pos += 1
        return t

    def parse(self):
        return self.parse_or()

    def parse_or(self):
        v = self.parse_and()
        while self.peek() == ("op", "||"):
            self.take()
            r = self.parse_and()
            v = T if (v is T or r is T) else (F if (v is F and r is F) else U)
        return v

    def parse_and(self):
        v = self.parse_unary()
        while self.peek() == ("op", "&&"):
            self.take()
            r = self.parse_unary()
            v = F if (v is F or r is F) else (T if (v is T and r is T) else U)
        return v

    def parse_unary(self):
        if self.peek() == ("op", "!"):
            self.take()
            v = self.parse_unary()
            return U if v is U else (not v)
        return self.parse_atom()

    def parse_atom(self):
        kind, val = self.take()
        if kind == "op" and val == "(":
            v = self.parse_or()
            if self.peek() == ("op", ")"):
                self.take()
            return v
        if kind == "defined":
            if val in self.macros:
                return T
            if val in WINDOWS_MACROS:
                return T if self.win else F
            if is_non_windows_macro(val):
                return F if self.win else U
            return U
        if kind == "num":
            try:
                return T if int(val.rstrip("uUlL"), 0) != 0 else F
            except ValueError:
                return U
        if kind == "id":
            if val in self.macros:
                return self.macros[val]
            if val in WINDOWS_MACROS:
                return T if self.win else F
            if is_non_windows_macro(val):
                return F if self.win else U
            return U
        return U


def eval_on_windows(expr, macros):
    return Parser(expr, macros, win=True).parse()


def walk_directives(code, on_define=None):
    """Yield (lineno, word, rest, excluded_on_windows) for every preprocessor directive."""
    stack = []          # each: {"conds": [...], "excl": bool}
    for lineno, line in enumerate(code.split("\n"), 1):
        s = line.lstrip()
        if not s.startswith("#"):
            yield lineno, None, line, any(fr["excl"] for fr in stack)
            continue
        directive = s[1:].lstrip()
        m = re.match(r"[A-Za-z_]+", directive)
        word = m.group(0) if m else ""
        rest = directive[len(word):].strip()
        if word in ("if", "ifdef", "ifndef"):
            expr = ("defined(%s)" % rest) if word == "ifdef" else (
                   ("!defined(%s)" % rest) if word == "ifndef" else rest)
            stack.append({"conds": [expr], "excl": eval_on_windows(expr, on_define or {}) is F})
            continue
        if word == "elif" and stack:
            stack[-1]["conds"].append(rest)
            v = T
            for c in stack[-1]["conds"][:-1]:
                r = eval_on_windows(c, on_define or {})
                if r is F:
                    continue
                v = F if r is T else U
            last = eval_on_windows(rest, on_define or {})
            if last is F or v is F:
                stack[-1]["excl"] = True
            elif last is T and v is T:
                stack[-1]["excl"] = False
            else:
                stack[-1]["excl"] = False
            continue
        if word == "else" and stack:
            v = T
            for c in stack[-1]["conds"]:
                r = eval_on_windows(c, on_define or {})
                if r is F:
                    continue
                v = F if r is T else U
            stack[-1]["excl"] = (v is F)
            stack[-1]["conds"].append("1")
            continue
        if word == "endif" and stack:
            stack.pop()
            continue
        yield lineno, word, rest, any(fr["excl"] for fr in stack)


def learn_macros(paths, macros):
    """Fold in `#define NAME 0|1` that is provably reached on Windows (e.g. LLAMA_LAZY_READER_POSIX)."""
    for p in paths:
        try:
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                code = strip_comments_and_literals(f.read())
        except OSError:
            continue
        for _, word, rest, excluded in walk_directives(code, macros):
            if word != "define" or excluded:
                continue
            m = re.match(r"([A-Za-z_]\w*)\s+(.+)$", rest)
            if not m:
                continue
            name, body = m.group(1), m.group(2).strip()
            if body.endswith("\\"):
                continue
            v = eval_on_windows(body, macros)
            if v is U:
                continue
            if name in macros and macros[name] != v:
                macros[name] = U                   # conflicting definitions: unknown
            else:
                macros[name] = v
    return macros


# --- collect the local headers a file includes (one level), so a platform predicate defined there
#     (`#define LLAMA_LAZY_READER_POSIX 0` under `#if defined(_WIN32)`) is known when scanning the .cpp
def local_includes(rel):
    path = os.path.join(root, rel)
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return []
    out = []
    for m in re.finditer(r'^\s*#\s*include\s+"([^"]+)"', text, re.M):
        inc = m.group(1)
        for cand in (os.path.join(os.path.dirname(path), inc), os.path.join(root, inc)):
            if os.path.isfile(cand):
                out.append(cand)
                break
    return out


findings = []
macro_findings = []
type_findings = []
native_findings = []
scanned = 0

# Reporting masks, one line per edited file: `<path>\t<ranges>` with ranges as `a-b,c`.  A file with no
# entry was added by the delivery and is judged whole.  An entry with an empty range list means the file
# is parsed but nothing in it is reportable (a pure rename).  Only the *reports* are masked: the
# preprocessor walk below still sees the whole file, so an upstream guard above an inserted line holds.
MASKS = {}
_mask_file = os.environ.get("MASK_FILE", "")
if _mask_file:
    try:
        with open(_mask_file, "r", encoding="utf-8", errors="replace") as _f:
            for _line in _f:
                _line = _line.rstrip("\n")
                if not _line:
                    continue
                _rel, _, _spec = _line.partition("\t")
                _lines = set()
                for _part in _spec.split(","):
                    _part = _part.strip()
                    if not _part:
                        continue
                    if "-" in _part:
                        _a, _b = _part.split("-", 1)
                        _lines.update(range(int(_a), int(_b) + 1))
                    else:
                        _lines.add(int(_part))
                MASKS[_rel] = _lines
    except (OSError, ValueError):
        MASKS = {}
# <windows.h> (via minwindef.h) defines these as empty or calling-convention macros.  A local,
# parameter or member named `near`/`far` expands to nothing and is a hard compile error with HIP on
# Windows (issue #306: `const bool near = ...` became `const bool = ...`; `pascal`/`cdecl` are the
# same class).  `min`/`max` are deliberately NOT here: NOMINMAX is defined before every windows.h
# include in this tree and upstream uses them as functions.  Checked on the same Windows-compiled
# lines as the POSIX calls, with comments/literals already stripped.
WINDOWS_KEYWORD_MACROS = ("near", "far", "pascal", "cdecl")
MACRO_RE = re.compile(r"(?<![A-Za-z0-9_.>:])(" + "|".join(WINDOWS_KEYWORD_MACROS) + r")\b")
# POSIX-only TYPE names: the MSVC/UCRT headers never declare them, so a declaration or a cast on a
# Windows-compiled line is a hard error with the HIP SDK's clang (`error: use of undeclared identifier
# 'ssize_t'`).  A CALL rule cannot see this -- `(ssize_t) first` is a type in a cast, not a function --
# so it is a NAME rule, the same shape as the keyword-macro rule above, and it scans the same
# Windows-compiled lines.  Block 17's state-move VERIFY printed `%zd` with `(ssize_t)` in
# src/llama-context.cpp for two releases and no check on this box could see it: a reporter's Windows
# build log did (PR #352), which is the second time that has been the only detector (issue #231).
# A second such type goes in this tuple.
POSIX_ONLY_TYPES = ("ssize_t",)
TYPE_RE = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(POSIX_ONLY_TYPES) + r")(?![A-Za-z0-9_])")
# `.native()` is the NATIVE path string -- std::wstring under _WIN32, where path::value_type is wchar_t --
# so the narrow forms around it are the error.  Two decidable shapes: a narrow string DECLARED from it, and
# a narrow LITERAL concatenated/compared beside it (a `std::string` operand is caught by its declaration).
# `u8path("...")` and an explicit `L"..."` are path/wide and are not narrow operands, so the upstream
# idiom `.native() + .native()` and the delivery's own `u8path("-")` stay clean.  Reporting-only: the check
# is not a compiler, and a narrow literal in an unrelated statement on the same line is a false positive.
NATIVE_RE = re.compile(r"\.native\s*\(\s*\)")
NATIVE_NARROW_DECL_RE = re.compile(r"\b(?:const\s+)?(?:std::)?string\s+[A-Za-z_]\w*\s*=\s*[^;]*\.native\s*\(")
WIDE_LITERAL_RE = re.compile(r"\bL\"[^\"]*\"")
U8PATH_LITERAL_RE = re.compile(r"\bu8path\s*\(\s*\"[^\"]*\"\s*\)")
for rel in sys.argv[1:]:
    path = os.path.join(root, rel)
    mask = MASKS.get(rel)
    macros = {}
    learn_macros([path] + local_includes(rel), macros)
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            raw = f.read()
    except OSError:
        continue
    scanned += 1
    code = strip_comments_and_literals(raw)
    text = strip_comments_and_literals(raw, keep_literals=True)
    raw_lines = raw.split("\n")
    text_lines = text.split("\n")
    for lineno, word, line, excluded in walk_directives(code, macros):
        if word is not None or excluded:
            continue
        if mask is not None and lineno not in mask:
            continue
        for m in CALL_RE.finditer(line):
            findings.append((rel, lineno, m.group(1), raw_lines[lineno - 1].strip()))
        for m in MACRO_RE.finditer(line):
            macro_findings.append((rel, lineno, m.group(1), raw_lines[lineno - 1].strip()))
        for m in TYPE_RE.finditer(line):
            type_findings.append((rel, lineno, m.group(1), raw_lines[lineno - 1].strip()))
        if NATIVE_RE.search(line):
            narrow = NATIVE_NARROW_DECL_RE.search(line) is not None
            if not narrow:
                # the literals survive in `text`; a narrow one beside a native() operand is the defect
                tline = U8PATH_LITERAL_RE.sub("u8path", WIDE_LITERAL_RE.sub("", text_lines[lineno - 1]))
                narrow = '"' in tline
            if narrow:
                native_findings.append((rel, lineno, "native()", raw_lines[lineno - 1].strip()))

if findings:
    names = ", ".join(sorted({f[2] for f in findings}))
    print("FAIL: %d unguarded POSIX call site(s) in %d scanned file(s) -- these do not compile with HIP"
          " on Windows (_WIN32):" % (len(findings), scanned))
    for rel, lineno, name, text in findings:
        print("  %s:%d: %s" % (rel, lineno, text))
    print("""
  `%s` is POSIX-only: <unistd.h>/<fcntl.h> are not included under _WIN32 and the identifier is
  undeclared in an MSVC/clang-cl build.  Wrap the call in `#if !defined(_WIN32)`, or route it through a
  portability helper (the host pool's pool_open_file/pool_fd_align/pool_pread/pool_aligned_alloc/
  pool_close_file are the model: empty on Windows, the real call elsewhere).
  No gate on this box can see this -- there is no Windows runner -- so the report in issue #231 (a
  reporter's build log) was the only detector.  Please do not ship it again.""" % names)
    sys.exit(1)

if type_findings:
    names = ", ".join(sorted({f[2] for f in type_findings}))
    print("FAIL: %d POSIX-only type name(s) in %d scanned file(s) -- these do not compile with HIP on"
          " Windows (_WIN32):" % (len(type_findings), scanned))
    for rel, lineno, name, text in type_findings:
        print("  %s:%d: %s" % (rel, lineno, text))
    print("""
  `%s` is declared by POSIX headers only: the MSVC/UCRT STL the Windows HIP build uses never declares
  it, so a `%s` declaration or cast is `error: use of undeclared identifier` (PR #352: block 17's
  state-move VERIFY logged `first at %%zd` through `(ssize_t)`).  Use a portable type -- `long long` /
  `%%lld` for a logged offset, `intptr_t` for a difference that can be negative, or the host pool's
  `pool_ssize_t` -- and guard the POSIX-only branch with `#if !defined(_WIN32)`.  No gate on this box
  can see this; there is no Windows runner, so a reporter's build log is otherwise the only detector.""" % (names, names))
    sys.exit(1)

if native_findings:
    print("FAIL: %d line(s) in %d scanned file(s) mix fs::path::native() with a narrow string -- these do"
          " not compile with HIP on Windows (_WIN32):" % (len(native_findings), scanned))
    for rel, lineno, _name, text in native_findings:
        print("  %s:%d: %s" % (rel, lineno, text))
    print("""
  Under `_WIN32` `std::filesystem::path::value_type` is `wchar_t`, so `native()` returns `std::wstring`:
  assigning it to a `std::string`, or concatenating/comparing it with a narrow literal or a `std::string`,
  is a hard compile error with the MSVC STL and with a MinGW libstdc++ (issue #409: the arch-variant
  loader's `ggml_backend_variant_serves` and the arch-probe skip).  Convert through the file's own
  `path_str()` helper (it is `.u8string()` with the C++20 `std::u8string` split), or keep the whole
  expression in `fs::path` -- upstream's `.native() + .native()` path concatenation is correct.  No gate
  on this box can see this; there is no Windows runner, so a reporter's build log is otherwise the only
  detector.""")
    sys.exit(1)

if macro_findings:
    names = ", ".join(sorted({f[2] for f in macro_findings}))
    print("FAIL: %d windows.h keyword-macro collision(s) in %d scanned file(s) -- these do not compile"
          " with HIP on Windows (_WIN32):" % (len(macro_findings), scanned))
    for rel, lineno, name, text in macro_findings:
        print("  %s:%d: %s" % (rel, lineno, text))
    print("""
  `%s` is a macro from <windows.h>/<minwindef.h> (empty, or a calling-convention alias): a local,
  parameter or member with that name expands to nothing and becomes `const bool = ...` under the
  Windows HIP toolchain (issue #306).  Rename the identifier (e.g. `near` -> `near_mirror`); the
  rename is a no-op on every other platform.  No gate on this box can see this -- there is no
  Windows runner -- so a reporter's build log is otherwise the only detector.""" % names)
    sys.exit(1)

# --- missing <stdexcept> in a file the delivery ADDS (issue #406) ------------------------------
# Only an ADDED file is judged: an edited upstream file's exception use is upstream's include question.
ADDED = set()
import subprocess as _sp
if not diff_from:
    print("    note: no --diff-from window, so the <stdexcept> clause did not run")
else:
    try:
        _out = _sp.run(["git", "-C", root, "diff", "--name-only", "--diff-filter=AC",
                        diff_from + "..HEAD"], capture_output=True, text=True, check=True).stdout
        ADDED = {l for l in _out.splitlines() if l}
    except Exception:
        ADDED = set()

STD_ERRORS = re.compile(r"std::(runtime_error|invalid_argument|out_of_range|logic_error|length_error|"
                        r"domain_error|overflow_error|range_error|underflow_error|ios_base::failure)\b")
inc_findings = []
for rel in sys.argv[1:]:
    if not ADDED or rel not in ADDED:
        continue
    try:
        src = open(root + "/" + rel, errors="replace").read()
    except OSError:
        continue
    if not STD_ERRORS.search(src):
        continue
    if re.search(r"^\s*#\s*include\s*<stdexcept>", src, re.M):
        continue
    inc_findings.append(rel)

if inc_findings:
    print("FAIL: %d file(s) the delivery ADDS name a std::*_error without `#include <stdexcept>` --"
          " this builds here and fails with the MSVC STL:" % len(inc_findings))
    for rel in inc_findings:
        print("  %s" % rel)
    print("""
  libstdc++/libc++ reach <stdexcept> transitively through the headers these files already include;
  the MSVC STL does not, so `throw std::runtime_error(...)` is
  `error: no member named 'runtime_error' in namespace 'std'` there (issue #406, block 14's
  src/llama-kv-region.cpp; block 15's src/llama-expert-gtt.cpp had the same defect).  Add
  `#include <stdexcept>` to the file -- it is a no-op on every other platform.""")
    sys.exit(1)

print("    OK: %d file(s) scanned, no unguarded POSIX call, no windows.h keyword-macro collision," % scanned)
print("        no POSIX-only type name on a Windows-compiled line, no native()/narrow-string mix,")
print("        and no <stdexcept> gap")
PY
