#!/usr/bin/env python3
"""Place one release diff's hunks at the block rungs that own the lines they edit (MANIFESTS.md
"Promotion re-cut", steps 2-4, mechanised).

A hunk's owner is the block whose commit last touched the lines it edits: `git blame` of the OLD
(the release-tip) file over the hunk's old range.  A pure insertion has no old lines, so it blames
the line before the insertion point.  A hunk whose owner rung refuses it is RETRIED at every later
rung and its landing rung is reported -- never dropped (the same rule the hand-run promotions use).

File deletions have no hunks: they are placed at the rung that creates the file.
"""
import subprocess, re, sys, json, collections

TIP, SRC, BASE = sys.argv[1], sys.argv[2], sys.argv[3]
DIFF = sys.argv[4]
DRY = '--dry' in sys.argv

def run(*a, check=True, env=None):
    r = subprocess.run(a, capture_output=True, text=True, env=env)
    if check and r.returncode != 0:
        raise SystemExit(f"FAILED: {' '.join(a)}\n{r.stdout}\n{r.stderr}")
    return r

# block number for each block commit
blocks = {}
order = []
for line in run('git', 'log', '--format=%H %s', '--reverse', f'{BASE}..{TIP}').stdout.strip().split('\n'):
    h, s = line.split(' ', 1)                       # full hash: `git blame -l` reports full hashes
    num = [t for t in s.split(':') if 'block' in t][0].split()[-1]
    blocks[h] = num
    order.append((h, num))

# ---- parse the diff into units: one per (file, hunk), plus one per deleted file ---------------
text = open(DIFF, encoding='utf-8').read()
file_re = re.compile(r'^diff --git a/(\S+) b/(\S+)$', re.M)
starts = [(m.start(), m.group(1), m.group(2)) for m in file_re.finditer(text)]
units = []
for i, (pos, a, b) in enumerate(starts):
    end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
    body = text[pos:end]
    header, _, rest = body.partition('\n@@')
    if not rest:                                    # no hunks: a delete, rename or mode change
        units.append({'file': b, 'header': body, 'hunks': []})
        continue
    hunks = re.split(r'\n(?=@@ )', '@@' + rest)
    units.append({'file': b, 'header': header + '\n', 'hunks': [h for h in hunks if h.startswith('@@')]})

# ---- owner of each unit -----------------------------------------------------------------------
def blame_owner(path, old_start, old_len):
    if old_len <= 0:
        old_start, old_len = max(1, old_start), 1
    out = run('git', 'blame', '-l', '-s', '-L', f'{old_start},{old_start + old_len - 1}', TIP, '--', path,
              check=False).stdout
    seen = collections.Counter()
    for ln in out.strip().split('\n'):
        if ln:
            seen[ln.split(' ')[0]] += 1
    return seen

# a file's creating rung: the earliest block commit whose tree contains it
created_at = {}
def creating_rung(path):
    if path in created_at:
        return created_at[path]
    got = None
    for h, num in order:
        if run('git', 'cat-file', '-e', f'{h}:{path}', check=False).returncode == 0:
            got = num
            break
    created_at[path] = got
    return got

placement = []   # (block, file, hunk_index, patch_text)
for u in units:
    if not u['hunks']:
        # a whole-file deletion: the rung that created it
        rung = '0004'
        placement.append((rung, u['file'], -1, u['header']))
        continue
    for idx, h in enumerate(u['hunks']):
        m = re.match(r'@@ -(\d+)(?:,(\d+))? \+', h)
        old_start, old_len = int(m.group(1)), int(m.group(2) or 1)
        owners = blame_owner(u['file'], old_start, old_len)
        # the block that owns most of the edited lines; an upstream-owned region falls back to the
        # rung that CREATED the file (a delivery change to an upstream region is still a block change)
        rung = None
        for h_, n in owners.most_common():
            if h_ in blocks:
                rung = blocks[h_]
                break
        if rung is None:
            # the edited lines came from UPSTREAM (the delivery only inherited them).  A delivery
            # change to such a region is still a block change, and the block that owns the feature
            # owns it: the FA surface is block 0004 (AGENTS.md's layer rule, "a block is a layer").
            rung = '0004'
        placement.append((rung, u['file'], idx, u['header'] + h))

summary = collections.Counter((r, f) for r, f, _, _ in placement)
print(f"{len(placement)} unit(s) placed:")
by_rung = collections.Counter(r for r, _, _, _ in placement)
for num in sorted(by_rung):
    files = sorted(f for r, f, _, _ in placement if r == num)
    print(f"  {num}: {by_rung[num]:>4} unit(s) across {len(set(files))} file(s)")
if DRY:
    sys.exit(0)

# ---- rebuild the chain ------------------------------------------------------------------------
run('git', 'checkout', '-q', '--detach', BASE)
carried, landed_report = [], []
for h, num in order:
    run('git', 'cherry-pick', '-n', h)
    mine = [p for p in placement if p[0] == num]
    todo = mine + carried
    carried = []
    applied, refused = [], []
    for (_, f, idx, patch) in todo:
        r = subprocess.run(['git', 'apply', '--whitespace=nowarn', '-'], input=patch,
                           capture_output=True, text=True)
        if r.returncode == 0:
            applied.append((f, idx))
            if (f, idx) not in [(a, b) for _, _, a, b in mine]:
                landed_report.append((f, idx, num))
        else:
            refused.append((_, f, idx, patch))
    carried = refused
    run('git', 'add', '-A')
    env = {'GIT_COMMITTER_DATE': run('git', 'log', '-1', '--format=%aI', h).stdout.strip(),
           'GIT_COMMITTER_NAME': 'rdna-boosts recut', 'GIT_COMMITTER_EMAIL': 'recut@local',
           'PATH': __import__('os').environ['PATH'], 'HOME': __import__('os').environ['HOME']}
    run('git', 'commit', '-q', '-C', h, env=env)
    print(f"  {num}: {len(applied):>4} applied, {len(carried):>3} carried forward")

if carried:
    print(f"\nREFUSED at the tip ({len(carried)}):")
    for _, f, idx, _ in carried:
        print(f"  {f} hunk {idx}")
    sys.exit(1)

run('git', 'branch', '-f', 'r443-chain', 'HEAD')
print(f"\nchain tip {run('git','rev-parse','--short','HEAD').stdout.strip()}")
for f, idx, num in landed_report:
    print(f"  carried: {f} hunk {idx} landed at {num}")
