#!/bin/bash
# applychk.sh: PR1 / PR2 patches applied alone and stacked (PR1 then PR2, PR2 then PR1) on stock r431 and r434
cd ~/w1100
P=~/w1100/pr434-patches
echo "patches:"; (cd $P && sha256sum */*.patch)
for base in pr434-stock; do
  bt=$(git -C pr431s rev-parse $base^{tree}); echo "== $base $(git -C pr431s rev-parse --short=10 $base) tree $bt"
  for combo in "pr1" "pr2" "pr1 pr2" "pr2 pr1"; do
    rm -rf /tmp/achk; git -C pr431s worktree add -q -f --detach /tmp/achk $base >/dev/null 2>&1
    ok=1; for p in $combo; do git -C /tmp/achk -c user.name=pr -c user.email=pr@local am -q --3way $P/$p/*.patch >/dev/null 2>&1 || { ok=0; git -C /tmp/achk am --abort >/dev/null 2>&1; }; done
    if [ $ok = 1 ]; then echo "  $combo: applies, tree $(git -C /tmp/achk rev-parse HEAD^{tree})"; else echo "  $combo: FAILS"; fi
    git -C pr431s worktree remove -f /tmp/achk
  done
done
