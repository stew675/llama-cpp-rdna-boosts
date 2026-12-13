**the r511 re-cut** (default tree `bc285e2d`, tip `0a1b92307`, base `8e821c729`, contributor PR #498: the slab peer-copy query answers for both endpoints and its staged copies are censused, block `0016`): the artifact patches no line PR #498 touches, so its own diff is byte-identical and only the exported commit id and the `index` lines move: sha256 is UNCHANGED at `396ed7f494285c361d1726cdfb4fdbc6093bb1965b41a743026e8586eef81ae6`, applied tree alone on the new default tree `ba30d4750d1f2b0c40aae798246b2258ea976e5f`, and the cumulative tree with `0100` on top `e22b30a2dc6851836a67c470f141556c3c40c71c`.  `git am` STRICT on the default tree; `scripts/gate-optional-build.sh` (gate 47) PASSes on that cumulative tree and `scripts/validate-set.sh` re-derives all three trees.

**the r508 re-cut -- the S1 FA policy/TU split** (default tree `cc17c612cd0546db8442a0dd13f7b5fc5978d5dc`, tip
`23bf92d99`, base `8e821c729`; blocks `0000`/`0001`/`0004`/`0012`/`0016`): this is the first re-cut that has to
**change** the artifact's own diff rather than only its `index` lines and exported commit id, because the delivery
moved its RDNA/ROCm flash-attention runtime policy into a translation unit of its own.  `fattn-rdna.cuh` is now the
kernel-shape half only (`GGML_CUDA_FA_Q8_CHUNK`, `enum fattn_kv_native_type`, the `constexpr`
`ggml_cuda_fattn_native_type_from_kernel<>`), the policy is declared in `ggml-cuda/fattn-rdna-policy.cuh` and
defined in `ggml-cuda/fattn-rdna-policy.cu`, and a policy edit therefore recompiles ONE object instead of the 171
flash-attention instance TUs (178 objects / 4 m 54 s -> 1 object / 1.3 s, `archive/work/fa-tu-decoupling/MEASUREMENTS.md`).

What moved: the four policy hunks -- `ggml_cuda_fattn_kv_mixed_native`, `..._tile_kv_mixed_compiled`,
`ggml_cuda_fattn_tile_type_V`, the `ggml_cuda_fattn_tile_type` mixed arm and the band predicate's `kv_quant` term --
into `fattn-rdna-policy.cu`, and two declarations into `fattn-rdna-policy.cuh`.  **One of them is a real linkage
change and not a move:** `ggml_cuda_fattn_tile_kv_mixed_ok` was `static inline` in the header every TU included, so
each caller had a private copy; `fattn-tile.cu` and `fattn.cu` call it from their own TUs, so it is now a single
exported definition.  Without that the artifact does not link (`use of undeclared identifier` at
`fattn-tile.cu:115` and `fattn.cu:1315`) -- a build failure, not an apply failure, which is gate 47's reason to
exist.  The other nine files are byte-identical to the r507 cut.

sha256 `396ed7f494285c361d1726cdfb4fdbc6093bb1965b41a743026e8586eef81ae6`; producing trees
`249edf7fd3bc429dec9bf5dc38148628ab9948e7` alone on the new default tree and
`fbe320b204b7c2f177a7568e760b24df31fb97a0` cumulative with `0100`; `git am` STRICT on the default tree.
`scripts/gate-optional-build.sh` (gate 47) PASSes on that cumulative tree (**all** target) and
`scripts/gate-mixed-kv.sh` runs its 12/12 matrix there; `scripts/validate-set.sh` re-derives all three trees.

**the r510 re-cut** (default tree `14c57385`, tip `a8dc3bb62`, base `8e821c729`, contributor PR #497: the opt-in RDNA4 FWHT-256 / signed-int8 dense prefill arm in block `0006`): the artifact patches no line PR #497 touches (`mmb.cu` only), so its own diff is byte-identical and only the exported commit id and the `index` lines move: sha256 is UNCHANGED at `396ed7f494285c361d1726cdfb4fdbc6093bb1965b41a743026e8586eef81ae6`, applied tree alone on the new default tree `0565d08647bf320e7577836736d63668c42c1ee0`, and the cumulative tree with `0100` on top `6ed9409d5fc5d0348c3cab699510ec610efeb6c0`.  `git am` STRICT on the default tree; `scripts/validate-set.sh` re-derives all three trees.

**the r506 re-cut** (default tree `982c1796`, tip `c9ea36152`, base `8e821c729`, contributor PR #496: the Windows WDDM peer `hipMemSetAccess` grant is skipped in blocks `0007` + `0012`): re-cut against the new default tree, `git am` STRICT on it.  The artifact patches neither `ggml-cuda-vmm-region.cu` nor `ggml-cuda-slab.cu`, so its own diff is unchanged and only the exported commit id moves: sha256 `e1ab48b2d032403ce403302230ed63dd35cc37bc517d4a7ee4fc45cb9a80fb1d`, applied tree `91fbe470dce31cfc469dd2bdc92d896844144229` alone on the new default tree and `51ca5768ae0dee287cf7a6a00220e2cf7f715880` with the other artifact on top.  `scripts/gate-optional-build.sh` (gate 47) PASSes on that cumulative tree; `scripts/validate-set.sh` re-derives both trees and is green.  (The entries below stop at r502: the hashes were re-cut at each of r503-r505 without a per-artifact note.)

**the r501 re-cut** (default tree `eb4c8f3b2`, tip `71be0fa5c`, base `8e821c729`, `TODO` #388: the tensor split consumes its staged slots in place, block `0012`): re-cut against the new default tree (`git am` strict on it).  The artifact patches none of the lines r501 edits, so its own diff is byte-identical (`git patch-id` compared) and only the exported commit id and the `index` lines move: sha256 `6678f9b6ec30bd1e6f23db505a37d16cc3714a5b64c5955583436a0cc3d2fd8e`, applied tree `084e07985d0a6a03ee14f71694613a11e75e8af3`, cumulative tree with `0100` on top `c9b008a2f0b5bf5aab63b1c9ba2e3b45fa427c24`.  `scripts/gate-optional-build.sh` (gate 47) PASSes on that tree.

**the r500 re-cut** (default tree `bd83e431a`, tip `c90e407c2`, base `8e821c729`, `TODO` #471: the r381 fill-floor verdict is per DEVICE, block `0012`): re-cut against the new default tree (`git am` strict on it).  The artifact patches none of the lines r500 edits, so its own diff is unchanged and only the exported commit id and the `index` lines move with the tree: sha256 `43d0f32b66068eda6e193f719214426868b4c0ef6a5c86f5b7e3cb7187464f2a`, applied tree `7b971110e87a1f445d1c81494902a381cde2a6c8`, cumulative tree with `0100` on top `690c36f484642227691433196484eb4c2608baea`.  `scripts/gate-optional-build.sh` (gate 47) PASSes on that tree and **this artifact's own gate, `scripts/gate-mixed-kv.sh`, passes 12/12 there** (FLASH_ATTN_EXT default/mixed0/native0, width purity at W=1..8 for q8_0/q8_0 and both mixed pairs, three text arms, both refusals, kernel journal clean).

**the r499 re-cut** (default tree `b195df052`, tip `db4af87e0`, base `8e821c729`, `TODO` #382, blocks `0012` + `0016`): re-cut against the new default tree (`git am` strict on it).  The artifact touches none of the files r499 edits (`ggml-cuda`'s tile instantiations and the mixed-instance list), so its own diff is unchanged, but the exported commit id and the `index` lines move with the default tree: sha256 `cf6b1f372b6cc8eec3e0fd3926f335662d0dc4c5f66c4e56fe885e017cfe6f3b`, applied tree `289d40bb4a10f204c294ac0c78ebe8fe68c1f335`, cumulative tree with `0100` on top `6e46b4690ba38d5418bc60f6d0cc9ee97d22aa53`.  `scripts/gate-optional-build.sh` (gate 47) PASSes on that tree and **this artifact's own gate, `scripts/gate-mixed-kv.sh`, passes 12/12 there** (FLASH_ATTN_EXT default/mixed0/native0, width purity at W=1..8 for q8_0/q8_0 and both mixed pairs, three text arms, both refusals, kernel journal clean).

**the r497 re-cut** (default tree `a72fbbff9`, tip `4382b1c4c`, base `8e821c729`, `TODO` #387: the stage-vs-gather crossover is a property of the staging FORM, block `0012`): the artifact was NOT re-exported -- its own diff is unchanged and it applies STRICTLY (`git am`) on the new default tree (which touches `ggml-backend.cpp` only, a file this artifact does not patch), so the sha256 stays `555dd32c538951cd12784f940b8cf97a0d6195e53c04be77eb823380da8540b8`; only the applied tree moves with the default tree: `da5a118dc722025789d0141bdfc4381352a05357`, and the cumulative tree with `0100` on top is `ca66343db5b189f67f2b0fb25cc5be505e9af45a`.  `scripts/gate-optional-build.sh` (gate 47) is owed on that cumulative tree.

**the r496 re-cut** (default tree `1de856c4e`, tip `276a757c6`, base `8e821c729`, issue #485 / r496: the per-context cuBLAS residency bounded in block `0001`, `common.cuh` + `ggml-cuda.cu`): re-cut against the new default tree, `git am` strict on it; the applied tree is `e129573a17b5587bbbcfc7b91267a576e9af39e8` and the cumulative tree with the other artifact on top is `5aeb600332efe975138a1a8a5b044ad6d77ffcbc`; the sha256 is `555dd32c538951cd12784f940b8cf97a0d6195e53c04be77eb823380da8540b8` (it patches neither file `0001` edits).

**the r495 re-cut** (default tree `4ad826410`, tip `b5a1e088d`, base `8e821c729`, r495's `MOE_HOST_POOL_RAM_PCT=0` WARN fix in block `0008`/`0012` plus the rung-level trailing-blank cleanup): re-cut against the new default tree, `git am` strict on it; the applied tree is `d2743256b8d5e25eb0ee6f0c5be5b236ed253315` and with `0100` on top the cumulative tree is `1c80dbd98f7732b50827a6c75b6974b4436fda1c`; the sha256 is `bcdab631be57453273453f46d3eb364bd18885e59a41615c001ba2f7beb4894e` (the artifact's own diff is unchanged, so the cut moved the exported commit id, the `index` lines and the sha256 only).

**the r492 re-cut** (default tree `a8d7ad6b`, tip `2a719b2c4`, base `8e821c729`, the fusion dispatcher's per-graph reader-count index in blocks `0011`/`0016`): re-cut against the new default tree, `git am` strict on it; the applied tree is `96d0ed92a59433e27c805836ecdb697c4eb1dea5` and with `0100` on top the cumulative tree is `4fdbe518fad322eb3f6b19170d0060be40e1fe85`; the sha256 is `62fd1ed15639d1921274802808861d388d04f67d78661431c2eba978ea6a8ca6` (it moved with the exported commit id and the default tree in its `index` line only).

**the r489 re-cut** (default tree `93cd91ecd`, tip `1b7916dcb`, base `8e821c729`, r489's GDN prefill conv + q / k norm wave form in block `0005`): re-cut against the new default tree, `git am` strict on it; the applied tree is `06b1f18764cd57f12f4f810d4a02547f9778aff3` (the artifact touches no file block `0005` edits) and with `0100` on top the cumulative tree is `24eb7fea14d05ef6e30dca7f65ac01947efa1f10`; the sha256 is `fec63441be71b57478069a7383eabcdd27f4e6f6e7b2011d8e4d191d8a4ae43c` (it moved with the exported commit id and the default tree in its `index` line only).

**the r486 re-cut** (default tree `75fc8e78`, tip `ec7374630`, base `8e821c729`, r486's `TODO` #394 embeddings-read fix in blocks `0012`/`0016`): re-cut against the new default tree, `git am` strict on it; the applied tree is `73ade8d82739f8ed85edc2b40c8f91c104b8b5a5` and the sha256 is `b16104d27e8e895d5b56775f893eb4fdfffd73fa336ef1d74f8901929a881c59`.  The rebase was clean (it patches `src/llama-context.cpp` too, but not the reads r486 changed).

**the r484 re-cut** (default tree `ae106da30`, tip `fe9b742e5`, base `8e821c729`, PR #479 in block `0016`): re-cut against the new default tree, `git am` strict on it; the applied tree is `468d2a16f1804395b1929f68e5fdb573d78dbe92` and the sha256 is `20521f39d3f939495959e64d7ff3d7e6ea98206ccd55efeff6448fb3f4d339f1`.

# `mixed-kv` — optional block `0101`: a q8_0 K cache with a smaller V cache, read natively

**the r483 re-cut** (default tree `87c926bc0`, tip `f2e37882d`, base `8e821c729`, PR #476 in block `0003`): the
artifact's own diff is unchanged (it touches none of the three files the route amendment moves), so this cut moves the
exported commit id, the `@@` line numbers of its `ggml-cuda.cu` / `llama-context.cpp` hunks and the sha256
(`62fd66a0367ceae708a293ed8190fac07c337a531c04c379dd5bba9f1eaacd40`) only.  Its producing trees are
`4288071de59e2e03b3938ce54bdaf5feeffe94b6` alone on the new default tree and
`0f4a43410c7142c82c39ec2c50e47c6fcc435bd6` cumulative with `0100`.  `scripts/gate-optional-build.sh` (gate 47)
**PASSES** on that cumulative tree (all target, 16 shared libraries resolve).

**the r481 re-cut** (default tree `cd3b1d08`, tip `572be494c`, base `8e821c729`, issue #478 in block `0018`): the
artifact's own diff is unchanged (it touches neither `common/chat.cpp` nor the model-scan test), so this cut moves the
producing trees only: `70646c55c018e80894e59282168845db6ddd30b6` alone on the new default tree and
`863af9102a3d5f196d69e9452e29687274d6b573` cumulative with `0100`, both re-derived by `scripts/validate-set.sh` check
8 on that tree.  The sha256 is unchanged at `82e27c1aaf4825af556fb4bf4a66c4bfa89739901ced071e8d6cb506bd1a0d66` (it
also survived the r480 re-cut onto default tree `37a29d175`, which the entry below predates).
`scripts/gate-optional-build.sh` (gate 47) is owed on the new cumulative tree.

**the r470 re-cut** (default tree `55ccee2a5`, tip `cd5c831f4`, base `8e821c729`, PR #466 in block `0012`):
re-cut onto the new default tree; the artifact's own diff is unchanged, so this cut moves the exported commit id, the
`index` lines and the sha256 (`84fb513d596378fb966728c112b89080bcfb6c42f8140690fb95b5788c25ca4b`) only.  Its producing
trees are `e3d0238bc3b4948fed14c03d64e9b35859482b3c` alone on the new default tree and
`94a1057d4747f6b9b8119ba2d6f5b3f8b7bb4d10` cumulative with `0100`, both re-derived by `scripts/validate-set.sh` check 8
on that tree.  `scripts/gate-optional-build.sh` (gate 47) is owed on the new cumulative tree.

**the r460 re-cut** (default tree `a11e75a68`, tip `3f8ba32fa`, the 261208.015 `nvcc` portability amendment to
blocks `0001`/`0004`/`0006`/`0007`/`0010`): re-cut onto the new default tree; the artifact's own diff is unchanged
(it touches none of the seven amended files), so this cut moves the exported commit id, the `index` lines, the
sha256 (`274c139f9782cf83630e66bc24bd73259de6cf5a4935468605880399907e00cd`) and the producing trees only:
`1f8c95ff796ccb049a9009b9516b02606d407334` alone on the new default tree and
`4200564d52eb9a361793e6d8b52d7d331a9e1616` cumulative with `0100`, both re-derived by `scripts/validate-set.sh`
check 8 on that tree.  `scripts/gate-optional-build.sh` (gate 47) is owed on the new cumulative tree.

**Optional artifact, NOT part of the delivery.**  It was promoted into the default set as **block 17** in
r287 (`v18-4f9dfa0e3-r287`) and moved OUT again by the **r288 block-number re-org**, which is what gives it
this `0101` optional number.  Nothing here is in `patches/`, `release.json.tree`, `release.json.tip`,
`rdna-boosts-all.patch` or the fork's `rdna-boosts` branch, and a default `scripts/apply-all.sh` checkout
never contains it.  Only `scripts/apply-all.sh --include-optional` (asks `[y/N]`) or
`--include-optional-all` applies it, on top of the verified default tree.

**the `TODO` #446 re-cut** (base `8e821c729`, default tree `dd37bd23456139a1583a30d33f76d2699ae14613`, default
tip `67b9411816efe78e2f0dbf97144abe06ceea52e0`; the revision number is assigned at the tag): **the artifact's diff is
unchanged and applies strictly.**  The re-cut is the mask-less many-query WMMA correctness arm (TEST only, block
`0004`), so the `index` lines move with the default tree's blobs and the patch's sha256 moves with them
(`6d44ccf1173059dcb51a9846094ece7f1b5102d0fc34a6b59f98b0abaa6f0d2c`); the producing trees are
`91dd3fa8956116614d3a0c9629354130ce2bfef1` alone and `8759b38511d26dbc2c1a9b9359a64074aeda816c` cumulative with
`0100`.

**the `TODO` #453 re-cut** (base `8e821c729`, default tree
`3f0c644c1b26a2a1acc67a9d98d70e396ed6079f`, default tip `1f72a2987`; the revision number is assigned at the tag):
**the patch is unchanged and applies strictly.**  The re-cut is the graph-replay-identity repair (`INVARIANTS.md`
r446, blocks `0012`/`0016`), which touches neither this artifact's files nor its dispatch context, so the sha256
does not move (`d4883da1b2471db06b7ca35262896e2659dfa540da38a9679a18e443d88122cd`) and only the producing trees are
re-anchored: `6bf5b2f903cf076db9ddb09ae573ec76caeb2e61` alone and
`524c59fd34dec66d441f4aef7ee402e5e20b9896` cumulative with `0100`.  `scripts/gate-mixed-kv.sh` is its gate and is
run on the cumulative build (`scripts/gate-optional-build.sh` gate 47, PASS at `524c59fd`).

* `0101-mixed-kv.patch` -- the artifact.  sha256
  `396ed7f494285c361d1726cdfb4fdbc6093bb1965b41a743026e8586eef81ae6` (the r508 re-cut, the S1 policy/TU split
  -- the first cut that changes the artifact's own diff; every earlier cut is recorded below), producing tree
  `249edf7fd3bc429dec9bf5dc38148628ab9948e7` alone and `fbe320b204b7c2f177a7568e760b24df31fb97a0` cumulative with
  `0100`.  Before it, the r499 cut was sha256
  `cf6b1f372b6cc8eec3e0fd3926f335662d0dc4c5f66c4e56fe885e017cfe6f3b`, producing tree
  `289d40bb4a10f204c294ac0c78ebe8fe68c1f335` alone and `6e46b4690ba38d5418bc60f6d0cc9ee97d22aa53` cumulative with
  `0100`.  **r445** (default tree `78c2187e`, tip `5a982b991`): re-cut onto the re-based default tree, patch
  unchanged, producing trees `b96849a9882fefc725a9d23c390f3b9aca7c503b` alone and
  `a44159679b4763bb750e3e7090d7c8873b256e42` cumulative.  **r444**: re-cut onto the 261206 re-base's default tree (`e5fa872a`, 169 upstream commits) -- the
  cherry-pick applied cleanly, because the artifact's files are the mixed-instance list and the two tile
  instantiations, which upstream's delta did not touch beyond context.  The r443 cut's three-file build wiring is
  unchanged.
* **r443 build-wiring fix**: sha256
  `0551cc12ae57b9d9948e59bec912a6ec79a3236d82090b2c2ce47a319ed4e994` (every earlier cut is recorded below), producing tree
  `88f28be567a2c033dd0caa3b5dca24994cba79ec` alone and `f036207ff94918df6c6a1ea5c343dc3a68b51c60` cumulative with `0100`
* **r443 build-wiring fix (current)**: **re-cut at the same r443 default tree**
  `947a214520b899e70bb085fd06f68257e1643c6f` (default tip `90075cb0a`), because the r443 cut **could not run at
  all** -- the artifact's own gate died in its first arm.  The tree did not move; only the artifact's three files
  did.

  **The defect.**  `libggml-hip` carried **ten undefined** `ggml_cuda_flash_attn_ext_tile_case<hs,dv,q8_0,{q4_0,q5_1}>`
  symbols, so `test-backend-ops` (and any server reaching a mixed pair) aborted with `symbol lookup error` before a
  single mixed case ran.  Two independent causes:

  1. the pair's tile TUs were named `fattn-tile-instance-dkq256-dv256-q8_0-<type_v>.cu`, which the delivery's
     `ggml_cuda_fattn_instances()` glob (`fattn-tile-instance-<type_K>-<type_V>*`) **never matches**, so they were
     never compiled -- and `common.cmake`'s comment saying the glob picks them up was false;
  2. they carried head 256 only, while `ggml_cuda_flash_attn_ext_tile_switch_head_size()` instantiates the whole
     head-size switch for whatever pair it is called with.

  **It was invisible to every existing check**: a shared library is *allowed* to carry undefined symbols, so the
  tree links, `all` builds and `scripts/gate-optional-build.sh` (gate 47) reported PASS at r443.

  **The fix.**  The mixed pair is now ONE TU per pair, `fattn-tile-instance-q8_0-<type_v>.cu`, carrying every head
  size the switch names (12, the same set and the same DKQ→DV overrides the diagonal TUs carry) -- the delivery's
  per-pair typed-instance form, and the file name the glob matches.  `fattn-tile.cu`'s mixed arm is unchanged
  (it keeps `tile_switch_head_size`, which is now fully satisfied, so widening the pair later needs no edit here).

  **Validated.**  `nm -u libggml-hip.so.1 | grep -c flash_attn_ext_tile_case` = **0**;
  `scripts/check-shlib-symbols.sh` on the optional build green (16/16 libraries resolve); `scripts/gate-mixed-kv.sh`
  **12/12** (three `FLASH_ATTN_EXT` arms, three width-purity pairs, three text arms, both refusals, fault scan);
  `scripts/gate-optional-build.sh` PASS (`OPTIONAL_BUILD=PASS (2 artifacts, tree
  f036207ff94918df6c6a1ea5c343dc3a68b51c60, all target)`); `scripts/validate-set.sh` green, check 8 re-deriving
  `88f28be567a2c033dd0caa3b5dca24994cba79ec` alone and `f036207ff94918df6c6a1ea5c343dc3a68b51c60` cumulative with
  `0100`.

  The measurement line at r443 (the q8_0/q4_0, q5_1 rows: `7021/7021` was the pre-r443 count; this build's matrix
  reads **7709/7709** on the default arm and **7693/7693** with `GGML_CUDA_FA_KV_MIXED=0` / `_NATIVE=0`) is the
  first hardware run the artifact has had since r421.
* **r443 re-cut verification (superseded by the build-wiring fix above)**: **re-cut** at the **r443** default tree
  `947a214520b899e70bb085fd06f68257e1643c6f` (default tip `90075cb0a`, base `81a22ceb7`), and this re-cut CHANGES the
  artifact, for two reasons.

  1. **`q5_0` is no longer a mixed V type** (the maintainer's decision).  r443 retired `q4_1`/`q5_0` as K/V types, so
     `GGML_CUDA_FA_Q8_0_Q5_0` is no longer defined and the `FATTN_TILE_MIXED_CASE(Q5_0)` arm could not compile.  The
     mixed set is now `q8_0` K with `q4_0` or `q5_1` V, in `fattn-rdna.cuh`'s gate, `fattn-tile.cu`'s dispatch,
     `generate_cu_files.py`'s loop, `llama-context.cpp`'s acceptance rule and `test-backend-ops.cpp`'s matrix.
  2. **a pre-existing defect is fixed**: the shipped artifact referenced `SOURCE_FATTN_TILE_MIXED` in its generator
     loop but never defined it, so `generate_cu_files.py` raised `NameError` and the artifact could not regenerate
     its own instance TUs (and the three `fattn-tile-instance-dkq256-dv256-q8_0-<tv>.cu` files it needs were never
     checked in either).  The template is now defined and the two TUs are part of the cut.  Until r443 the artifact
     only worked if the mixed TUs happened to be present from an older tree.

  `scripts/validate-set.sh` check 8 re-derived `733f1561826e82de29b609d54fbfb27edd6eca45` alone and
  `1f831c3b107492ab1a45fc7e1a3e52dd1ab64f99` cumulative with `0100`, and it applies **strictly**.

  **Every measurement below taken before r443 that names `q5_0` is a HISTORICAL record and is left as written**
  (the mixed `q8_0`/`q5_0` arm no longer exists).  The r443 cut was not re-measured on hardware: the two
  surviving arms (`q4_0`, `q5_1`) are unchanged, and `q5_0` was retired on its own measurements, not on
  a measurement of this artifact.
* **r442 re-cut verification (superseded by r443)**: **re-cut** at the **r442** default tree `8c3e722fa3b52c6e08f4790977624210de7faf90` (default tip `97fade180`, base `81a22ceb7`).  This artifact touches none of the lines PR #438 edits, so it applies **strictly** and its own diff is unchanged -- the sha256 moved with the exported commit id and the re-anchored hunk offsets, and only the producing trees moved (a produced tree is `default tree + this patch`).  `scripts/validate-set.sh` check 8 re-derived `62aee039faeeacf5557cbfc5f4067fd9b5dbc31f` alone and `24b1574988170d15989d28de4bebbf71b83efde2` cumulative with `0100`, and `scripts/gate-optional-build.sh` (gate 47) built the cumulative tree.
* **r441 re-cut verification (superseded by r442)**: **re-cut** at the **r441** default tree
  `d16de8fcad995e9dd44dc0bc9145166848aeaae6` (default tip `e2abacd0e`, base `81a22ceb7`) because the default tree moved with the
  PR #437 promotion.  The artifact's own hunks are unchanged (it applies strictly; only `index`/hunk offsets moved) and
  `scripts/validate-set.sh` check 8 re-derived both producing trees: `b76a1069dfb1349857e3582b3c897dd2e79923fa` alone,
  `ad553062aa61857e0181b7eed9dc73b04cc8ce9b` cumulative with `0100`.
* **r440 re-cut verification**: **re-cut** at the **r440** default tree
  `91d350c750351502ee5735b09092c3c433f2c0b5` (default tip `0d2629cb7`, base `81a22ceb7`) because the default tree moved with the
  issue #440 fix.  The artifact's own hunks are unchanged and it applies strictly: producing tree
  `28161388c8b17d2605b1aba589a6fc53c6eada72` alone, `8f0f8cef9f34db5a3a0762fd833281a1a57a291a` cumulative with `0100`.
* **r436 re-cut verification**: **re-cut** at the **r436** default tree
  `b73d481023f1d3c9166913c0ab6c2bec7bb2136c` (18 official blocks `0000`-`0017` + temporary `0300` + `0301`, default
  tip `195580514`, base `81a22ceb7`) because the delivery amended `ggml/src/ggml-cuda/ggml-cuda.cu`'s device iface
  (issue #439's `mem_pool_separate` registration, the line before this artifact's own iface work would have landed).
  The artifact's hunks are unchanged; its producing tree is `2897e60f4f6fec9fb5f6143173c1f529fa9636f1` alone and
  `0c513306c6b6b72dabfb82951639fa22b967cfde` cumulative with `0100` (both re-derived by `scripts/validate-set.sh`
  check 8; gate 47 rebuilt the cumulative tree on this cut).
* **r434 re-cut verification**: applies strictly at the **r434** default tree
  `8e669436875a9991269306d41a8c49345b6d9dcb` (18 official blocks `0000`-`0017` + temporary `0300` + `0301`, default
  tip `79a21bc99`, base `81a22ceb7`) with no re-cut needed and the sha256 unchanged -- r434 amends blocks `0012`
  (`src/llama-model-loader.{h,cpp}`) and `0015` (`src/llama-expert-gtt.cpp`), neither of them this artifact's files,
  so only the producing tree moves: `5a0fc011057b534eedc4261416c3027c2e63f3e3` alone,
  `81777b081f20e89b8976fa038990fc3266beaa36` cumulative with `0100` (re-derived by `scripts/validate-set.sh`
  check 8; gate 47's build was NOT re-run on this cut -- the artifact's hunks are untouched, so the r421 PASS
  carries).
* **r433 re-cut verification**: applies strictly at the **r433** default tree
  `f7786681a90d0de15eac29d181be97a82e4645a6` (18 official blocks `0000`-`0017` + temporary `0300` + `0301`, base
  `81a22ceb7`) with no re-cut needed and the sha256 unchanged -- r433 amends blocks `0000`
  (`ggml/CMakeLists.txt`'s `GGML_CUDA_FA_QUANTS` default) and `0017` (`docs/build.md`), neither of them this
  artifact's files, so only the producing tree moves: `1d2e5a3cab97fb00866c9ee89cc34e7a17b5b4e3` alone,
  `addb58c2099969ca1371bdcda70a37b3c08117c5` cumulative with `0100` (re-derived by `scripts/validate-set.sh`
  check 8; gate 47's build was NOT re-run on this cut -- the artifact's hunks are untouched, so the r421 PASS
  carries).
* **r432 re-cut verification**: applies strictly at the **r432** default tree
  `28abd80ee9c95c471284a6da8269950f87ba7558` (18 official blocks `0000`-`0017` + temporary `0300` + `0301`, base
  `81a22ceb7`) with no re-cut needed -- r432 amends block `0010` only (`ggml/src/ggml-cuda/hc-mix.cu`,
  `tests/test-backend-ops.cpp`), so the sha256 is unchanged and only the producing tree moves:
  `28324352b70c0ccccb29bc8c3eb30bc370deb75b` alone, `f5d2d671fc06504a7a4c3e420633fa72b5b85527` cumulative with
  `0100` (re-derived by `scripts/validate-set.sh` check 8 and built by gate 47).
* **r431 re-cut verification**: applies strictly at the **r431** default tree
  `97ed70e88fb785471101e1d6ceada2bf51858950` (18 official blocks `0000`-`0017` + temporary `0300` + `0301`, default
  tip `46188a79d`, base `81a22ceb7`), sha256 `b5f40e4c86a8318e602bcaa575f011b2b4f7e03af53b6dbd3c2695834f3c9772`,
  producing tree `b9f81f981d60a60fb62cbbf3f7f80dffb1ad741d` alone and
  `9ebf8ba3d65e1340d0511fd7573a7ee3bad84bf4` cumulative with `0100`.  Re-cut because r431 amends blocks `0012` and
  `0017`; this artifact's hunks touch neither block's files, so it applied strictly and only context moved
  (`scripts/validate-set.sh` check 8 re-verifies the trees every run).  Gate 47 (build) is owed on this cut.
* **r428 re-cut verification**: applies strictly at the **r428** default tree
  `bfcbe3ff5998f6036ceac914e21b045abd82718a` (18 official blocks `0000`-`0017` + temporary `0300` + `0301`, default
  tip `96265d6dd`, base `81a22ceb7`), sha256 `a978abf3cd7a794aaaf26af41ab64cfa4a5961a803c90faa332e29288e21684d`,
  producing tree `3977e1559878a3ded50050a3ec940a966e8d976c` alone and
  `0f379c5324a56301808d864c265830511ab91583` cumulative with `0100`.  Re-cut because block `0011` was amended
  (PR #402); this artifact's hunks do not touch that block's files, so only context moved and the cut is
  regenerated against the new tree (`scripts/validate-set.sh` check 8 re-verifies the trees every run).
* **r424 re-cut verification**: applies strictly at the **r424** default tree
  `7e6c4de5edbc080c935ba50b3094b1a198f4260c` (18 official blocks `0000`-`0017` + temporary `0300` + `0301`, default
  tip `d3f15dad0`, base `81a22ceb7`), sha256 `38391491fa527fc8c21d2b540f3c364108653b8a5bc249166fe23f73f56be33c`,
  producing tree `01c9b1f31e8dec797e852a09d97b82dec4ccbd33` alone and
  `894a3d3f5dbcafddadaed31bb2ff4480b52924bb` cumulative with `0100` (`scripts/validate-set.sh` check 8 on both; gate
  47 was not re-run on this cut -- r424 is a Meta-backend view-slot fix in `src/llama-context*` and
  `ggml-backend-meta.cpp`, which this artifact's hunks do not touch, so the r422 PASS carries).  A mechanical re-cut:
  the patch applied strictly and unchanged in content.
* **r422 re-cut verification (superseded by r424)**: applies strictly at the **r422** default tree
  `17c83014b56261e5d1f5eb7f5c509fb5f55e4de1` (18 official blocks `0000`-`0017` + temporary `0300` + `0301`, default
  tip `52122ad41`, base `81a22ceb7`), sha256 `4512c4d31bef1a69243bfad7a404a31e480de85e207931368cee0ae1689ceb02`,
  producing tree `211d4141d2b7a7cf4b6deb1c17243c881a865a8f` alone and
  `ef60e632738fca0ecd1665cd4cc55cceeac7db41` cumulative with `0100` (`scripts/validate-set.sh` check 8 and
  `gate-optional-build.sh` PASS on both).  A mechanical re-cut: r422 is two Windows-only fixes (GitHub issues
  #425/#426), and only this artifact's `0101-mixed-kv.patch` header line moved with the delivery's patch count;
  its FA tile hunks are untouched.
* **r417 re-cut verification (current)**: applies strictly at the **r417** default tree
  `2f4c28f4f1df283207b7f4721e8d9195d684c141` (18 official blocks `0000`-`0017` + temporary `0300`, default tip
  `f0c40af8`, base `81a22ceb7`), sha256 `f470c810522a541962875d76acb1ecc2c4f3e40b1bfb1293288850fe00795525`,
  producing tree `c44a47806e7557984e037faeb963544df015452f` alone and
  `6e023d6ee86c821b8a81843e36b66f57472e52a9` cumulative with `0100` (both re-verified by `scripts/validate-set.sh`
  check 8 on every run).  A mechanical re-cut: r417 replaced the GDN rollback engine (`TODO` #401), which this
  artifact's FA tile hunks do not touch.  `scripts/gate-mixed-kv.sh` and gate 47 were **not** re-run on this cut (the
  artifact's files are untouched by r417); their r411 PASS carries until the next promotion attempt.
* **r421 re-cut verification (superseded by r422)**: applies strictly at the **r421** default tree
  `5f69677874748ab159a062e4f8be76e23220766b` (18 official blocks `0000`-`0017` + temporary `0300` + `0301`, default
  tip `f06ae95414ed9d79`), sha256 `8991f9c39b88dcc7ca33f9f70f483b61fb927eb0644320a651ad0d0704b6aa58`, producing tree
  `c87a2e8a763548eb2ea1dd238ad4eee6f7096d87` alone and `f0cfc40d72c60a9bc4d585f36d91d064abcc208f` cumulative with
  `0100` (`scripts/validate-set.sh` check 8 and `gate-optional-build.sh` PASS on both).  **This cut changes the
  artifact's behaviour for an UNCOMPILED pair** (see the section below): it is now REFUSED (the op takes the CPU
  backend) instead of staged, and the staging fallback that faulted is deleted.  `gate-mixed-kv.sh` reads **14/14
  PASS** on `build-rocm-fa12` (7693/7693 op arms) and now **refuses** a default-quants build (exit 2).
* **r411 re-cut verification**: applies strictly at the **r411** default tree
  `376f078e60a619e32eb4d1b6763802548c5d11c8` (18 official blocks `0000`-`0017` + temporary `0300`, default tip
  `a1ae66544`, base `81a22ceb7`), sha256 `4c20d776140dd9c8d1568f1cb5ef6d376ec4b901c089ca1e9069a1dc87fd120a`,
  producing tree `682ddaa4a3fb738884707ca5da3ecfe5e7b3d07f` alone and
  `34d50cf6ba3af892bea340f9244d5a1074cd9796` cumulative with `0100` (both re-verified by
  `scripts/validate-set.sh` check 8 on every run; `scripts/gate-mixed-kv.sh` **14/14 PASS** on the `fa12` config this
  artifact's README requires, in the r411 ladder).  Mechanical re-cut: block `0011` grew (the gemma4 decode fusions),
  and r410's issue #415 moved device accessors this artifact does not touch.
* **r410 re-cut verification**: applies strictly, unchanged, at the **r410** default tree
  `69739369a18ff70b722f0149a6f3750db3c4dcbd` (18 official blocks `0000`-`0017` + temporary `0300`, default tip
  `0dbb386de`, base `81a22ceb7`), sha256 `4fbab7d031ac377534e27c243741f90f1348a94213c7234d3ebbc6d9f5599e14`,
  producing tree `7735096e00a6eb6f24794ee93e85ffa78aad9f78` alone and
  `62bb5c275e09ff88e9b180dbb52a20770e2296ee` cumulative with `0100` (both re-verified by `scripts/validate-set.sh`
  check 8 on every run).  **A mechanical re-export, not a re-derivation**: r410's change is in
  `ggml-cuda.cu`'s device accessors and in `mmb.cu`/`moe-expert-cache.cu`/`allreduce-hip.cu`, none of which this
  artifact's hunks touch.
* **r400 re-cut verification (superseded by r410)**: applies strictly at the **r400** default tree
  `ed8163a38bf2a6407c03f4b2f92d5af82e3dec1e` (18 official blocks `0000`-`0017` + temporary `0300`, default tip
  `13bcd05d5`, base `81a22ceb7`), sha256 `0429cbde5a7ef5bf65a8649528964d8b4c36a98a7b9d8770fec3beab15916c5e`,
  producing tree `b9c60d96c69fa15bf1ca7fcadbcd7fecd3c324b4` alone and
  `511324749fd13aa40ed17dcbfab52f161db1e8cc` cumulative with `0100` (both re-verified by
  `scripts/validate-set.sh` check 8 on every run; `scripts/gate-optional-build.sh`, gate 47, PASS on the cumulative
  tree, and `scripts/gate-mixed-kv.sh` **14/14 PASS** on the config below).  **The kernel side is now SUBSUMED**: the
  r400 re-cut's typed per-(K,V)-pair instance set already emits every pair at every head size, so this artifact's
  own macro and its three head-256 TUs were retired; what remains is the acceptance predicate, the launcher's
  `type_V`, and the F16-override guard.  Because it changed shape, this is a re-derivation, not a mechanical rebase.

## The build configuration this artifact needs (READ THIS BEFORE RUNNING ITS GATE)

With the **default** `GGML_CUDA_FA_QUANTS` (the seven diagonal pairs since r433; nine from r404 to r432) the
three mixed pairs are **not
compiled**, and `0101` then correctly stages both operands to f16 — so the mixed arms of `gate-mixed-kv.sh` cannot
be exercised and the gate can "pass" vacuously.  Build with the pairs added:

```sh
EXTRA_CMAKE_FLAGS='-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3;q8_0-q4_0;q8_0-q5_1' \
  BUILD_DIR=build-rocm-fa12 ~/bin/build-llama-rocm
```

That is `build-rocm-fa12` in the release record, and it is the only config on which this artifact's gate means
anything (`INVARIANTS.md` r400, "the 0101 guard's `tile_type_op` F16 override").  The reachability predicate reads
the **kernel's** type pair (after `tile_type_op`), not the cache's `type_V`.

**A default-quants build is now REFUSED by the gate (arm 0), and that is the fix for `TODO` #421 (retired at r421).**
Before r421 the uncompiled pair reached the f16-staging fallback and **aborted with
`HSA_STATUS_ERROR_MEMORY_FAULT`** in `dequantize_block<..., dequantize_q4_0>` at head 256 on gfx1201 -- and the process
could then spin (32 min at 100 % CPU, measured), so a release could read a vacuous pass or hang.  Since r421:
`ggml_cuda_fattn_tile_kv_mixed_ok()` requires the pair's instance to be **compiled**
(`GGML_CUDA_FA_Q8_0_Q4_0 != 0` ..., from `GGML_CUDA_FA_QUANTS`), `ggml_cuda_flash_attn_ext_supported()` refuses an
uncompiled mixed pair so the op takes the **CPU backend** (`test-backend-ops` prints `not supported [ROCm0]`, and the
op matrix passes 7693/7693 with no fault), and the staging fallback itself is **deleted** (an unreachable
`GGML_ABORT` remains as a guard).  `GGML_CUDA_FA_KV_MIXED=0` therefore declines the pair to the CPU rather than staging
it.  `scripts/gate-mixed-kv.sh` reads the build's `CMakeCache.txt` and exits 2 with the command above when the pairs
are not compiled.  On the `fa12` config the gate reads **14/14 PASS** (7693/7693 op arms in all three settings).
* **r376 re-cut verification (current)**: applies strictly at the r376 default tree
  `223fbb80b1f2340b9bac698f5da8820d29d8f8f8` (18 official blocks `0000`-`0017` + temporary `0300`, default tip `01eb98010`), sha256
  `01eeeb6dffb768beb5dcdb81ffa3dfbae1e20af8ed1a9834d2d335429486e70e` -- the sha moved because the exported commit id did, and the cut was REBASED rather than
  re-applied: r376 amends block 05, which owns `ggml/src/ggml-cuda/fattn-tile.cuh`, the file this
  artifact adds `type_V` to.  The only textual conflicts were the two seams where the new padded
  GQA-6 fold lands beside it (the `launch_fattn_tile_switch_ncols1` template line, and the
  `generate_cu_files.py` instance emitters), both resolved by keeping both sides; the fold's
  dispatch tests the OPERANDS (`K->type == V->type == Q8_0`), so a mixed pair can never take a
  kernel that has one K/V type.  **One line of this artifact is a fold consequence, not a mixed-K/V one**:
  with `type_V` in the tile kernel the fold's unfolded-REFERENCE kernel pointer must name it
  (`flash_attn_tile<..., type_KV, type_KV>`), and without that hunk the cumulative tree does not compile --
  the class gate 47 (issue #371) exists for.  Producing tree `f7af34607a981fe40a9f66f3d6358bab460e9ffc` alone
  and `9ee987063680ec8c8c15f806d6519e64e6f26725` with the other optional artifact on top; `scripts/validate-set.sh` check 8 re-verifies
  all three trees on every run.
* **r375 re-cut verification (superseded by r376)**: applies strictly at the r375 default tree
  `5fccfbcdc6c5dba3db5972362656b952d7a033ad` (18 official blocks `0000`-`0017` + temporary `0300`, default tip
  `5c35fca85`), sha256 `fecd7c50d1c973107ccd5ac9f1e7db362738d0f3e6ae06897b78a91857b2b840` -- **mechanical**, though
  r375 amends one of this artifact's ten files (`src/llama-context.cpp`, the transport sizing's constructor skip
  is untouched by it; the artifact's own hunk is elsewhere in the file): the diff body is untouched and only the
  `From` id, the blob index and the hunk line numbers moved, and it applies **strictly** (`git am`, no `-3`);
  producing tree `c830fd2e045366b6c94fb93d5751d5f1834a2475` alone and
  `3a30b43776a224423d1912d9cffbf686c62a6464` cumulative (both re-verified by `scripts/validate-set.sh` check 8).
  `scripts/gate-optional-build.sh` (gate 47) is owed on this tree and is run in the r375 release ladder.
* **r374 re-cut verification (superseded by r375)**: applies strictly at the r374 default tree
  `760fa359026d1ce33cf22be3377311b95877bfa8` (18 official blocks `0000`-`0017` + temporary `0300`, default tip
  `f5f7a8e25`), sha256 `4f9a7609962aede998f238a65179dbef3c71c0768f22c62445207e1c3fb46ed4` -- **mechanical**, though
  r374 amends two of this artifact's ten files (`src/llama-context.cpp`, the same-type K/V gate and the
  zero-length state piece; `common/arg.cpp` is not one of them): it applies **strictly** (`git am`, no `-3`), so
  the diff body is untouched and only the `From` id, the blob index and two hunk line numbers moved; producing tree
  `449dc292d3523723bcec6dd5c087ce227f2eca0c` alone and `b9bda9362228602aa4d14e702387c1e46d46de12` cumulative, and
  `scripts/gate-optional-build.sh` (gate 47) **PASS** on the cumulative tree.  `validate-set.sh` check 8 re-verifies
  all three trees on every run; the r353 port verification below is still the numbers of record (the artifact's own
  code did not change).
* **r372 re-cut verification (superseded by r374)**: applies strictly at the r372 default tree
  `7c1728b37d8b914724e62156559eddf0301c062c` (18 official blocks `0000`-`0017` + temporary `0300`, default tip
  `5e844cbc6`), sha256
  `ba75c00cdd3c0e0e2efd49c52c3e384f2783686f797f4eddce6aa72544eccf4c` -- **unchanged**, unlike a re-cut: r372
  amends block 05, which owns `ggml/src/ggml-cuda/fattn.cu` (one of this artifact's ten files), but the only
  hunk in that file is in `ggml_cuda_flash_attn_ext_get_alloc_size`, while r372's change is in
  `switch_ncols2`'s RDNA4 tensor-split rule, so the patch's own diff and export are untouched and it needed no
  rebase; producing tree `8bacc3b7c30c61cd3a5fae5dec4428a9bfd68a97` alone, and with the other optional artifact
  on top, the cumulative tree is `d74527df00cb751fdf695ef3d7be38346c485f87`.  `scripts/gate-optional-build.sh`
  (gate 47) **PASS** on the cumulative tree (`all` target, 212 s).  `validate-set.sh` check 8 re-verifies all
  three trees on every run; the r353 port verification below is still the numbers of record (the artifact's
  own code did not change).
* **r367 re-cut verification (superseded by r372)**: applies strictly at the r367 default tree `2ff670ba83e5160abf16d20355aeded52cb744f0`
  (18 official blocks `0000`-`0017` + temporary `0300`, default tip `83b254bea`), sha256
  `0783b165c67d497c1d8db7160b3557cec0f3b41c2fa4c27338804f0dbf0f70d3` -- **this cut also repairs the artifact's own
  content** (GitHub issue #371): r360's rebase had inserted `ggml_cuda_fattn_tile_type_V` between
  `ggml_cuda_fattn_kv_pair_native_host`'s `return` and its closing brace, leaving the outer function unclosed
  (`fattn-rdna.cuh` brace balance 97 open / 96 close) -- the patch applied, the tree re-verified, and the tree did
  not compile for seven releases.  The one missing `}` is restored (balance 97/97), so the produced tree goes
  `791c489d` -> `9357ca2924e80cbb0bf4593e3af7c9b1248dc553` alone, and with the other optional artifact on top the
  cumulative tree is `c5ad54d972c59c0717c8476647fd64d6621977d8`.  Verified on the optional-applied build:
  `scripts/gate-optional-build.sh` **PASS** (the `all` target now compiles; the pre-fix artifact at the same tree
  fails with the reporter's `function definition is not allowed here` at `fattn-rdna.cuh:369`), and
  `scripts/gate-mixed-kv.sh` **14/14 PASS** on gfx1100 (`FLASH_ATTN_EXT` 7493/7493 in the default, `KV_MIXED=0`
  and `KV_NATIVE=0` arms; width purity q8_0/q8_0 and q8_0/q4_0,q5_0,q5_1 `maxdiff 0`; four text arms; both
  refusals; journal clean).  `validate-set.sh` check 8 still re-derives all three trees on every run -- but a tree
  check is not a build, which is what gate 47 (`gate-optional-build.sh`) now covers.
* **r366 re-cut verification (superseded by r367)**: applies strictly at the r366 default tree `82afebd108d63b6220884d41080009561f0821e2` (18 official blocks `0000`-`0017` + temporary `0300`, default tip `489810652`), sha256 `b9d9be9e9f2597ccd0ba6783f2faaf7e7e28219ac182852be5720d552ff960ff` -- the sha moved because the exported commit id did, not the artifact's own diff: r366 amends block 10 (`ggml/src/ggml-cuda/ggml-cuda-slab.cu`, the slab's wide band is armed by the prefill pass rather than by the carved ring hole), which no file here touches, so the cut was re-exported against the new tree and applied with nothing to reconcile; producing tree `791c489d6ddb7ab84177597cf177cce1e6c7820b` alone, and with the other optional artifact on top, the cumulative tree is `f54c5d78e853f312b34f0ab6c5bcd4004e500667`.  `validate-set.sh` check 8 re-verifies all three trees on every run; the r353 port verification below is still the numbers of record (the artifact's own code did not change).
* **r365 re-cut verification**: applies strictly at the r365 default tree `21efb08247edc142c649d2dcda771abb73fee810` (18 official blocks `0000`-`0017` + temporary `0300`, default tip `7ad7f533c`), sha256 `b651651b9ddda31f6518debe4a4d0dac480d741ea881c60830d4dd336f0d8b59` -- the sha moved because the exported commit id did, not the artifact's own diff: r365 amends block 16 (`tools/server/server-{context,queue,slot-sched}.*`, the server's KV admission), which this artifact's server hunks now sit beside, so the cut was re-exported against the new tree and applied with nothing to reconcile; producing tree `f31b444f11401efd821bd913428ec098300758b3` alone, and with the other optional artifact on top, the cumulative tree is `43ee504d461f63e663db7426e28273756bc00ee1`.  `validate-set.sh` check 8 re-verifies all three trees on every run; the r353 port verification below is still the numbers of record (the artifact's own code did not change).
* **r360 re-cut verification (current)**: applies strictly at the r360 default tree `4674dd9f2e83894895d71b7e987a06d80fa70813` (18 official blocks `0000`-`0017` + temporary `0300`, default tip `3be8b9bd1` (the deterministic re-cut of the same tree); sha256 `f861f9a36198a3c8bf46bdd2a15fac5b6a9ac0987833908e5a7dcb0d2f84594f` -- the sha moved because the exported commit id did, not the diff: r360 amends blocks 09 and 10, and block 10 owns `ggml/src/ggml-cuda/fattn-rdna.cuh`, where this artifact's `ggml_cuda_fattn_tile_type_V` hunk lands directly after r360's new `ggml_cuda_fattn_kv_pair_native_host` -- so the cut was REBASED (one textual conflict, resolved by keeping both functions, the artifact's unchanged)), producing tree `f455c3121bd4e1acd0a518c90eb947136cc5cd4c`; with the other optional artifact on top, the cumulative tree is `8bd172df5d98e698a6868d645afa626cdfc6c19a`.  `validate-set.sh` check 8 re-verifies all three trees on every run; the **r329-tree port verification below is still the numbers of record** (the artifact's own code did not change).
* **r358 re-cut verification (superseded by r360)**: applies strictly at the r358 default tree `84d50a416183a159c504fab508a84c0d5ddb859f` (18 official blocks `0000`-`0017` + temporary `0300`, default tip `dcee0fc34`; sha256 `10f4c66835586dd1449d527c3ae48f1848a590c4bf98276e4346e4b59788977d` -- the sha moved because the exported commit id did, not the diff: r358 amends block 05, which owns `ggml/src/ggml-cuda/{fattn.cu,fattn-common.cuh,fattn-mma-f16.cuh,fattn-rdna.cuh}` -- three of this artifact's ten files -- so the cut was re-verified rather than assumed, and it applied with nothing to reconcile: the `fattn-rdna.cuh` hunk lands on the band predicate's `kv_quant` term, while r358 adds an early `src[5] != nullptr` return at the top of that function, and the `fattn.cu` hunk is in `get_alloc_size`), producing tree `cca36b57f6e2f9bf699ee39127a9aa4c742eebd9`; with the other optional artifact on top, the cumulative tree is `b00ce41dd2d408a969cfc7ad1af42f9ce7eb1daf`.  `validate-set.sh` check 8 re-verifies all three trees on every run; the **r329-tree port verification below is still the numbers of record** (the artifact's own code did not change).
* **r356 re-cut verification (superseded by r358)**: applies strictly at the r356 default tree `2dbfffd60a5f7490a90498967d83ccbe8cb569e8` (18 official blocks `0000`-`0017` + temporary `0300`; sha256 `b7b496dc6b593ebdc0cf723e95a995c5285144daa23e80c3edafe3ed42f22062` -- the sha moved because the exported commit id did, not the diff: r356 adds block 17, which owns `ggml/src/ggml-cuda/{common.cuh,convert.cu,dequantize.cuh,getrows.cu,ggml-cuda.cu,ggml-cuda-try-fuse.cu,mmvq.cu,tq.cu,tq.cuh}`, none of this artifact's files), producing tree `669b40949e30cec77bf1c3613c9c4ef3d4091523`; with the other optional artifact on top, the cumulative tree is `2f7f97dc919539992107a4926c8771974e9494c2`.  `validate-set.sh` check 8 re-verifies all three trees on every run; the **r329-tree port verification below is still the numbers of record** (the artifact's own code did not change).
* **r355 re-cut verification (superseded by r356)**: applies strictly at the r355 default tree `4244d077effe09a44a4763dd0cabbbf8f37bdf05` (sha256 `1f22b372d60b5c52776a4ccd83fe8100ba9564bbfa67125cbc8eb9c795172c8a` -- **unchanged**, unlike a re-cut: r355 amends block 10 only, inside `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu` (the GDN output-norm fold's matcher takes the skip's decision and its reader counts are one walk), none of this artifact's files, so the patch's own diff and export are untouched and it needed no rebase), producing tree `1018f175b76cf4eca94d2654aed62ed72046149d`; with the other optional artifact on top, the cumulative tree is `cdeae8f29c7f419332c019d0d3d252aeee8aaa18`.  Only the trees moved, because a produced tree is `default tree + this patch` and the default tree moved.  `validate-set.sh` check 8 re-verifies all three trees on every run; the **r329-tree port verification below is still the numbers of record** (the artifact's own code did not change).
* **r353 re-cut verification (superseded by r355)**: applies strictly at the r353 default tree `27db9bfd4ef7f41c7df60f704410de28863beac3` (sha256 `1f22b372d60b5c52776a4ccd83fe8100ba9564bbfa67125cbc8eb9c795172c8a` -- **unchanged**, unlike a re-cut: r353 amends block 10 only, inside `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu` / `common.cuh` / `ggml-cuda.cu` (the GDN output-norm fold's SILU widening), none of this artifact's files, so the patch's own diff and export are untouched and it needed no rebase), producing tree `c5cb865a4237729c1416670ddc5d7842dd3ec357`; with the other optional artifact on top, the cumulative tree is `790e050d12ea05858ced2ebe50b46e38b3764f0c`.  Only the trees moved, because a produced tree is `default tree + this patch` and the default tree moved.  `validate-set.sh` check 8 re-verifies all three trees on every run; the **r329-tree port verification below is still the numbers of record** (the artifact's own code did not change).
* **r351 re-cut verification (superseded by r353)**: applies strictly at the r351 default tree `8851b0d02b74060f462088617e8a7ff328c8c5ed` (sha256 `d677b9253e07e8f02ea707d6c1c9eb06ec094d696fa37253fb9565be1334c824`), producing tree `e80a98cb4553c1accfe299c7a0ceee666537000e`; with the other optional artifact on top, the cumulative tree is `91f52b417643df489dcba548894b5a394ad1dc8f`.  Mechanical re-cut (`git am`, no `-3` needed): r351 amends block 17 only (`ggml/src/ggml-cuda/ggml-cuda.cu` -- two wiring fixes for issues #353/#354 -- plus the block-0300 offset shift), none of them this artifact's files, so its own diff is unchanged and the sha256 moved only with the exported commit id.  `validate-set.sh` check 8 re-verifies all three trees on every run; the **r329-tree port verification below is still the numbers of record** (the artifact's own code did not change).
* **r350 re-cut verification (superseded by r351)**: applies strictly at the r350 default tree `83bdb702510693916340031ba2cb9e42eb5dfd04` (sha256 `6ccfd033fec99c1493a1a7c622b231d755a521fe8dec25f3c3f4cc8266dacb10`), producing tree `df1287b64c46e8c155a67d12e24a2c136e2cb749`; with the other optional artifact on top, the cumulative tree is `8dff92e0062165631b6942b6ae7de63c67fe2f6b`.  Mechanical re-cut (`git am`, no `-3` needed): r350 amends block 17 only (`common/speculative.{h,cpp}`, `common/common.{h,cpp}`, `tools/server/server-context.cpp` -- the speculator on the two-arm server, `TODO` #364), none of them this artifact's files, so its own diff is unchanged and the sha256 moved only with the exported commit id.  `validate-set.sh` check 8 re-verifies all three trees on every run; the **r329-tree port verification below is still the numbers of record** (the artifact's own code did not change).
* **r345 re-cut verification (current)**: applies strictly at the r345 default tree `0d2f70e6c44eb246a9c71f29e015d6ebe98f214d` (sha256 `b91e2bf00ff1ea4f95a6dc8025d95f6a70d991aee2df5055becc1d00fa9365c5`), producing tree `13611034a625b0958addbbfb6b7fb346f188a617`; with the other optional artifact on top, the cumulative tree is `3cf56a5af604cc7ee67336b70248e439a17300d4`.  Mechanical re-cut (`git am`, no `-3` needed): r345 amends block 09 (`ggml/src/ggml-cuda/moe-expert-cache.cu`, the MoE device gather's used-expert bitmap, issue #350) plus the wording of block 12's `device gather:` census line, none of them this artifact's files, so its own diff is unchanged and the sha256 moved only with the exported commit id.  `validate-set.sh` check 8 re-verifies all three trees on every run; the **r329-tree port verification below is still the numbers of record** (the artifact's own code did not change).
* **r344 re-cut verification (superseded by r345)**: applies strictly at the r344 default tree `39fcfe7b42035ffbdde2366926a2677cd4a89ea5` (sha256 `b1be5c5971c3ee51d02e2851b337bbf631b17e8a2735d01af09e6fcc156fd9e7`), producing tree `10ebc31c626f31f42b014987f501309eb0f9e829`; with the other optional artifact on top, the cumulative tree is `5f63cebbe95cc31aa056776bb92e9e163a17790c`.  Mechanical re-cut (`git am`): r344 amends block 15 only (`ggml/src/ggml-cuda/moe-expert-cache.cu`, the pinned-transport WARN), not this artifact's files, so its own diff is unchanged and the sha256 moved only with the exported commit id.  `validate-set.sh` check 8 re-verifies all three trees on every run; the **r329-tree port verification below is still the numbers of record** (the artifact's own code did not change).
* **r342 re-cut verification (superseded by r344)**: applies strictly at the r342 default tree `e4060a04c864a50c10c72431408cc898d7d275f3` (sha256 `1633424aa8022453858a77ff4427e45601823a4fbccbef06f992a2d1816bb2f5`), producing tree `abbac6fd66db0222e10cc9f1b76c5bc04d1e251b`; with the other optional artifact on top, the cumulative tree is `8b3b1301288f893ae2d1cbf84d02ecaa6a717c01`.  Mechanical re-cut (`git am`, no `-3` needed): r342 amends block 02 (`common/speculative.cpp` plus its new `tests/test-spec-type-exclusion.cpp`) and block 12 (`server-slot-sched.cpp` gains `<sys/mman.h>`, `server-task.cpp` loses it), none of them this artifact's files, so its own diff is unchanged and the sha256 moved only with the exported commit id.  The consumer path `apply-all.sh --include-optional-all` reproduced that cumulative tree on a fresh `919794500` checkout, and `validate-set.sh` check 8 re-verifies all three trees on every run; the **r329-tree port verification below is still the numbers of record** (the artifact's own code did not change).
* **r339 re-cut verification**: applies strictly at the r339 default tree `447ce143eb9d565fab78f81b780143d832af4baf` (sha256 `ba102b0d58ff446a5e3c4b915f26f6a16e5a3bd21bfde4826d0b0f937b31a962`), producing tree `868cedb45ed43af4a53f85409f9020b321f0fd50`; with the other optional artifact on top, the cumulative tree is `1c2af36770bde0b2b777eb0b71bc7ed90331c079`.  Mechanical re-cut: r339 amends block 11 (`hc-mix.cu` only, the PR #344 band kernels), not this artifact's files, so its own diff is unchanged.  `validate-set.sh` check 8 verifies all three trees on every run; the **r329-tree port verification below is still the numbers of record** (the artifact's own code did not change).
* **r336 re-cut verification**: applies strictly at the r336 default tree `213764a7790eabdc896474d5cb7806ae15b488e8` (sha256 `cbb2e258de2005aa1cf1ef4ef6a8a2420e1e233c24d216c528414fdbcc139b76`), producing tree `4c49d68b73d1be69fc72712a5a96ce94a65ff4e5`; with the other optional artifact on top, the cumulative tree is `2ccef3bc42c5167f87b03672d4ffb21cb9c4cc74`.  Mechanical re-cut: r336 amends block 06 only (`mmb.cu` plus one comment in `ggml-cuda.cu`), neither of them this artifact's files, so its own diff is unchanged and the hunk r329 re-anchored for the ext batch API still sits on the same context.  `validate-set.sh` check 8 verifies all three trees on every run; the **r329-tree port verification below is still the numbers of record** (the gate was not re-run on r336; the artifact's own code did not change).
* **r331 re-cut verification**: applies strictly at the r331 default tree `b0096a273caca67d0d17e07252eebb8b1cd8ad2c` (sha256 `3851a677325afd7f0b59ddbcb143407014f12b9a8e23e602d51b524056a9b3c2`), producing tree `b17097cb354d0da855b9f69424755ff4f8abbfb9`; with the other optional artifact on top, the cumulative tree is `5d50ae4666aeba7688279d87135d2e77e92674be`.  Mechanical re-cut (`git am`, no `-3` needed): the r331 default tree differs from r329 only in block 00's restored `ggml-alloc.c` and block 10's GB10 constant + `GGML_CUDA_DISABLE_ROPE_SET_ROWS` switch, none of them this artifact's files -- so the hunk r329 re-anchored for the ext batch API still sits on the same context.  `validate-set.sh` check 8 verifies all three trees on every run; the **r329-tree port verification below is still the numbers of record** (the gate was not re-run on r331; the artifact's own code did not change).
* **r329-tree port verification**: the artifact is not merely *applied* on r329, it is
  **exercised** there.  Built on one optional-applied tree (r329 chain tip `f8df8a484`, `build-opt`), its own gate
  `scripts/gate-mixed-kv.sh` reads **14/14 PASS**: `test-backend-ops -o FLASH_ATTN_EXT` **7453/7453** in the
  default, `GGML_CUDA_FA_KV_MIXED=0` and `GGML_CUDA_FA_KV_NATIVE=0` arms (the same case count as r328), width
  purity W=1..8 with `maxdiff 0` for q8_0/q8_0 and all three pairs at the 3-device `-sm tensor` split, a 32-token
  greedy decode per pair, **and both refusal arms** -- Ling-3.0-tiny (heads not 256-wide) and
  Qwen3.8-Flash-Next GSQ-RCO-IQ3_XXS (QSA), each still refused with the "models require the same K and V cache
  types" text.  The refusal arms are new coverage: no earlier run on this box exercised them (r328's "12/12"
  predates the r330 gate fix that defaults the two models, FAILs on a missing one and counts a skip).
  `check-gpu-faults.sh` clean.  This is also the first run of the artifact's `tests/test-logits-width-probe.cpp`
  hunk since r329 migrated that TU to the ext batch API -- the re-anchored hunk reproduces the width-purity verdict.
* **r329 re-cut verification**: applies strictly at the r329 default tree `63195b0ceb8dd9dea206a6a92b9bcd4a52e494e6` (sha256 `b4a5b11f4e09ef6fcf601bff06a21755a5106cc7ebcf75ce350d9c1b5fd74f63`), producing tree `7b9702682a3bb9f3cad22ee6887d10b9c1b6ef7e`; with the other optional artifact on top, the cumulative tree is `d8deaa13e8f5dd3ea0db0edb31050c33cdf1317c`.  **This one touches an amended file**: the artifact patches `tests/test-logits-width-probe.cpp` for its mixed-pair probe arms, and r329 migrated that TU to the ext batch API, so the hunk was re-anchored -- it still applies **strictly** (`git am`, not `-3`) and the artifact's own mechanisms are unchanged.  `validate-set.sh` check 8 verifies all three trees on every run; the gate is `scripts/gate-mixed-kv.sh` on the optional-applied build.
* **r327 re-cut verification**: applies strictly at the r327 default tree `4792f98b82a4c6433bf11c629fdf01c21a143ce9` (sha256
  `9dc88d433b8949fd0c5646e314a9276f997931a2c2bce60204efef9e960cd7c8`), producing tree `4a6da1ba3d5799e6983116fb22ff3be7869ef31e`; with the other optional artifact on top, the cumulative tree is
  `8c1e74631c653862c3f2da5968042ec0cbba99f0`.  r327 amends **block 10** with one packed FA KV-group bitmap per graph evaluation
  (`GGML_CUDA_FA_KQ_BLOCKS_REUSE`, opt-in; `common.cuh`, `fattn-common.cuh`, `fattn.cu`, `fattn.cuh`,
  `ggml-cuda.cu`, PR #337).  This artifact's `fattn.cu` hunk anchors at the end of the file, after the
  inserted block, so git moved it and nothing was reconciled: the artifact's own diff is byte-identical
  (its sha256 moved only because the export's commit id and offsets did).  **Corrects a records gap:**
  the r324 entry below still names the r324 sha256, but r325 (block 09) and r326 (block 10) both re-cut
  this artifact -- the value quoted here is the current one.  `validate-set.sh` check 8 verifies all
  three trees on every run.
* **r324 re-cut verification**: applies strictly at the r324 default tree `d3babb65a68b83a2669933c902d5d981933d807e`
  (sha256 `980b15e310adfbf46107eb7e57a3288e72ab7d2f89db3ebe603d6ff2e81d2e27`), producing tree `eef3589ce93c3c63f8c8bd4d59147d581d5444dc`; with the other optional artifact on top, the cumulative tree is
  `ab8eb507387c468712fb2142d7e2481a529a1516`.  r324 amends **block 10** (the MoE weighted reduction: no fma contraction, one knob, and the
  reduction fold ahead of the MUL-only down fold, PR #335), a file this artifact does not touch, so the
  artifact's diff is byte-identical to the r323 cut and every number recorded here stands.
* **r320 re-cut verification**: applies strictly at the r320 default tree
  `3334a4eb31124213805ae5a0a019f6aaf86d5d7b` (sha256
  `0b60c08e256bef1c81bb9e37e1e63c328f2f67c466f3009cf0837f6f06db8694`), producing tree
  `595d4bbf37c131f5a72a8f3d583abcff66ff1393`; with the other optional artifact on top, the cumulative tree is
  `b61726912339d2f2e0a9abb646190f38690aec52`.  r320 amends **block 10** (`ggml/src/ggml-cuda/gdn-conv.cu`: the
  conv + q/k norm fold's overlap test follows a deferred conv-state gather, PR #316), a file this artifact owns
  no hunk of, so the re-cut moved only the exported commit id and the context offsets.
  `validate-set.sh` check 8 verifies all three trees on every run.
* **r319 re-cut verification**: applies strictly at the r319 default tree
  `9f53a85322eb8c0327c350fca89fe5af76a30806` (sha256
  `3e0006670f55d625acc7539d690ba80543d8114ffdc440e29904fde5690f0079`), producing tree `9cb63478129bb63aa3c1529ee890610bceecb63d`; with the other
  optional artifact on top, the cumulative tree is `bccfacc44cf28ea3a86917c1f5bc6572eba70722`.  r319 amends **block 05**
  (`fattn-common.cuh`: the decode/verify KV split is a run constant, issue #330) and **block 10**
  (`tests/test-logits-width-probe.cpp`: its 256-cell-boundary arm), and this artifact's hunk of that probe file
  (`KVV=` / `kv_from_env("KVV", …)`) had to be reconciled onto the refactored probe: the resolved hunk is still the
  three-line `KVV` change and the artifact's own mechanisms are untouched.  `validate-set.sh` check 8 verifies all
  three trees on every run.
* **r318 re-cut verification**: applies strictly at the r318 default tree
  `d586e2a5fdfda303ea8363dfac20ca72784bf90a` (sha256
  `d347cb7248e62998d77be649eca6fc6b05c2a45f69b57b22a8c1529093606807`), producing tree `9a884993b61dbacebac025fa772ff1c1764088b7`; with the other
  optional artifact on top, the cumulative tree is `820b327d2310a3d0f105d66de0e9767199bed7ff`.  r318 amends **block 10**
  (`ggml-cuda-try-fuse.cu`: the Q8_1 MUL fusion now counts readers through views, issue #331), a file this
  artifact owns no hunk of, so only the exported commit id moved and `validate-set.sh` check 8 verifies all
  three trees on every run.
* **r317 re-cut verification**: applies strictly at the r317 default tree
  `7d6b3f11062aa16922f6680af0c336973f847d1b`, producing tree `818626942ed29d2d691ee1da8096e713a2d750c8`; cumulative with the other
  optional artifact, numeric order, is `8ebf851d99874fc9992a212c775160ec16f4ee6f`.  Recorded here for the
  first time: r317 re-cut both artifacts (blocks 09/10 amendments) but wrote no bullet, so this file still
  claimed the r316 cut for one release.
* **r316 re-cut verification**: applies strictly at the r316 default tree
  `4119a6f862cff0f3b8840be51426e1a3028d8a71` (sha256
  `caee1ff2b7a4799ba0f2de9259b71959053be943c695bf57c9c7a96b9fb3d152`), producing tree `003b6e09395c770fb5902e273ae9bad4f55fdf76`; with `0100` on top, the cumulative
  tree is `3447592e07c2a260e25b0c17e1e9ecb3bf5f6b02`.  Block 05's r316 amendment rewrites the *band split helper*
  in `fattn-rdna.cuh` (the tile-kernel `type_V` rows this artifact adds are untouched), so its **patch-id is
  unchanged** from the r315 cut and `validate-set.sh` check 8 verifies all three trees on every run.
* **r315 re-cut verification**: applies strictly at the r315 default tree
  `ff3c4d85732d9dda27a6a4914c728afb541d7ae6` and produces `dd400b9d74bf5d48cb8c96e2e2281e0cffe485e6`; cumulative with the other
  optional artifact, numeric order, is `7aec397b249a6f968e1cc425d63d89fbf8fad291`.  **The patch file moved**
  (sha256 `85bdd776ed5d2e77e74bc978563f7706376bb222cb29395934b2b6b94c74fe08`): block 05's r315 amendment adds the 256-dim work gate next to the `kv_quant` line this artifact edits, so the
  exported commit id, the blob ids and the hunk offsets moved while the produced diff is otherwise unchanged.  `validate-set.sh`
  check 8 verifies all three trees on every run.
* **r314 re-cut verification**: applies strictly at the r314 default tree
  `623e5a13f376e45f01fdecc6929c6dd5de0ab1d5` and produces `b3cd09f79fcd7e5a6390f9225071e26c62a9e565`; cumulative with the other
  optional artifact, numeric order, is `4ea663b57d2d150d7452657ec526c84241e4c1a9`.  **The patch file moved**
  (sha256 `03fee67ffcc3c8ea6b23de1a7b53c23b5279a124c84077fee187bcc043e882a5`): block 05's r314 amendment adds
  the 128-dim band predicate next to the `kv_quant` line this artifact edits, so the exported commit id, the
  blob ids and the hunk offsets moved while the produced diff is otherwise unchanged (24 changed header lines,
  three `index` and three `@@`).  `validate-set.sh` check 8 verifies all three trees on every run.
* **r313 re-cut verification**: applies strictly at the r313 default tree
  `a9b88bab56ceb20a820044deda4e86504d47fe5b` and produces `f46c3778ae0c9a87692844edea2dc88d61d3b4bb`; cumulative with the other
  optional artifact, numeric order, is `06013692f6ad9a28fc69ba7da7868b3b55420e80`.  **The patch file moved**
  (sha256 `03fee67ffcc3c8ea6b23de1a7b53c23b5279a124c84077fee187bcc043e882a5`): block 11's r313 amendment (the Q8_0 hc mixer) rewrites `ggml/src/ggml-cuda/hc-mix.cu`,
  `common.cuh`, `ggml-cuda.cu`, `ggml/src/ggml-cpu/ops.cpp` and `src/models/qwen4exp.cpp`, which this artifact
  edits nothing of, so only the exported commit id and the hunk offsets moved -- the produced diff is otherwise
  unchanged.  `validate-set.sh` check 8 verifies all three trees on every run.
* **r311 re-cut verification**: applies strictly at the r311 default tree
  `4a3db2c29d294987b95206fd663bc345114df455` and produces `7ed22548c609149d3e306fbb384a7d5183ecf021`; cumulative with the other
  optional artifact, numeric order, is `5fa077f78da0c50265febcfaf6351484475b3973`.  **The patch file moved**
  (sha256 `7648a7e5772b373da0ce0ad4135634588ff32b7cfc952abda5f67ebd75cb03a6`): block 05's r311 amendment rewrites `src/llama-context.cpp`, which this artifact edits
  nothing of, so only the exported commit id and the hunk offsets moved -- the produced diff is otherwise
  unchanged.  `validate-set.sh` check 8 verifies all three trees on every run.
* **r307 re-cut verification**: applies strictly at the r307 default tree
  `f91aa81202fd32d060f9afb0f9c54824116758b9` and produces `38edbd0eba73bd96303c5ce8824f4b0096658e01`; cumulative with the other
  optional artifact, numeric order, is `db5d26d45d5c8258b686151e3e42b63e139c301d`.  The patch file is
  **unchanged** (same sha256) -- r307's block-10 amendment touches the host-expert cache's take-over promises, which
  this artifact owns no hunk of, so only the produced tree moved with the default tree.  `validate-set.sh` check 8
  verifies all three trees on every run.
* **r306 re-cut verification**: applies strictly at the r306 default tree
  `f12b1a0c8ee6c24b77467f93550322e74762aef0` and produces `cef109647023afdb32ef4570edb0aa752cb0c09f`; cumulative with the other optional artifact, numeric order, is `445ace2475eb41c0ae543242efcee636513898ac`.
  The patch file moved (sha256 `b5b223baa8d8b8ed5f45aebd885702c783c0193f547d3db1ccfe31e256d32e34`) because the exported commit id moved -- block 16's r306 amendment rewrites
  the commit this artifact is cut on top of -- and **only the `From <sha>` line changed**.  `validate-set.sh`
  check 8 verifies all three trees on every run.
* **r300 re-cut verification**: applies strictly at the r300 default tree
  `4baf1b67ae591e6661a1e3c5365457a747b688ab` and produces `03ec82a1dd5a97d6ac6e266397897aa0c58debcb`; cumulative with the other optional artifact,
  numeric order, is `dc9a8815bd56be9a2e9cae48f7b19d26e7da922a`.  **The patch file is unchanged** (sha256 `b64c825acfe2e0736d18b75ffd5b047ae670aa6ea3e5ec282aee4eb90e22fff2`,
  byte-identical to the r299 cut): the artifact does not touch `tools/server/server-context.cpp`, which is the
  only file block 12's r300 amendment changes, so nothing had to be reconciled -- only the produced tree moved
  with the base.  `validate-set.sh` check 8 verifies all three trees on every run.
* **r299 re-cut verification**: applies strictly at the r299 default tree
  `3da54a4c10d7350eddc5c0d8eae384086a306b0f` and produces `9068f9c8aa15a50544d1ae20bb1ed5dce16400ca`; cumulative with
  the other optional artifact, numeric order, is `3eeb8f6f1dea6d7d550980afde5072049b5ac665`.  The default tree moved by
  block 12's r299 amendment, outside this artifact's mechanisms.
* **r295 re-cut verification**: applies strictly at the r295 default tree
  `bdfd4a182dc9bdf9a7b6a46a0f206622f37b5e34` and produces `5143475fc21ee964717497dd5f0eb4c4e8a48ac8`; cumulative with the
  other optional artifact, numeric order, is `af4c85cfedb7eea6a1eb3a71eb0448a40e03aea3`.  The default tree moved by blocks
  12/14/15's r295 amendments, outside this artifact's mechanisms.
* cut against the **r288 default delivery tree** `79d18f41b9ab9b235d35fd3a5034858eddd94844` (official blocks
  `0000`-`0015` plus the temporary `0300`; that is the r287 release tree with block 17 removed)
* produces tree `89b2555296146290f556f1cf017ed6ee124dfce6` when applied alone on that tree — byte-identical
  to the r287 release tree, which is the proof that moving the feature out of the default set did not change
  it (r288 invariant 2)
* cumulative with `0100` (`0100` first — numeric order) the pair produces
  `d85868cdd23447b4d7fa0f9b9f5f7bb5fa7363cf`; the two artifacts do not conflict
* **r290 re-cut**: applies strictly at the r290 default tree
  `4f0770d7538b6e633ede9271bebdc5f83340a3c9` and produces
  `097c51af763fc338ad0d33cf7f0a853be2aa4b17`; cumulative with `0100` is
  `00f2150fad1ad44c2d40c1456c708ea4c7103390`.  The produced tree is no longer the r287 release tree's
  bytes — expected, since the r290 default tree moved (block 07's opt-in WMMA verify family) while this
  artifact's own diff is unchanged.
* **r293 re-cut verification**: applies strictly at the r293 default tree
  `92e77acfae0700b68439d69923fcb79d6fbe3a54` and produces `fafeec707a0e6c128ee6026001088b85b595272c`; cumulative with the other optional
  artifact, numeric order, is `795b1b0be4d56c75b6bb9707c46d207c0b5bb452`.  The patch file is unchanged (sha256 above) and the default tree
  moved by block 02's MTP h-rows default (r293, issue #318), outside this artifact's mechanisms.

* **r291 re-cut**: applies strictly at the r291 default tree
  `8423b2b5eac33f97ad530229b8c35240aa64fa08` and produces
  `02f8e9d0b9c0077e795c71a2e32b2ae890b41ab1`; cumulative with `0100` (numeric order) is
  `310386642121ffd22eb74268a6446b31433aada0`.  The default tree moved by block 12's r291 amendment
  (sequence parallelism), not by anything this artifact owns.
* **its own gate is `scripts/gate-mixed-kv.sh`**, run on the **optional-applied build**; it is **not** a
  default release gate any more, and the delivery's own gates do not cover a mixed pair.  Since r330 the two
  refusal arms are defaulted (not opt-in) and counted, so the gate cannot report a complete pass with an arm
  it never ran.

## What it is

The delivery's context gate refuses every `type_k != type_v` pair by default, because a mixed pair misses the
native decode band and is staged through the whole-cache F16 scratch (1.7-3.6x slower, never smaller, when it
was first refused on 2026-09-11).  The artifact gives the tile kernel a second template parameter for V
(`type_V`, defaulting to `type_KV`) and instantiates it for **head 256 only**: K `q8_0` with V `q4_0` or `q5_1`
(r443 retired `q5_0` as a K/V type, so it has no mixed arm either)
or `q5_1`.  The tile dispatch's V type comes from `ggml_cuda_fattn_tile_type_V()`, the same function the
F16-scratch allocator asks, so the instantiation, the launcher and the allocator cannot disagree — the
contract the three earlier drifts broke (the missing q4_0 arm, the mixed-K/V NaNs, the missing RDNA2 bf16
scratch).  `ggml_cuda_fattn_kv_mixed_native()` names the pairs, the RDNA4 band predicate accepts them, and
`llama_init_from_model` accepts them on a model whose attention layers are all 256-wide and that does not use
QSA (qwen4exp is refused; `GGML_OP_FLASH_ATTN_QSA` asserts `K->type == V->type`).  Every other head size and
pair keeps the same-type rule, and the error text names the one mixed form.

**Where the code lives (r508).**  Since the S1 FA policy/TU split the predicates this artifact arms --
`ggml_cuda_fattn_kv_mixed_native()`, `ggml_cuda_fattn_tile_kv_mixed_compiled()`,
`ggml_cuda_fattn_tile_kv_mixed_ok()`, `ggml_cuda_fattn_tile_type_V()` and the `tile_type` / band arms -- live in
`ggml-cuda/fattn-rdna-policy.cu` (bodies) and `ggml-cuda/fattn-rdna-policy.cuh` (declarations), NOT in
`fattn-rdna.cuh`, which is now the kernel-shape half only.  That is deliberate and it is the artifact's own
benefit: its tuning knob becomes a one-object edit.  `ggml_cuda_fattn_tile_kv_mixed_ok()` and
`ggml_cuda_fattn_tile_type_V()` are exported (one definition, one declaration), because `fattn-tile.cu` and
`fattn.cu` call them from their own translation units.

**Knob.**  `GGML_CUDA_FA_KV_MIXED=0` (kill-switch, default on): the mixed pair takes the staged F16 path (the
pre-promotion behaviour); the context gate still accepts the pair.  A same-type cache does not reach the new
code at all.  The three mixed instances are always compiled, so a build cannot accept a pair it did not
compile (the context gate cannot see the backend's build flags; making them conditional would need a backend
query).  `ENVIRONMENT.md` §8 is the catalogue entry.

## Which layouts it reaches — and which it cannot

It is a **cache-type** feature, so it is orthogonal to the device count: it works on one GPU, `-sm layer` and
`-sm tensor`, on gfx1201 / gfx1100 / gfx1151 (all three were gated).

| layout | result |
|---|---|
| Qwen3.5 / 3.6 / 3.8 hybrids (dense and MoE) whose attention layers are all 256-wide | **engages** — the pair is accepted and read natively |
| any model with a different head width (e.g. 128-wide attention) | **refused** by the context gate, same error text as before |
| a qwen4exp model (QSA sparse attention) | **refused** — its QSA op asserts `K->type == V->type` |
| any other mixed pair (e.g. K q6_0 with V q5_1) | **refused** |

## What it measures here (r287 gate ladder, 3 x R9700 gfx1201 unless noted)

* `test-backend-ops -o FLASH_ATTN_EXT` **7021/7021** on gfx1201, gfx1100 and gfx1151, in the default (native
  read), `GGML_CUDA_FA_KV_MIXED=0` and `GGML_CUDA_FA_KV_NATIVE=0` settings.
* W=1..8 width purity **maxdiff 0** for q8_0/q8_0 and all three pairs, on 1 GPU, `-sm layer` and `-sm tensor`.
* plain == draft-mtp at n_max 1/3/7 on all three arches.
* At `-c 131072`, 27B Q4_K_M, 3-GPU `-sm tensor`: KV **4352 MiB** (q8_0/q8_0) → **3712 / 3584 / 3328**
  (q5_1 / q5_0 / q4_0), the same compute buffers and `graph splits = 2`; decode at 32768 cells is 0.3-3.2 %
  below q8_0/q8_0, with mixed between the same-type neighbours (47.0 vs 51.6 / 46.0 t/s at 3 GPUs,
  q8_0/q5_1).  The staged kill-switch arm is 12 % behind the native read at 32768 cells and 25 % at 100000.
* Quality (27B, 3-GPU tensor, WikiText-2, 8 x 4096): mean KLD against an f16 base 0.0071 (q8_0/q8_0), 0.0079
  (q8_0/q5_1), 0.0082 (q8_0/q5_0), 0.0074 (q8_0/q4_0) — the mixed pair is within ~11 % of the same-type
  q8_0/q8_0 cost.

The trade is why it is an opt-in artifact: it buys a smaller KV cache (up to ~1 GiB at 131072 cells on 27B) at
a few percent of decode, which is worth it when the cache is what does not fit and is a small loss when it
does.  The default set stays at 16 official blocks plus the temporary `0300`.

## Not covered

Head sizes other than 256 (still refused), other mixed pairs (still refused), and quality at depth (the KLD
run is 4096-token chunks).  The artifact is not covered by the delivery's release gates; `scripts/gate-mixed-kv.sh`
on an optional-applied build is the gate.

## History

* PR #312 (@mjohanning99) — the submission, the review and the original measurements are in
  `../../archive/work/mixed-kv/` (revision 2 added the QSA refusal and the one-V-type-function change).
* r287 — promoted into the delivery as **block 17**, after the gate ladder.
* r288 — the block-number re-org moved it out of the default set as **optional block `0101`**.  The moved
  block's bytes are unchanged: applying this patch on the default tree reproduces the r287 release tree
  exactly (`89b25552…`).
