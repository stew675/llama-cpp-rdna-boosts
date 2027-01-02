# Campaign patch manifest — session-07-stage6

| field | value |
|---|---|
| generated | 2027-01-01T18:46:45-06:00 |
| session | session-07-stage6 |
| delivery branch | wip/expert-bundles |
| delivery release.json | release `v20-2836c22f3-r731`, base `2836c22f3`, tree `0015cd45800e8d654cc7e7110953f2c743310b8f`, tip `7ce444991` |
| code base ref | `rdna-boosts` @ `7ce44499102149f4470cac840558e427b81264ee` (tree `0015cd45800e8d654cc7e7110953f2c743310b8f`) |
| code branch | `wip/expert-bundles` @ `d4ea115b7985eebf14131bc4c739e0553cf8e5df` (tree `6e9e6740d129a60daf711012b29180dedae0a7d0`) |
| campaign commits | 5 |
| net patch sha256 | `9c2377716b6cffce0441bdf269b16fcbe01326dc942ba15671000b98ea77f167` |

## Apply

On a checkout at the code base tree (`7ce44499102149f4470cac840558e427b81264ee`), apply the series strictly:

```bash
git am /wip/expert-bundles/patches/000*.patch
# or apply the net diff: git apply /wip/expert-bundles/patches/campaign-net.patch
```

## Files

```text
 ggml/src/ggml-cuda/mm.cu               |    9 +-
 ggml/src/ggml-cuda/mmb.cu              |  169 +-
 ggml/src/ggml-cuda/moe-expert-cache.cu | 3777 +++++++++++++++++++++++++++++---
 ggml/src/ggml-cuda/moe-expert-cache.h  |    7 +-
 4 files changed, 3555 insertions(+), 407 deletions(-)
```

## Patch checksums

```text
95bbb9f1a59a4bad123774eb3fd17b8a9270c455811c5bf9f5b60f6e5dbaa7d2  ./0001-expert-bundles-Stage-2-conservative-sibling-bundle-r.patch
c929f81bd726da67f4b18d47430f4f0ac6dd553ca3591b54fafb946a142c5fde  ./0002-expert-bundles-Stage-3-runtime-host-tier-bundle-layo.patch
6f04203133d54611f439253041f827bc9890ce319c5d339545bef6f238404eba  ./0003-expert-bundles-Stage-4-paired-VRAM-arena-slots-and-s.patch
5ce2e03976404e0a14a3d55c6b9fe09531e70729651b49539a543973dab84990  ./0004-expert-bundles-Stage-5-row-aware-whole-expert-bundle.patch
8a271ab4e5e8109b4497e4138731ae3ea3196128474546d348a39c3b045269ea  ./0005-expert-bundles-Stage-6-opt-in-next-layer-routing-pre.patch
9c2377716b6cffce0441bdf269b16fcbe01326dc942ba15671000b98ea77f167  ./campaign-net.patch
```
