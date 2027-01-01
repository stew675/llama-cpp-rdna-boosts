# Campaign patch manifest — session-06-stage5

| field | value |
|---|---|
| generated | 2027-01-01T17:52:59-06:00 |
| session | session-06-stage5 |
| delivery branch | wip/expert-bundles |
| delivery release.json | release `v20-2836c22f3-r731`, base `2836c22f3`, tree `0015cd45800e8d654cc7e7110953f2c743310b8f`, tip `7ce444991` |
| code base ref | `rdna-boosts` @ `7ce44499102149f4470cac840558e427b81264ee` (tree `0015cd45800e8d654cc7e7110953f2c743310b8f`) |
| code branch | `wip/expert-bundles` @ `5dbf49d8ceb594cbe88a1e6acb9f1862c359311b` (tree `1c4e644d2fa299d2b430681f1d5de730d5ec3f7d`) |
| campaign commits | 4 |
| net patch sha256 | `5cd30ace865760f354f8275ad23056c1db37efaa0d9c149a63fd1578142b7aab` |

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
 ggml/src/ggml-cuda/moe-expert-cache.cu | 2702 +++++++++++++++++++++++++++++---
 ggml/src/ggml-cuda/moe-expert-cache.h  |    7 +-
 4 files changed, 2566 insertions(+), 321 deletions(-)
```

## Patch checksums

```text
2f65430e6e8225802db2edd65f44cf12ff5882f63f75d90290c6664b0d05551e  ./0001-expert-bundles-Stage-2-conservative-sibling-bundle-r.patch
2f8fdf3120d18c2ee2cf880c944b6b5689fff56a592d54fc2ca85fd895af9b2d  ./0002-expert-bundles-Stage-3-runtime-host-tier-bundle-layo.patch
e6f72dc7da44960bb04251cdcc3f75d4d6ef8ad90e570e3ad37e49618d9430d5  ./0003-expert-bundles-Stage-4-paired-VRAM-arena-slots-and-s.patch
0ff68c5991b3a113afb76800fba5f8d5f605af3147727d84db1d3f8029bc82b6  ./0004-expert-bundles-Stage-5-row-aware-whole-expert-bundle.patch
5cd30ace865760f354f8275ad23056c1db37efaa0d9c149a63fd1578142b7aab  ./campaign-net.patch
```
