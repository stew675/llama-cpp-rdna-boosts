# Campaign patch manifest — session-05-stage4

| field | value |
|---|---|
| generated | 2027-01-01T17:14:27-06:00 |
| session | session-05-stage4 |
| delivery branch | wip/expert-bundles |
| delivery release.json | release `v20-2836c22f3-r726`, base `2836c22f3`, tree `8ac8d684755bd1f192c350e31b86b8ed9e7dd20c`, tip `d4d3a0e23` |
| code base ref | `rdna-boosts` @ `d4d3a0e231ba5a6e66ef4d2d0eada5a6000592de` (tree `8ac8d684755bd1f192c350e31b86b8ed9e7dd20c`) |
| code branch | `wip/expert-bundles` @ `2ed1a4339c7eef3d6603964957659e9c8ac78d1a` (tree `33e9e865e33f3bf1716ff45449f565242a308c99`) |
| campaign commits | 3 |
| net patch sha256 | `35eb9ace4b627d08259b2254100ee018e78fac6806450308430c25f098392494` |

## Apply

On a checkout at the code base tree (`d4d3a0e231ba5a6e66ef4d2d0eada5a6000592de`), apply the series strictly:

```bash
git am /wip/expert-bundles/patches/000*.patch
# or apply the net diff: git apply /wip/expert-bundles/patches/campaign-net.patch
```

## Files

```text
 ggml/src/ggml-cuda/mm.cu               |    9 +-
 ggml/src/ggml-cuda/mmb.cu              |  169 +--
 ggml/src/ggml-cuda/moe-expert-cache.cu | 2156 ++++++++++++++++++++++++++++----
 ggml/src/ggml-cuda/moe-expert-cache.h  |    7 +-
 4 files changed, 2050 insertions(+), 291 deletions(-)
```

## Patch checksums

```text
af2be11d36919ec9b6627949d0dd3cf9cd97592679160051452d787d3aa820cc  ./0001-expert-bundles-Stage-2-conservative-sibling-bundle-r.patch
b8b214de034aea31b5c8361a939df82a2b3197f5561dc70a9d8fe1cadb47ea5d  ./0002-expert-bundles-Stage-3-runtime-host-tier-bundle-layo.patch
9c78b995a3b76dcb3f0d6f4eedb37bf2bb04ed8e7db55f0e2b7c3d167475e71f  ./0003-expert-bundles-Stage-4-paired-VRAM-arena-slots-and-s.patch
35eb9ace4b627d08259b2254100ee018e78fac6806450308430c25f098392494  ./campaign-net.patch
```
