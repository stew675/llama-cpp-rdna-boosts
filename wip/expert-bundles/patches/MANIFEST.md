# Campaign patch manifest — session-04-stage3

| field | value |
|---|---|
| generated | 2027-01-01T15:26:31-06:00 |
| session | session-04-stage3 |
| delivery branch | wip/expert-bundles |
| delivery release.json | release `v20-2836c22f3-r726`, base `2836c22f3`, tree `8ac8d684755bd1f192c350e31b86b8ed9e7dd20c`, tip `d4d3a0e23` |
| code base ref | `rdna-boosts` @ `d4d3a0e231ba5a6e66ef4d2d0eada5a6000592de` (tree `8ac8d684755bd1f192c350e31b86b8ed9e7dd20c`) |
| code branch | `wip/expert-bundles` @ `87eb0e81c07f028e653f3aab52c76cf6cf568740` (tree `16973dd5237ef49f00b204a0198ed7e7ab201fe0`) |
| campaign commits | 2 |
| net patch sha256 | `f7d08bf5b4efc5e9a337a01a78946682687686b7f1819a131d349fa0aa730bbc` |

## Apply

On a checkout at the code base tree (`d4d3a0e231ba5a6e66ef4d2d0eada5a6000592de`), apply the series strictly:

```bash
git am /wip/expert-bundles/patches/000*.patch
# or apply the net diff: git apply /wip/expert-bundles/patches/campaign-net.patch
```

## Files

```text
 ggml/src/ggml-cuda/moe-expert-cache.cu | 999 +++++++++++++++++++++++++++++----
 ggml/src/ggml-cuda/moe-expert-cache.h  |   4 +
 2 files changed, 893 insertions(+), 110 deletions(-)
```

## Patch checksums

```text
e9ee9e74fd431573637b466e3641f5c47a6865c5f0d9b41dfefc2af778d7a29c  ./0001-expert-bundles-Stage-2-conservative-sibling-bundle-r.patch
b932f96103bdcc8a8e069b68197d23f6b218667b64cca5b0b4bb2b1a74fd0fdc  ./0002-expert-bundles-Stage-3-runtime-host-tier-bundle-layo.patch
f7d08bf5b4efc5e9a337a01a78946682687686b7f1819a131d349fa0aa730bbc  ./campaign-net.patch
```
