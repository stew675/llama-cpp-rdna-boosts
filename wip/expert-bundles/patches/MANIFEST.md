# Campaign patch manifest — session-03-stage2

| field | value |
|---|---|
| generated | 2027-01-01T14:03:17-06:00 |
| session | session-03-stage2 |
| delivery branch | wip/expert-bundles |
| delivery release.json | release `v20-2836c22f3-r726`, base `2836c22f3`, tree `8ac8d684755bd1f192c350e31b86b8ed9e7dd20c`, tip `d4d3a0e23` |
| code base ref | `rdna-boosts` @ `d4d3a0e231ba5a6e66ef4d2d0eada5a6000592de` (tree `8ac8d684755bd1f192c350e31b86b8ed9e7dd20c`) |
| code branch | `wip/expert-bundles` @ `d01ed3e0d2923a1a9fa4a47cd1fdc2ddbc8dd4f6` (tree `421aa5c2ba8f63ee18f5061526207bb96f15c770`) |
| campaign commits | 1 |
| net patch sha256 | `ab624c6890978174a39ccf70dec9bf59e8e5a696bbefb6aeed1ecb6e293e2123` |

## Apply

On a checkout at the code base tree (`d4d3a0e231ba5a6e66ef4d2d0eada5a6000592de`), apply the series strictly:

```bash
git am /wip/expert-bundles/patches/000*.patch
# or apply the net diff: git apply /wip/expert-bundles/patches/campaign-net.patch
```

## Files

```text
 ggml/src/ggml-cuda/moe-expert-cache.cu | 413 ++++++++++++++++++++++++++++++++-
 ggml/src/ggml-cuda/moe-expert-cache.h  |   4 +
 2 files changed, 413 insertions(+), 4 deletions(-)
```

## Patch checksums

```text
1ab6fd3812530327a4d945cca0415bc687d46eddec2d38c670e1bdc32e4e8cb1  ./0001-expert-bundles-Stage-2-conservative-sibling-bundle-r.patch
ab624c6890978174a39ccf70dec9bf59e8e5a696bbefb6aeed1ecb6e293e2123  ./campaign-net.patch
```
