# Draft reply for issue #494 (`@geekyjackson`, `--moe-cache-cpu-share` abort)

**Status: DRAFT, not posted.**  The maintainer's instruction (2026-12-13): post it **after the campaign is complete**,
without em dashes, explaining the policy and the compatibility direction.  Post with `gh issue comment 494 --body-file`.

**Check before posting:** the release number and the "lands in" wording, that the text has no em dashes or en dashes, and
that the behaviour it describes is what shipped (the gate's arms are the evidence).

---

Thanks for the report and for the level of detail in it. The reproduction was accurate and it took us straight to the
cause. Short version: the two options you set belong to a different MoE cache than the one this patch set ships, and the
abort came from the two systems meeting in a configuration neither of them is tested for. As of the next release the
upstream options are routed to the cache this patch set actually ships, so your configuration works rather than aborting.

**The two caches.** This patch set predates upstream's MoE cache and ships its own, a device side expert arena selected by
`MOE_EXPERT_CACHE_MIB` (per device, on by default, sized from free VRAM when unset). That one is the tested and supported
engine here. Upstream's `llama_moe_cache`, the one `--moe-cache-mib` selects, is still compiled and present in the
binary, but with these patches applied it is dormant and is not a supported way to run. Running both at once was never a
validated mode, and it is now unreachable from the command line.

**Why your run aborted.** With `--moe-cache-cpu-share` above zero, upstream's engine builds a second routed operation per
layer whose routing ids carry -1 for every expert that its CPU arm does not own. Its kernels accept that. What went wrong
is that the two halves of the question "will this operation run on the GPU" were answered by different rules: with
`MOE_EXPERT_CACHE_MIB: 0` the delivery's host expert offload keeps that operation on the GPU at any batch width, while
the scheduler's used expert readback requires every id to be inside the expert table. -1 is not, so the process aborted
during the warmup decode. Both pieces were individually correct. They simply disagreed, and the only configuration that
hit the disagreement was yours.

**What changes for the upstream options.** Since people arrive here with upstream's command line in hand, the options are
now translated rather than rejected:

`--moe-cache-mib N` sizes this patch set's cache. You keep upstream's meaning of "one total for the whole GPU set": the
total is divided across the devices that hold expert weights, in proportion to the tensor split, and a warning tells you
that the option now sizes this delivery's cache. `--moe-cache-mib 0` means the cache is off, as it does upstream. The
minimum is 2048 MiB per device, so a total that would leave any device below that is refused, and the message
prints each device's share and the smallest total your own split can be run with. `MOE_EXPERT_CACHE_MIB` still
takes precedence per device, and if both are set you get a
warning that the environment overrode the command line.

`--moe-cache-cpu-share F` is accepted and ignored, with a warning. This patch set has no equivalent, because a miss is
filled or gathered onto the device rather than computed on the CPU. What it does have is a workload size cut: a routed
expert operation whose batch is below `GGML_OP_OFFLOAD_MIN_BATCH` rows (per device, default 32) runs on the CPU. The
warning points at that variable and prints its current value, which is the supported way to choose how much of the work
the CPU takes.

**For your box.** The configuration in your report becomes: drop `MOE_EXPERT_CACHE_MIB: 0` (unset means auto, sized from
free VRAM), keep `--moe-cache-mib` if you want an explicit size or set `MOE_EXPERT_CACHE_MIB` per device, and drop
`--moe-cache-cpu-share`. With the delivery's cache active your `--cpu-moe` and `--load-mode none` are exactly right, and
`-sm tensor` works, which upstream's engine refused outright.

**On the label.** `not-a-bug` was right about the configuration as documented, but the abort itself was ours, and it is
fixed by the direction above rather than by documenting a workaround. Relabelled accordingly.

Lands in the next release. Thanks again for the reproduction, and for the patience while the two engines were separated.

---

## Notes for us, not for the issue

* The policy sentence to keep aligned with `ENVIRONMENT.md` §1.2 and `patches/README.md` block `0017`: the delivery's
  engine is the supported one, upstream's is dormant from the command line and kept present for the C API and
  `tests/test-llama-archs.cpp`.
* Do not describe the crash as fixed by tolerance alone. It is fixed by dormancy plus the readback defence, and the
  defence is what protects an embedder through the C API.
* Numbers that may be worth linking if asked: `COEXISTENCE.md` §1 (the measured matrix) and `DIAGNOSIS.md` §4 (the
  mechanism). Neither is a public document, so summarise rather than link.
