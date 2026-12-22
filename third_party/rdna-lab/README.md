# third_party/rdna-lab: the MIT notice for the ported ngram-v2 drafter and deep replay rollback

`LICENSE` in this directory is a **verbatim copy** of rdna-lab's own file, taken from
<https://github.com/MrLordCat/llama.cpp-rdna-lab> at commit **`f7013ff73dd56433bfb2b4ca000068efd8c9ce30`**
(2026-12-17).

| file | sha256 |
|---|---|
| `LICENSE` | `94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d` |

rdna-lab is a llama.cpp fork by Chris (@MrLordCat). Its license is upstream llama.cpp's MIT license ("Copyright
(c) 2023-2026 The ggml authors"), the same terms as the rest of the delivery, so nothing is relicensed. The copy is
here so the provenance of the ported code travels with it.

## What was ported (`archive/work/ngram-v2-replay-r593/`, contributor PR #576)

From rdna-lab `f7013ff7`, design and measurements in its `docs/research/experiments/D169_ngram_v2.md` (sections 8,
10, 13 and 14):

- `common/speculative.cpp` 1993-2336: the ngram-v2 drafter (exact suffix matcher, the equal-length agreement stop,
  re-anchoring);
- `common/common.cpp` 1577-1599: the n-gram replay depth request (`n_rs_seq_replay`, `LLAMA_NGRAM_V2_REPLAY`);
- `src/llama-context.cpp` 279-301: raising `n_rs_seq` for replay archs only;
- `src/llama-memory-recurrent.cpp` 872-1060: the live ranges of the replay rows in saved states;
- `src/llama-graph.cpp` 443-460: decode tokens and the replay graph.

The patches that carry this code have `Co-authored-by: Chris <141771825+MrLordCat@users.noreply.github.com>`.
