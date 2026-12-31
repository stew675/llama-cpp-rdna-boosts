# temporary check build (never committed): run the old loop after the bitmap path and compare; compare seq_rm with a scan
f='src/llama-kv-cache.cpp'; s=open(f).read()
a='''                    }
                }
                continue;
            }

            for (uint32_t jj = 0; jj < n_kv; ++jj) {
                // column of the mask
'''
assert s.count(a)==1
s=s.replace(a,'''                    }
                }
                static uint64_t n_chk = 0, n_near = 0;
                size_t near_old = 0;
                for (int64_t j = 0; j < n_kv; ++j) {
                    bool keep = !cells.is_empty(j) && cells.seq_has(j, seq_id);
                    if (keep && cells.pos_get(j) + (int32_t) (n_swa + 32) >= seq_pos_min[seq_id]) { near_old++; }
                    if (keep && causal && cells.pos_get(j) > p1) { keep = false; }
                    if (row[j] != (keep ? mask_keep : mask_drop)) { GGML_ABORT("KVCHK mask differs at cell %d", (int) j); }
                }
                if (near_old != idxs.size()) { GGML_ABORT("KVCHK near %zu %zu", near_old, idxs.size()); }
                n_near += near_old;
                if (++n_chk % 500 == 0) { fprintf(stderr, "KVCHK mask ok %llu near %llu n_kv %d\\n", (unsigned long long) n_chk, (unsigned long long) n_near, (int) n_kv); }
                continue;
            }

            for (uint32_t jj = 0; jj < n_kv; ++jj) {
                // column of the mask
''')
open(f,'w').write(s)
f='src/llama-kv-park.cpp'; s=open(f).read()
a='    return cells.seq_rm(seq_id, p0, p1, below_park ? park_bound() : cells.size());\n'
assert s.count(a)==1
s=s.replace(a,'''    const uint32_t e_ = below_park ? cells.used_max_p1_below(park_bound()) : cells.used_max_p1();
    std::vector<uint32_t> hit_; uint32_t low_ = cells.size();
    for (uint32_t i = cells.used_min(); i < e_; ++i) {
        if (cells.pos_in(i, p0, p1) && cells.seq_has(i, seq_id)) { hit_.push_back(i); if (cells.seq_count(i) == 1 && low_ == cells.size()) { low_ = i; } }
    }
    const uint32_t before_ = cells.seq_n_cells(seq_id);
    const uint32_t r_ = cells.seq_rm(seq_id, p0, p1, below_park ? park_bound() : cells.size());
    if (r_ != low_ || before_ - cells.seq_n_cells(seq_id) != hit_.size()) { GGML_ABORT("KVCHK rm %u %u", r_, low_); }
    for (uint32_t i : hit_) { if (cells.seq_has(i, seq_id)) { GGML_ABORT("KVCHK rm cell %u left", i); } }
    static uint64_t n_ = 0, c_ = 0; c_ += hit_.size();
    if (++n_ % 500 == 0) { fprintf(stderr, "KVCHK rm ok %llu cells %llu parked %d\\n", (unsigned long long) n_, (unsigned long long) c_, (int) below_park); }
    return r_;
''')
open(f,'w').write(s)
