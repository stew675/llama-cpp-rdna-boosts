#!/usr/bin/env python3
import csv, collections, os, sys

# Ordered patterns: first match wins.
RULES = [
    ('attention_fa_mask', ['flash_attn_ext_f16', 'flash_attn_tile', 'flash_attn_mask_to_KV_blocks',
                           'flash_attn_combine_results', 'flash_attn_stream_k',
                           'top_k_mask_kernel', 'dequantize_block_q8_0_f16']),
    ('indexer_score', ['lightning_indexer']),
    ('indexer_topk', ['top_k_radix']),
    ('kv_rotation_store', ['fwht_cuda', 'k_set_rows_q8_0']),
    ('host_expert_staging_kernels', ['moe_cache_gather_kernel', 'moe_cache_stage_kernel', 'moe_cache_heat_kernel']),
    ('routed_experts_and_moe_ffn', ['mul_mat_q', 'mul_mat_vec_q_moe', 'moe_weighted_reduction',
                                     'quantize_mmq_q8_1', 'softcap_f32', 'op_relu_sqr',
                                     'mm_ids_helper', 'ffn_act', 'topk_moe']),
    ('gdp_recurrent_ops', ['gdn_', 'gated_delta', 'nc_gdn', 'pad_f32', 'concat_cont',
                           'unary_gated_op_kernel', 'add_softplus_mul_bcast', 'norm_f32',
                           'op_sigmoid']),
    ('dense_matmul_and_other', ['Cijk_', 'mmb_', 'mul_mat_tiny_k', 'mul_mat_vec_f',
                                'mul_mat_vec_q', 'rms_norm', 'hc_write', 'convert_unary',
                                'cpy_scalar', 'k_bin_bcast', 'fill_kernel',
                                '__amd_rocclr_copyBuffer', 'fillBufferUnAligned',
                                'ggml_cuda_ain_batch', 'scale_f32', 'quantize_q8_1',
                                'k_get_rows', 'ggml_cuda_op_', 'top_k']),
]

def classify(name):
    for cat, pats in RULES:
        for p in pats:
            if p in name:
                return cat
    return 'uncategorized'

def analyse(path):
    agg = collections.defaultdict(lambda: [0, 0.0])
    total = 0.0
    n = 0
    with open(path) as f:
        for row in csv.DictReader(f):
            dur = (int(row['End_Timestamp']) - int(row['Start_Timestamp'])) / 1e6
            name = row['Kernel_Name']
            c = classify(name)
            agg[c][0] += 1
            agg[c][1] += dur
            agg[name][0] += 1
            agg[name][1] += dur
            total += dur
            n += 1
    return agg, total, n

if __name__ == '__main__':
    root = os.path.expanduser('~/.cache/rdna-boosts/nemochonk-prefill/profiles')
    for depth in sys.argv[1:] or ['8k', '32k', '131k']:
        p = os.path.join(root, depth, 'trace_kernel_trace.csv')
        agg, total, n = analyse(p)
        print(f'\n=== {depth}: {n} dispatches, total kernel {total:.2f} ms ===')
        cats = [(k, v) for k, v in agg.items() if not k.startswith(' ') and k in [r[0] for r in RULES] + ['uncategorized']]
        for k, (cnt, ms) in sorted(cats, key=lambda kv: -kv[1][1]):
            print(f'{k:32s} {ms:9.2f} ms {100*ms/total:5.1f}% n={cnt:6d}')
        top = sorted(((k, v) for k, v in agg.items() if k not in [r[0] for r in RULES] + ['uncategorized']), key=lambda kv: -kv[1][1])[:20]
        print('top kernels:')
        for name, (cnt, ms) in top:
            print(f'  {ms:9.2f} ms {100*ms/total:5.1f}% n={cnt:6d} {name[:140]}')
