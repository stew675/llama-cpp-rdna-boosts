ggml_cuda_init: found 1 ROCm devices (Total VRAM: 24560 MiB) -- this library serves gfx1100:
  Device ROCm0: AMD Radeon RX 7900 XTX, gfx1100 (0x1100), VMM: yes, Wave Size: 32, VRAM: 24560 MiB
| model                          |       size |     params | backend    | ngl | type_k | type_v |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | -----: | -----: | --------------: | -------------------: |
| muse-glimmer 30B Q4_K - Small  |  14.60 GiB |    27.85 B | ROCm       |  99 |   q8_0 |   q8_0 |           pp512 |       1143.77 ± 8.47 |
| muse-glimmer 30B Q4_K - Small  |  14.60 GiB |    27.85 B | ROCm       |  99 |   q8_0 |   q8_0 |          pp4096 |       1148.52 ± 3.23 |
| muse-glimmer 30B Q4_K - Small  |  14.60 GiB |    27.85 B | ROCm       |  99 |   q8_0 |   q8_0 |           tg128 |         48.52 ± 0.03 |

build: 62296b893 (13762)
