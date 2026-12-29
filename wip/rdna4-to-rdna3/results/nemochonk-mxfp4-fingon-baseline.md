ggml_cuda_init: found 1 ROCm devices (Total VRAM: 24560 MiB) -- this library serves gfx1100:
  Device ROCm0: AMD Radeon RX 7900 XTX, gfx1100 (0x1100), VMM: yes, Wave Size: 32, VRAM: 24560 MiB
| model                          |       size |     params | backend    | ngl |  n_cpu_moe | type_k | type_v |         lm |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ---------: | -----: | -----: | ---------: | --------------: | -------------------: |
| nemochonk ?B MXFP4 MoE         |  49.70 GiB |    95.19 B | ROCm       |  99 |         40 |   q8_0 |   q8_0 |        dio |           pp512 |        494.96 ± 0.00 |
| nemochonk ?B MXFP4 MoE         |  49.70 GiB |    95.19 B | ROCm       |  99 |         40 |   q8_0 |   q8_0 |        dio |            tg64 |         36.65 ± 0.00 |

build: 62296b893 (13762)
