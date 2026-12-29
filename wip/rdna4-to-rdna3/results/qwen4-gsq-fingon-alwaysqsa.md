ggml_cuda_init: found 1 ROCm devices (Total VRAM: 24560 MiB) -- this library serves gfx1100:
  Device ROCm0: AMD Radeon RX 7900 XTX, gfx1100 (0x1100), VMM: yes, Wave Size: 32, VRAM: 24560 MiB
| model                          |       size |     params | backend    | ngl | type_k | type_v |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | -----: | -----: | --------------: | -------------------: |
| qwen4exp 35B.A3B IQ3_S - 3.4375 bpw |  35.73 GiB |    56.38 B | ROCm       |  99 |   q8_0 |   q8_0 |           pp512 |       2527.04 ± 0.00 |
| qwen4exp 35B.A3B IQ3_S - 3.4375 bpw |  35.73 GiB |    56.38 B | ROCm       |  99 |   q8_0 |   q8_0 |           tg128 |        142.54 ± 0.00 |

build: 62296b893 (13762)
