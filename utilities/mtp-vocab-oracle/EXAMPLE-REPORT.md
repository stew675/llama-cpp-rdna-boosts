# Example report output

Generated 2026-12-27 by `utilities/mtp-vocab-oracle/selftest.py --real-models` and the two commands below.
This is a read-only measurement record, not a release gate.

## Qwen4-35B-A3B Q8_0, one device

```text
$ utilities/mtp-vocab-oracle/mtp-vocab-oracle /llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --devices 1
mtp-vocab-oracle -- /llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
verdict: ANALYSED
model: architecture=qwen4exp  shards=2  meta_from=/llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf

LM head:
  tensor: output.weight (output.weight)
  architecture: qwen4exp
  shape: n_embd=2048 rows=248320  quant=q8_0 (type id 8)
  bytes/row: 2176  total head: 540344320 bytes (515.31 MiB)
  MTP head: nextn_predict_layers=1 nextn_tensors=True shared_head_head=none

Tokenizer:
  n_vocab=248320  model=gpt2  pre=qwen4  merges=247587
  script buckets: ASCII/Latin=140071  cjk=55571  other=52146  fixed=289 (special=33 byte/single=256)  unused=243
  merge-order guard (untrimmed arm): PASS -- ids follow BPE merge order (n_first=247587/248320, out_of_order=0)

Device count: 1 (requested)
  width rule: subset pays when N * n_devices < head rows (and n_sel * n_devices < head rows)
  full head: 515.31 MiB; per-device share if split: 515.31 MiB/device

Coverage policy floors (calibrated r623/r464 on the 248320-token Qwen tokenizer):
  ascii >= 30% (N=98304 balanced measured 35.0% ascii, prose OOV 5.1%; N=65536 23.3%, prose last-64 12.5% tripped fallback)
  cjk   >= 75% balanced (N=98304 measured 79.4%, Chinese OOV 0/52; N=65536 52.8%)
  other (kana/Hangul/Cyrillic) is deliberately 5% of the budget: fallback is its path

Candidates (mode=balanced):
      N    rows   ascii%    cjk%  other%  risk(primary/other)  subset MiB/dev  saved MiB/dev  width  merge  covers
   8192    8192      2.8      6.4      0.8  HIGH/HIGH                     17.00        498.31  PASS      -  fail
  16384   16384      5.7     13.0      1.5  HIGH/HIGH                     34.00        481.31  PASS      -  fail
  24576   24576      8.7     19.7      2.3  HIGH/HIGH                     51.00        464.31  PASS      -  fail
  32768   32768     11.6     26.3      3.1  HIGH/HIGH                     68.00        447.31  PASS      -  fail
  40960   40960     14.5     32.9      3.9  HIGH/HIGH                     85.00        430.31  PASS      -  fail
  49152   49152     17.4     39.6      4.7  HIGH/HIGH                    102.00        413.31  PASS      -  fail
  57344   57344     20.4     46.2      5.5  HIGH/HIGH                    119.00        396.31  PASS      -  fail
  65536   65536     23.3     52.8      6.3  HIGH/HIGH                    136.00        379.31  PASS      -  fail
  73728   73728     26.2     59.5      7.0  ELEVATED/HIGH                153.00        362.31  PASS      -  fail
  81920   81920     29.1     66.1      7.8  ELEVATED/HIGH                170.00        345.31  PASS      -  fail
  90112   90112     32.1     72.7      8.6  ELEVATED/HIGH                187.00        328.31  PASS      -  fail
  98304   98304     35.0     79.4      9.4  LOW/HIGH                     204.00        311.31  PASS      -  PASS
 106496  106496     37.9     86.0     10.2  LOW/HIGH                     221.00        294.31  PASS      -  PASS
 114688  114688     40.8     92.6     11.0  LOW/HIGH                     238.00        277.31  PASS      -  PASS
 122880  122880     43.8     99.3     11.8  LOW/HIGH                     255.00        260.31  PASS      -  PASS
 131072  131072     48.8    100.0     13.1  LOW/HIGH                     272.00        243.31  PASS      -  PASS
 139264  139264     54.1    100.0     14.5  LOW/HIGH                     289.00        226.31  PASS      -  PASS
 147456  147456     59.4    100.0     16.0  LOW/HIGH                     306.00        209.31  PASS      -  PASS
 155648  155648     64.8    100.0     17.4  LOW/HIGH                     323.00        192.31  PASS      -  PASS
 163840  163840     70.1    100.0     18.8  LOW/HIGH                     340.00        175.31  PASS      -  PASS
 172032  172032     75.4    100.0     20.3  LOW/HIGH                     357.00        158.31  PASS      -  PASS
 180224  180224     80.7    100.0     21.7  LOW/HIGH                     374.00        141.31  PASS      -  PASS
 188416  188416     86.0    100.0     23.1  LOW/HIGH                     391.00        124.31  PASS      -  PASS
 196608  196608     91.3    100.0     24.5  LOW/HIGH                     408.00        107.31  PASS      -  PASS
 204800  204800     96.7    100.0     26.0  LOW/HIGH                     425.00         90.31  PASS      -  PASS
 212992  212992    100.0    100.0     32.7  LOW/HIGH                     442.00         73.31  PASS      -  PASS
 221184  221184    100.0    100.0     48.4  LOW/ELEVATED                 459.00         56.31  PASS      -  PASS
 229376  229376    100.0    100.0     64.1  LOW/ELEVATED                 476.00         39.31  PASS      -  PASS
 237568  237568    100.0    100.0     79.8  LOW/LOW                      493.00         22.31  PASS      -  PASS
 245760  245760    100.0    100.0     95.6  LOW/LOW                      510.00          5.31  PASS      -  PASS
  (* = --target entry; risk columns are coverage-calibrated proxies, not token-frequency measurements)
  candidate coverage counts with the selected rows' categories: printed in --json; the thresholds are the policy above

Recommendation: --spec-draft-mtp-vocab 98304  (smallest feasible N clearing the script-coverage floors at 1 device(s))
  selection: N=98304 cap -> 98304 rows selected (fixed=289)  mode=balanced
  coverage: ascii=49009/140071 (35.0%); cjk=44106/55571 (79.4%); other=4900/52146 (9.4%)
  memory: subset head 204.00 MiB per device; full head split share 515.31 MiB/device; saved 311.31 MiB/device (60.4%)
  note: other-script prompts (kana/Hangul/Cyrillic) are expected to trip the r464 per-request full-head fallback; that is the designed safety net
```

## Qwen4-35B-A3B Q8_0, three devices

```text
$ utilities/mtp-vocab-oracle/mtp-vocab-oracle /llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --devices 3
mtp-vocab-oracle -- /llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf
verdict: ANALYSED
model: architecture=qwen4exp  shards=2  meta_from=/llm/models/Qwen4/35B-A3B/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf

LM head:
  tensor: output.weight (output.weight)
  architecture: qwen4exp
  shape: n_embd=2048 rows=248320  quant=q8_0 (type id 8)
  bytes/row: 2176  total head: 540344320 bytes (515.31 MiB)
  MTP head: nextn_predict_layers=1 nextn_tensors=True shared_head_head=none

Tokenizer:
  n_vocab=248320  model=gpt2  pre=qwen4  merges=247587
  script buckets: ASCII/Latin=140071  cjk=55571  other=52146  fixed=289 (special=33 byte/single=256)  unused=243
  merge-order guard (untrimmed arm): PASS -- ids follow BPE merge order (n_first=247587/248320, out_of_order=0)

Device count: 3 (requested)
  width rule: subset pays when N * n_devices < head rows (and n_sel * n_devices < head rows)
  full head: 515.31 MiB; per-device share if split: 171.77 MiB/device

Coverage policy floors (calibrated r623/r464 on the 248320-token Qwen tokenizer):
  ascii >= 30% (N=98304 balanced measured 35.0% ascii, prose OOV 5.1%; N=65536 23.3%, prose last-64 12.5% tripped fallback)
  cjk   >= 75% balanced (N=98304 measured 79.4%, Chinese OOV 0/52; N=65536 52.8%)
  other (kana/Hangul/Cyrillic) is deliberately 5% of the budget: fallback is its path

Candidates (mode=balanced):
      N    rows   ascii%    cjk%  other%  risk(primary/other)  subset MiB/dev  saved MiB/dev  width  merge  covers
   8192    8192      2.8      6.4      0.8  HIGH/HIGH                     17.00        154.77  PASS      -  fail
  16384   16384      5.7     13.0      1.5  HIGH/HIGH                     34.00        137.77  PASS      -  fail
  24576   24576      8.7     19.7      2.3  HIGH/HIGH                     51.00        120.77  PASS      -  fail
  32768   32768     11.6     26.3      3.1  HIGH/HIGH                     68.00        103.77  PASS      -  fail
  40960   40960     14.5     32.9      3.9  HIGH/HIGH                     85.00         86.77  PASS      -  fail
  49152   49152     17.4     39.6      4.7  HIGH/HIGH                    102.00         69.77  PASS      -  fail
  57344   57344     20.4     46.2      5.5  HIGH/HIGH                    119.00         52.77  PASS      -  fail
  65536   65536     23.3     52.8      6.3  HIGH/HIGH                    136.00         35.77  PASS      -  fail
  73728   73728     26.2     59.5      7.0  ELEVATED/HIGH                153.00         18.77  PASS      -  fail
  81920   81920     29.1     66.1      7.8  ELEVATED/HIGH                170.00          1.77  PASS      -  fail
  90112   90112     32.1     72.7      8.6  ELEVATED/HIGH                187.00        -15.23  FAIL      -  fail
  98304   98304     35.0     79.4      9.4  LOW/HIGH                     204.00        -32.23  FAIL      -  PASS
 106496  106496     37.9     86.0     10.2  LOW/HIGH                     221.00        -49.23  FAIL      -  PASS
 114688  114688     40.8     92.6     11.0  LOW/HIGH                     238.00        -66.23  FAIL      -  PASS
 122880  122880     43.8     99.3     11.8  LOW/HIGH                     255.00        -83.23  FAIL      -  PASS
 131072  131072     48.8    100.0     13.1  LOW/HIGH                     272.00       -100.23  FAIL      -  PASS
 139264  139264     54.1    100.0     14.5  LOW/HIGH                     289.00       -117.23  FAIL      -  PASS
 147456  147456     59.4    100.0     16.0  LOW/HIGH                     306.00       -134.23  FAIL      -  PASS
 155648  155648     64.8    100.0     17.4  LOW/HIGH                     323.00       -151.23  FAIL      -  PASS
 163840  163840     70.1    100.0     18.8  LOW/HIGH                     340.00       -168.23  FAIL      -  PASS
 172032  172032     75.4    100.0     20.3  LOW/HIGH                     357.00       -185.23  FAIL      -  PASS
 180224  180224     80.7    100.0     21.7  LOW/HIGH                     374.00       -202.23  FAIL      -  PASS
 188416  188416     86.0    100.0     23.1  LOW/HIGH                     391.00       -219.23  FAIL      -  PASS
 196608  196608     91.3    100.0     24.5  LOW/HIGH                     408.00       -236.23  FAIL      -  PASS
 204800  204800     96.7    100.0     26.0  LOW/HIGH                     425.00       -253.23  FAIL      -  PASS
 212992  212992    100.0    100.0     32.7  LOW/HIGH                     442.00       -270.23  FAIL      -  PASS
 221184  221184    100.0    100.0     48.4  LOW/ELEVATED                 459.00       -287.23  FAIL      -  PASS
 229376  229376    100.0    100.0     64.1  LOW/ELEVATED                 476.00       -304.23  FAIL      -  PASS
 237568  237568    100.0    100.0     79.8  LOW/LOW                      493.00       -321.23  FAIL      -  PASS
 245760  245760    100.0    100.0     95.6  LOW/LOW                      510.00       -338.23  FAIL      -  PASS
  (* = --target entry; risk columns are coverage-calibrated proxies, not token-frequency measurements)
  candidate coverage counts with the selected rows' categories: printed in --json; the thresholds are the policy above

Recommendation: NO-SUBSET -- no width-feasible candidate clears the coverage floors at 3 device(s): largest width-feasible N=81920 has ascii=29.1%, cjk=66.1%, other=7.8%
```
