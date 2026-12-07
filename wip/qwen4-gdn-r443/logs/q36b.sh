#!/bin/bash
IMG=rocm/dev-ubuntu-24.04:10.1.0-full
DR="--device /dev/kfd --device /dev/dri --ipc host --group-add video --group-add 991 --ulimit memlock=-1:-1 --memory=24g -e HIP_VISIBLE_DEVICES=0 -e ROCR_VISIBLE_DEVICES=0 -v $HOME:/pwd -w /pwd"
Q36=/pwd/Downloads/Qwen3.6-35B-A3B-Q4_K_M.gguf
bin() { [ $1 = S ] && echo /pwd/w1100/stk-bin || echo /pwd/w1100/gdn-bin; }
cpu_fix() { for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do echo performance | sudo tee $c/scaling_governor >/dev/null; echo 4200000 | sudo tee $c/scaling_max_freq >/dev/null; done; }
cpu_restore() { for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do echo powersave | sudo tee $c/scaling_governor >/dev/null; echo balance_performance | sudo tee $c/energy_performance_preference >/dev/null; cat $c/cpuinfo_max_freq | sudo tee $c/scaling_max_freq >/dev/null; done; echo "cpu restored: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"; }
trap cpu_restore EXIT; cpu_fix
r=0; for a in S O O S S O O S; do r=$((r+1)); B=$(bin $a)
  for e in "" "-e GGML_CUDA_GDN_CONV_NORM_HOLD=0"; do [ -n "$e" ] && [ $a = S ] && continue
  v=$(docker run --rm $DR $e -e LD_LIBRARY_PATH=$B:/opt/rocm/lib --entrypoint $B/llama-bench $IMG -m $Q36 -ngl 99 -fa 1 -p 0 -n 128 -r 5 -o csv 2>/dev/null | tail -1 | awk -F, '{print $(NF-1)}' | tr -d '"')
  echo "Q36 B$r $a${e:+ hold0} tg128 $v Tctl $(( $(cat /sys/class/hwmon/hwmon3/temp1_input)/1000 ))"; done
done
