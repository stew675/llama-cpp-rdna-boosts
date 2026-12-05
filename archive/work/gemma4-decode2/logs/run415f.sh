#!/bin/bash
# run415f.sh: PR #402 r415 + the vnorm template fix (pr402-r415f): bitchk build, then gd415f (parts 1a, 1b, 3), part 2 rotated,
# per-call compare (f16 / q8_0 KV), gemma launches stock / off / on
cd ~/w1100
./bld415fbc.sh
echo "##### gd415f $(TZ=America/Los_Angeles date +"%-I:%M %p")"; ./gd415f.sh
echo "##### part 2 rotated"; ./gd415fp2.sh
echo "##### bitchk f16 KV"; B=/pwd/w1100/g415fbc/build101/bin ./bitchk2.sh
echo "##### bitchk q8_0 KV"; B=/pwd/w1100/g415fbc/build101/bin ./bitchk2.sh "" "-ctk q8_0 -ctv q8_0"
G=gemma-4-26B-A4B-it-MXFP4_MOE.gguf
echo "##### launches stock"; ./trcnt101.sh g415fx-stock $G /pwd/w1100/st415/build101/bin
echo "##### launches off"; XENV="-e GGML_CUDA_FUSE_NORM_HUB=0 -e GGML_CUDA_QK_DEFER_PLAIN=0 -e GGML_CUDA_QK_PAIR_VNORM=0 -e GGML_CUDA_FUSE_NORM4=0" ./trcnt101.sh g415fx-off $G /pwd/w1100/g415f/build101/bin
echo "##### launches on"; ./trcnt101.sh g415fx-on $G /pwd/w1100/g415f/build101/bin
echo "##### all done $(TZ=America/Los_Angeles date +"%-I:%M %p")"
