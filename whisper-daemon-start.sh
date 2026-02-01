#!/bin/bash
# Wrapper to start whisper daemon with cuDNN libraries

export LD_LIBRARY_PATH="/home/rayandu924/.local/lib/python3.12/site-packages/nvidia/cudnn/lib:/home/rayandu924/.local/lib/python3.12/site-packages/nvidia/cublas/lib:$LD_LIBRARY_PATH"

exec python3 /home/rayandu924/.local/bin/whisper-daemon.py "$@"
