#!/bin/bash

# Bash script for python3 virtual env setup and execution
# Authors: Unays Bhad (BHDUNA001), Channing Bellamy (BLLCHA013), Raaziq Parkar (PRKRAA002)
# Date: 22 October 2025

python3 -m venv ./venv
source ./venv/bin/activate
# would probably need to call /venv/bin/pip3 install torch --index-url https://download.pytorch.org/whl/{cpu,rocm6.4,cu130} where the items in brackets must be set to one of those depending on GPU accel method (none/AMD/NVIDIA)
./venv/bin/python3 ./main.py
