rm -f torch_calib.json
export H=2048 I=7168
python3 blocks_torch.py calibrate 1 8 48
python3 blocks_torch.py check 8 12 24
python3 blocks_torch.py check 8 12 24
python3 blocks_torch.py check 8 12 24
lscpu | grep "Model name"