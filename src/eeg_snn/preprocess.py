"""Convert one patient's raw CHB-MIT EDFs into the .npy cache used for training.

    python -m eeg_snn.preprocess --data_root data/chb-mit --patient chb01
"""

from __future__ import annotations

import argparse

from .config import add_args, from_args
from .data.chbmit import cache_patient

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_args(parser)
    cfg = from_args(parser.parse_args())
    print("cached to", cache_patient(cfg.data_root, cfg.patient, cfg.cache_dir))
