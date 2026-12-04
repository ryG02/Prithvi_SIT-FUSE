import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import train_prisegf_iic_ps96 as original
from models.deep_cluster.lora_pri_segf_ps96 import PrithviSegfIIC

original.PrithviSegfIIC = PrithviSegfIIC

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-y", "--yaml", required=True)
    args = parser.parse_args()
    original.run_tuning_outside(args.yaml)
