import os

import yaml

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(HERE, "train", "stage_AGPO", "train_temp_AGPO.yaml")

REQUIRED = [
    "data_base",
    "sv_dir",
    "log_pos",
    "batch_size",
    "sample_interval",
    "update_rate",
    "training_epochs",
    "seed_bank_dir",
]

def test_config_exists():
    assert os.path.isfile(CFG)

def test_required_keys():
    with open(CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    missing = [k for k in REQUIRED if k not in cfg]
    assert not missing, "missing config keys: {}".format(missing)

def test_placeholders_are_used_for_portable_paths():
    text = open(CFG, "r", encoding="utf-8").read()
    assert "${DATA_ROOT}" in text
    assert "/home/" not in text
