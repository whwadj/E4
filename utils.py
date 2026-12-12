"""Random seeds and atomic output helpers."""
import json
import random

import numpy as np
import torch


def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_checkpoint(path, model, epoch):
    tmp = path.with_suffix(".tmp")
    torch.save({"epoch": epoch, "model": model.state_dict()}, tmp)
    tmp.replace(path)
