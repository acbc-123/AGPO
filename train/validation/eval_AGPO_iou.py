"""
Evaluate AGPO checkpoint with per-class IoU and mIoU.

Notes:
- SemanticKITTI test split has no public GT labels, so IoU cannot be computed there.
- Use this script on a labeled split (default: valid).
"""

import argparse
import glob
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import MinkowskiEngine as ME
import numpy as np
import torch
import tqdm
import yaml
from MinkowskiEngine.utils import sparse_collate, sparse_quantize

sys.path.append(
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ""
    )
)

from AGPO.core import sq_model_v3 as mdoel
from AGPO.dataset import semanticKITTI_mutli_frame_v8_100f_train as data_mod

def _load_yaml(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def _agpo_log_dir_from_config(config_yaml: Dict, script_dirname: str) -> str:
    log_pos = config_yaml["log_pos"]
    log_pos = os.path.join(log_pos, script_dirname)
    log_path = os.path.join(log_pos, "snap")
    exp_name = "unet_{}_AGPO".format(1 / 20)
    return os.path.join(log_path, exp_name)

def _parse_epoch_from_ckpt(path: str) -> Optional[int]:
    name = os.path.basename(path)
    if not name.startswith("net-") or not name.endswith(".pth"):
        return None
    stem = name[len("net-") : -len(".pth")]
    return int(stem) if stem.isdigit() else None

def _best_checkpoint(log_dir: str) -> Tuple[str, str]:
    nets = sorted(
        glob.glob(os.path.join(log_dir, "net-*.pth")),
        key=lambda p: (_parse_epoch_from_ckpt(p) or -1),
    )
    if not nets:
        raise FileNotFoundError(f"No net-*.pth found in {log_dir}")

    log_json = os.path.join(log_dir, "log.json")
    if os.path.isfile(log_json):
        try:
            logs = json.load(open(log_json, "r", encoding="utf-8"))
            best = None
            for k, v in logs.items():
                if not isinstance(v, dict) or "mIoU" not in v:
                    continue
                try:
                    miou = float(v["mIoU"])
                    epoch_i = int(v.get("epoch", int(k)))
                except Exception:
                    continue
                ck = os.path.join(log_dir, f"net-{epoch_i:09d}.pth")
                if not os.path.isfile(ck):
                    continue
                if best is None or miou > best[0]:
                    best = (miou, epoch_i, ck)
            if best is not None:
                return best[2], f"best mIoU={best[0]:.6f} @ epoch={best[1]}"
        except Exception as e:
            print(f"[warn] failed to parse log.json: {e}")

    return nets[-1], "fallback latest checkpoint"

def _load_snap_weights_agpo(unet: torch.nn.Module, path: str) -> None:
    sd = torch.load(path, map_location="cpu")
    if not isinstance(sd, dict) or not sd:
        raise ValueError(f"empty or invalid checkpoint: {path}")
    k0 = next(iter(sd.keys()))
    if k0.startswith("main_encoder.") or k0.startswith("decoder."):
        unet.load_state_dict(sd)
    else:
        unet.main_encoder.load_state_dict(sd)
        print("[checkpoint] encoder-only checkpoint detected.")

def _label_to_train_id(raw_label: np.ndarray, learning_map: Dict[int, int]) -> np.ndarray:
    sem = (raw_label & 0xFFFF).astype(np.int32)
    out = np.zeros_like(sem, dtype=np.int32)

    for k, v in learning_map.items():
        out[sem == int(k)] = int(v)
    return out

def _build_hist(pred: np.ndarray, gt: np.ndarray, n_classes: int, ignore: int = 0) -> np.ndarray:
    valid = (gt >= 0) & (gt < n_classes) & (pred >= 0) & (pred < n_classes) & (gt != ignore)
    hist = np.bincount(
        n_classes * gt[valid].astype(np.int64) + pred[valid].astype(np.int64),
        minlength=n_classes * n_classes,
    )
    return hist.reshape(n_classes, n_classes)

def _scan_files_for_seq(data_base: str, seq: int) -> List[Tuple[str, str]]:
    vel_dir = os.path.join(data_base, "sequences", f"{seq:02d}", "velodyne")
    lab_dir = os.path.join(data_base, "sequences", f"{seq:02d}", "labels")
    bins = sorted(glob.glob(os.path.join(vel_dir, "*.bin")))
    out = []
    for b in bins:
        stem = os.path.basename(b).replace(".bin", ".label")
        l = os.path.join(lab_dir, stem)
        if os.path.isfile(l):
            out.append((b, l))
    return out

def _predict_one_scan(
    unet: torch.nn.Module,
    device: torch.device,
    scale_xyz: Tuple[float, float, float],
    bin_path: str,
) -> np.ndarray:
    scan = np.fromfile(bin_path, dtype=np.float32).reshape((-1, 4))
    coords = scan[:, :3]
    reflectance = scan[:, 3]
    feat = reflectance - np.min(reflectance)

    coords_q = (coords / np.asarray(scale_xyz, dtype=np.float32)).astype(np.float32)
    ind = sparse_quantize(
        torch.from_numpy(coords_q),
        features=torch.from_numpy(feat.reshape(-1, 1).astype(np.float32)),
        ignore_label=0,
        return_index=True,
        return_inverse=True,
    )
    q_coords, q_feat, inverse = ind[0], ind[1], ind[3]
    locs, feats = sparse_collate([q_coords], [q_feat])
    x = ME.SparseTensor(feats.float(), coordinates=locs, device=device)
    pred, _, _ = unet(x)
    logits = pred.F[pred.C[:, 0] == 0][inverse]
    return logits.argmax(1).cpu().numpy().astype(np.int32)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "train_temp_AGPO.yaml"
        ),
        help="Path to AGPO yaml.",
    )
    parser.add_argument(
        "--checkpoint",
        default="",
        help="Optional explicit checkpoint path. If empty, auto-select best from log.json.",
    )
    parser.add_argument(
        "--split",
        default="valid",
        choices=["train", "valid"],
        help="Labeled split for IoU evaluation. (test has no GT.)",
    )
    args = parser.parse_args()

    config_yaml = _load_yaml(args.config)
    data_base = config_yaml["data_base"]
    scale = (1 / 20, 1 / 20, 1 / 20)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log_dir = _agpo_log_dir_from_config(
        config_yaml, os.path.dirname(os.path.abspath(__file__)).split("/")[-1]
    )
    if args.checkpoint:
        ckpt = args.checkpoint
        reason = "user-specified checkpoint"
    else:
        ckpt, reason = _best_checkpoint(log_dir)

    cfg = data_mod.config
    seqs = [int(s) for s in cfg["split"][args.split]]
    n_classes = int(data_mod.N_CLASSES)

    unet = mdoel.Model(in_channels=1, out_channels=n_classes).to(device)
    _load_snap_weights_agpo(unet, ckpt)
    unet.eval()

    print(f"[eval] checkpoint: {ckpt} ({reason})")
    print(f"[eval] split: {args.split}, sequences: {seqs}")

    hist = np.zeros((n_classes, n_classes), dtype=np.int64)
    learning_map = {int(k): int(v) for k, v in cfg["learning_map"].items()}
    total_scans = 0

    with torch.no_grad():
        for seq in seqs:
            pairs = _scan_files_for_seq(data_base, seq)
            if not pairs:
                print(f"[warn] no labeled scans found for seq {seq:02d}")
                continue
            for bin_path, label_path in tqdm.tqdm(pairs, desc=f"seq {seq:02d}", leave=True):
                pred = _predict_one_scan(unet, device, scale, bin_path)
                raw = np.fromfile(label_path, dtype=np.uint32)
                gt = _label_to_train_id(raw, learning_map)
                if pred.shape[0] != gt.shape[0]:
                    m = min(pred.shape[0], gt.shape[0])
                    pred, gt = pred[:m], gt[:m]
                hist += _build_hist(pred, gt, n_classes=n_classes, ignore=0)
                total_scans += 1

    tp = np.diag(hist).astype(np.float64)
    fp = hist.sum(axis=0).astype(np.float64) - tp
    fn = hist.sum(axis=1).astype(np.float64) - tp
    denom = tp + fp + fn + 1e-10
    iou = tp / denom
    miou = float(np.mean(iou[1:]))

    print(f"[eval] total_scans: {total_scans}")
    print(f"[eval] mIoU (exclude class 0): {miou:.6f}")
    print("classes          IoU")
    print("----------------------------")
    for i in range(n_classes):
        label_name = cfg["labels"][cfg["learning_map_inv"][i]]
        print(f"{label_name:<14s}: {iou[i]:>5.3f}   ({int(tp[i]):>6d}/{int(tp[i]+fp[i]+fn[i]):<6d})")

if __name__ == "__main__":
    main()
