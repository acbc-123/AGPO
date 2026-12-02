#!/usr/bin/env python3
"""Offline SPFlowNet scene-flow cache for AGPO update.

Stores:
  {out}/{seq}/{curr}__{prev}.pt

Inputs match train_temp_AGPO update path:
  pc0 = current-frame supervoxel centroids
  pc1 = previous-frame centroids aligned by pose
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List, Tuple

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from AGPO.spflownet_github.predictor import load_spflownet, predict_flow
from AGPO.utils.generate_sequential import parse_calibration, parse_poses

def sv_centroids(coords: np.ndarray, sv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ids, inv, counts = np.unique(sv, return_inverse=True, return_counts=True)
    cents = np.zeros((ids.shape[0], 3), dtype=np.float64)
    np.add.at(cents, inv, coords.astype(np.float64))
    cents /= counts.reshape(-1, 1)
    return cents.astype(np.float32), ids

def align_prev_to_curr(
    prev_coords: np.ndarray, pose_curr: np.ndarray, pose_prev: np.ndarray
) -> np.ndarray:
    diff = np.linalg.inv(pose_prev) @ pose_curr
    ones = np.ones((prev_coords.shape[0], 1), dtype=np.float64)
    hom = np.concatenate([prev_coords.astype(np.float64), ones], axis=1)
    aligned = (diff @ hom.T).T[:, :3]
    return aligned.astype(np.float32)

def list_frames(seq_dir: str) -> List[str]:
    velo = os.path.join(seq_dir, "velodyne")
    return sorted(
        [os.path.splitext(x)[0] for x in os.listdir(velo) if x.endswith(".bin")],
        key=lambda s: int(s),
    )

def cache_path(out_dir: str, seq: str, curr: str, prev: str) -> str:
    return os.path.join(out_dir, seq, "{}__{}.pt".format(curr, prev))

def wait_for_gpu(min_free_mb: int = 8000, poll_sec: int = 30) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for offline SPFlowNet precompute")
    while True:
        free, total = torch.cuda.mem_get_info(0)
        free_mb = int(free / (1024 * 1024))
        print(
            "[gpu] free={}MB total={}MB".format(free_mb, int(total / (1024 * 1024))),
            flush=True,
        )
        if free_mb >= min_free_mb:
            return
        print("[gpu] waiting for >={}MB free ...".format(min_free_mb), flush=True)
        time.sleep(poll_sec)

def process_sequence(
    seq,
    data_base,
    sv_dir,
    out_dir,
    model,
    device,
    overwrite,
    max_pairs,
):
    seq_dir = os.path.join(data_base, "sequences", seq)
    frames = list_frames(seq_dir)
    calib = parse_calibration(os.path.join(seq_dir, "calib.txt"))
    poses = parse_poses(os.path.join(seq_dir, "poses.txt"), calib)
    if len(poses) < len(frames):
        raise RuntimeError("{}: poses={} frames={}".format(seq, len(poses), len(frames)))

    os.makedirs(os.path.join(out_dir, seq), exist_ok=True)
    cents_cache = {}

    def get_cents(fid):
        if fid in cents_cache:
            return cents_cache[fid]
        bin_path = os.path.join(seq_dir, "velodyne", fid + ".bin")
        sv_path = os.path.join(sv_dir, seq, "superV", fid + ".npy")
        scan = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)[:, :3]
        sv = np.load(sv_path)
        if sv.shape[0] != scan.shape[0]:
            raise RuntimeError(
                "sv/coord mismatch {}/{}: {} vs {}".format(
                    seq, fid, sv.shape[0], scan.shape[0]
                )
            )
        c, _ = sv_centroids(scan, sv)
        cents_cache[fid] = c
        if len(cents_cache) > 8:
            oldest = next(iter(cents_cache))
            if oldest != fid:
                cents_cache.pop(oldest, None)
        return c

    done = skipped = failed = 0
    pairs = 0
    for i in range(1, len(frames)):
        for curr_i, prev_i in ((i, i - 1), (i - 1, i)):
            curr = frames[curr_i]
            prev = frames[prev_i]
            out_p = cache_path(out_dir, seq, curr, prev)
            if (not overwrite) and os.path.isfile(out_p):
                skipped += 1
                continue
            try:
                c0 = get_cents(curr)
                c1_raw = get_cents(prev)
                c1 = align_prev_to_curr(c1_raw, poses[curr_i], poses[prev_i])
                pc0 = torch.from_numpy(c0).to(device=device, dtype=torch.float32)
                pc1 = torch.from_numpy(c1).to(device=device, dtype=torch.float32)
                with torch.inference_mode():
                    flow = predict_flow(model, pc0, pc1)
                payload = {
                    "flow": flow.detach().to("cpu"),
                    "n0": int(c0.shape[0]),
                    "n1": int(c1.shape[0]),
                    "seq": seq,
                    "curr": curr,
                    "prev": prev,
                }
                tmp = out_p + ".tmp"
                torch.save(payload, tmp)
                os.replace(tmp, out_p)
                done += 1
            except Exception as e:
                failed += 1
                print("[fail] {} {}__{}: {}".format(seq, curr, prev, e), flush=True)
            pairs += 1
            if max_pairs > 0 and pairs >= max_pairs:
                return done, skipped, failed
            if (done + skipped) % 50 == 0:
                print(
                    "[{}] done={} skipped={} failed={} last={}__{}".format(
                        seq, done, skipped, failed, curr, prev
                    ),
                    flush=True,
                )
            if done % 200 == 0 and done > 0:
                torch.cuda.empty_cache()
    return done, skipped, failed

def main():
    ap = argparse.ArgumentParser()
    _data_root = os.environ.get("DATA_ROOT", "")
    _work_root = os.environ.get("WORK_ROOT", "")
    ap.add_argument("--data-base", default=_data_root)
    ap.add_argument("--sv-dir", default=os.path.join(_data_root, "superV_v2"))
    ap.add_argument("--out-dir", default=os.path.join(_data_root, "scene_flow_spflownet"))
    ap.add_argument("--ckpt", default=os.path.join(_work_root, "spflow", "SPFlowNet_without_occ.pth"))
    ap.add_argument("--seqs", default="00,01,02,03,04,05,06,07,08,09,10")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--wait-gpu-free-mb", type=int, default=10000)
    ap.add_argument("--no-wait-gpu", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if not args.no_wait_gpu:
        wait_for_gpu(args.wait_gpu_free_mb)

    print("[load] ckpt={}".format(args.ckpt), flush=True)
    model = load_spflownet(args.ckpt, device="cuda")
    model.eval()

    total = [0, 0, 0]
    remaining = args.max_pairs
    for seq in [s.strip() for s in args.seqs.split(",") if s.strip()]:
        print("==== SEQ {} ====".format(seq), flush=True)
        d, s, f = process_sequence(
            seq,
            args.data_base,
            args.sv_dir,
            args.out_dir,
            model,
            "cuda",
            args.overwrite,
            remaining,
        )
        total[0] += d
        total[1] += s
        total[2] += f
        if args.max_pairs > 0:
            remaining = max(0, args.max_pairs - (total[0] + total[1] + total[2]))
            if remaining <= 0:
                break
    print(
        "[summary] done={} skipped={} failed={} out={}".format(
            total[0], total[1], total[2], args.out_dir
        ),
        flush=True,
    )

if __name__ == "__main__":
    main()
