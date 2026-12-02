"""Point-selective labels for new supervoxels.

The seed bank stores one class per supervoxel. New supervoxels that pass the
point-purity gate are listed in ``<frame>.partial.npy`` and only the agreeing
points in ``<frame>.keep.npy`` receive that class. ``<frame>.relabel.npy``
lists supervoxels whose bank label was replaced by a point-majority vote;
those ids are painted from the bank even when the sparse-seed protect list
would otherwise skip them.
"""
import os

import numpy as np

def apply_sv_point_overrides(sem_label, sv, bank_dir, seq_idx, f_idx, mid_fmt="{}/{}.npy"):
    if not bank_dir:
        return sem_label
    base = os.path.join(bank_dir, mid_fmt.format(seq_idx, f_idx))
    if base.endswith(".npy"):
        stem = base[:-4]
    else:
        stem = base
    relabel_path = stem + ".relabel.npy"
    partial_path = stem + ".partial.npy"
    keep_path = stem + ".keep.npy"
    if os.path.isfile(relabel_path) and os.path.isfile(base):
        rel_ids = set(int(x) for x in np.load(relabel_path).reshape(-1).tolist())
        bank = np.asarray(np.load(base), dtype=np.int64)
        if rel_ids and bank.ndim == 2 and bank.shape[1] >= 2 and bank.shape[0] > 0:
            for sid, lab in bank[:, :2]:
                sid = int(sid)
                if sid in rel_ids:
                    sem_label[sv == sid] = int(lab)
    if os.path.isfile(partial_path):
        for sid in np.load(partial_path).reshape(-1).tolist():
            sem_label[sv == int(sid)] = 0
    if os.path.isfile(keep_path):
        keep = np.asarray(np.load(keep_path), dtype=np.int64)
        if keep.ndim == 2 and keep.shape[1] >= 2 and keep.shape[0] > 0:
            idx = keep[:, 0]
            lab = keep[:, 1]
            ok = (idx >= 0) & (idx < sem_label.shape[0])
            if ok.any():
                sem_label[idx[ok]] = lab[ok]
    return sem_label
