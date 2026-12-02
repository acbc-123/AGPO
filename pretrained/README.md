# Pretrained weights

This directory is where the pre-trained backbone is expected to live. No weight file is
stored in the repository.

## Backbone checkpoint (needed to train from scratch)

| File | Where to get it |
|---|---|
| `pretrain-v1-42-ep200.pth` | Download from the [W4DTS](https://github.com/dante0shy/W4DTS) repository, where it is listed as **Baseline-A** (a segmentation model pre-trained on the 0.001% annotation split). |

Place the file at `pretrained/pretrain-v1-42-ep200.pth`; both training stages read this
path.

## Evaluation checkpoints

The checkpoints that reproduce the reported numbers are not distributed with this
repository. They are available from the authors on request.

| File | Val mIoU (%) | Notes |
|---|---:|---|
| `agpo_mllc53_ep68_53.01.pth` | 53.01 | Main result, 0.001% annotation setting, best epoch 68 of a 90-epoch schedule. |
| `agpo_ep33_56.95.pth` | 56.95 | Warm start from the 52.15% run at epoch 30, best epoch 33. |

Expected evaluation with `train/validation/eval_AGPO_iou.py` on sequence 08:

```text
agpo_mllc53_ep68_53.01.pth  ->  mIoU 0.5296
agpo_ep33_56.95.pth         ->  mIoU 0.5714
```

## Scene flow weights

The scene-flow weights (`SPFlowNet_without_occ.pth`) are only needed to regenerate the
offline scene-flow cache; they are not required when the cache is provided. Download them
from the official SPFlowNet repository:
<https://github.com/supersyq/SPFlowNet> (see its `pretrained/` directory) and place
`SPFlowNet_without_occ.pth` under `${WORK_ROOT}/spflow/`.