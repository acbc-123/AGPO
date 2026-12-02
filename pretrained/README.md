# Pretrained weights

This directory is where the pre-trained backbone is expected to live. No weight file is
stored in the repository.

## Backbone checkpoint (needed to train from scratch)

| File | Where to get it |
|---|---|
| `pretrain-v1-42-ep200.pth` | Download from the [W4DTS](https://github.com/dante0shy/W4DTS) repository, where it is listed as **Baseline-A** (a segmentation model pre-trained on a sparse annotation split). |

Place the file at `pretrained/pretrain-v1-42-ep200.pth`; both training stages read this
path.

## Evaluation checkpoints

The checkpoints behind the reported numbers are not distributed with this repository.
They are available from the authors on request.

## Scene flow weights

The scene-flow weights (`SPFlowNet_without_occ.pth`) are only needed to regenerate the
offline scene-flow cache; they are not required when the cache is provided. Download them
from the official SPFlowNet repository:
<https://github.com/supersyq/SPFlowNet> (see its `pretrained/` directory) and place
`SPFlowNet_without_occ.pth` under `${WORK_ROOT}/spflow/`.