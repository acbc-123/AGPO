# AGPO: Affinity-Guided Pseudo-Label Optimization for Weakly Supervised 3D LiDAR Segmentation

This repository contains the official implementation of **AGPO**, a weakly supervised
semantic segmentation framework for LiDAR point cloud sequences. AGPO refines the
pseudo-labels produced by temporal propagation with intra-frame affinity reasoning and
inter-frame scene-flow-guided fusion, and progressively expands a reliable seed bank.

![Overview of the AGPO framework](assets/agpo_framework.png)

- **Intra-frame refinement (IFR).** A semantic-affinity graph (coordinate kNN with a
  dual-distance RBF kernel) refines the class posterior, and a class-affinity graph
  updates the supervoxel features. The learnable transformation of Eq. (10) is
  implemented as graph convolutions over the concatenation of a node's own feature and
  its neighbor-aggregated feature.
- **Inter-frame refinement (SFR / WCF).** Scene flow warps the previous frame into the
  current one, reliable neighbors are selected, and the confidence distributions are
  fused with a weighted confidence fusion (WCF) rule.
- **Reliability-based pseudo-label activation.** Class-aware thresholds decide which
  supervoxels receive a pseudo-label; annotated seeds and already-trusted supervoxels
  are never overwritten.
- **Seed bank.** The bank is initialised from the stage-1 pseudo-labels and grows during
  training; a new seed is committed only after repeated consistent votes.

## Installation

The experiments used Python 3.9, PyTorch 2.7.1 (CUDA 12.8) and MinkowskiEngine 0.5.4.
Any recent PyTorch build should work as long as MinkowskiEngine and the CUDA extension
below are compiled against the same toolchain.

```bash
pip install -r requirements.txt
pip install -e .
```

The backbone imports a custom CUDA extension that has to be compiled once (requires
nvcc). Both training and evaluation need it:

```bash
cd AGPO/lib/pointops
python setup.py install
```

**MinkowskiEngine** must be built from source against the same PyTorch/CUDA version;
see the official installation guide.

## Data Preparation

The expected layout under `DATA_ROOT` is:

```text
${DATA_ROOT}/
├── sequences/              # SemanticKITTI velodyne/ and labels/
├── superV_v2/              # supervoxels, produced by AGPO/tools/get_supervoxel_kitti.py
├── sv_sample_point_v3/     # sampled points, produced by AGPO/tools/gen_sample_point_v2_kitti.py
└── scene_flow_spflownet/   # offline scene-flow cache, produced by AGPO/tools/precompute_scene_flow.py
```

Generate the supervoxels and the sampled points:

```bash
export DATA_ROOT=/path/to/SemanticKITTI
python AGPO/tools/get_supervoxel_kitti.py
python AGPO/tools/gen_sample_point_v2_kitti.py
```

The supervoxel step calls the prebuilt Linux x86-64 binary shipped under
`AGPO/tools/superV/supervoxel_vk` (supervoxel resolution 0.6 m).

The initial supervoxels and the sampled points used in our experiments are available
[here](https://drive.google.com/drive/folders/1d2AQjE-22F44fjtSLYo4ra_EfD5mD2Lk?usp=sharing),
as released with the [W4DTS](https://github.com/dante0shy/W4DTS) baseline. Unzip them into
`${DATA_ROOT}` so that `superV_v2/` and `sv_sample_point_v3/` sit next to `sequences/`.

Precompute the scene-flow cache with the frozen SPFlowNet (see
[`AGPO/spflownet_github`](AGPO/spflownet_github) and the weights link in `pretrained/README.md`):

```bash
python AGPO/tools/precompute_scene_flow.py \
  --data-root ${DATA_ROOT} \
  --ckpt      ${WORK_ROOT}/spflow/SPFlowNet_without_occ.pth \
  --out       ${DATA_ROOT}/scene_flow_spflownet
```

All configuration files use `${DATA_ROOT}` / `${WORK_ROOT}` placeholders, which are
expanded from the environment at runtime.

## Training

Training is organised in two stages, following the two-stage pipeline of the paper.
The shipped configuration starts at epoch 0 and loads its backbone from
`pretrained/pretrain-v1-42-ep200.pth` (the MinkUNet backbone released with the
[W4DTS](https://github.com/dante0shy/W4DTS) baseline, listed there as Baseline-A);
download it and place that file there before starting.

### Stage 1: seed point propagation (SPP)

A single SPP run with optimal-transport matching produces the pseudo-labels and the
initial seed bank:

```bash
python train/stage_SPP/train_tempOT_spp.py
```

This writes the stage-1 pseudo-labels to `${DATA_ROOT}/mid_stage_SPP_OT/`.

### Stage 2: AGPO

AGPO copies the stage-1 pseudo-labels (`spp_phase1_seed_bank_dir`) into its working
seed bank at start-up (`seed_bank_dir`), so no manual copy step is required:

```bash
python train/stage_AGPO/train_temp_AGPO.py \
  --config train/stage_AGPO/train_temp_AGPO.yaml
```

The shipped schedule is: pseudo-label update every 10 epochs,
first update at epoch 10, 90 epochs in total, at most 260 update steps per round.

## Evaluation

`train/validation/eval_AGPO_iou.py` evaluates a checkpoint produced by the two-stage
pipeline above on the labelled SemanticKITTI split and reports per-class IoU and mIoU.

## Code Structure

```text
train/stage_SPP/        Stage-1 SPP trainers and configs
train/stage_AGPO/       Stage-2 AGPO trainer and config
train/validation/       Evaluation script (per-class IoU / mIoU)
AGPO/core/              Backbone and segmentation network
AGPO/dataset/           SemanticKITTI datasets and collate functions
AGPO/utils/             Pseudo-label generator, graph operators, metrics
AGPO/tools/             Supervoxel generation, sampling, seed-bank construction
AGPO/spflownet_github/  Vendored SPFlowNet inference code
AGPO/lib/pointops/      Pointops CUDA extension source
```

## Third-Party Code

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for the third-party components
used here and the upstream repositories they come from.

## Citation

Citation information will be updated upon publication.
