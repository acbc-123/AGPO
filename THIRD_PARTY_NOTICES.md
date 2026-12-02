# Third-Party Notices

This repository reuses code from the open-source projects listed below. Copyright and
licensing remain with the original authors; consult each upstream repository for the
licence text that applies to the corresponding files.

## Vendored code

| Path | Upstream project |
|---|---|
| `AGPO/lib/pointops/` | pointops CUDA extension (SPNet / SPVNAS line of work) — <https://github.com/fpthink/SPNet> |
| `AGPO/spflownet_github/` | SPFlowNet — <https://github.com/supersyq/SPFlowNet> |
| `AGPO/utils/gconv.py`, `AGPO/utils/graph.py` | FLOT — <https://github.com/valeoai/FLOT> |
| `AGPO/utils/pointconv_util.py` | PointPWC-Net — <https://github.com/DylanWusee/PointPWC> |
| `AGPO/utils/modules.py` | SPNet — <https://github.com/fpthink/SPNet> |
| `AGPO/utils/np_ioueval.py` | SemanticKITTI evaluation tools — <https://github.com/PRBonn/semantic-kitti-api> |
| `AGPO/tools/superV/supervoxel_vk` | voxel-based supervoxel segmentation tool, as distributed with the W4DTS baseline — <https://github.com/dante0shy/W4DTS> |

## External dependencies

| Package | Upstream |
|---|---|
| MinkowskiEngine 0.5.4 | <https://github.com/NVIDIA/MinkowskiEngine> |
| PyTorch, NumPy, SciPy, scikit-learn, PyYAML, tqdm | see `requirements.txt` |

## Datasets and weights

SemanticKITTI is used under its own terms; download it from
<http://www.semantic-kitti.org>. The backbone checkpoint used to initialise training is
obtained from the W4DTS project.

## License texts

Verbatim copies of the upstream licences are provided under `licenses/`:

| File | Applies to | Licence |
|---|---|---|
| `licenses/MIT-SPFlowNet.txt` | `AGPO/spflownet_github/` | MIT |
| `licenses/MIT-semantic-kitti-api.txt` | `AGPO/utils/np_ioueval.py` | MIT |
| `licenses/FLOT.txt` | `AGPO/utils/gconv.py`, `AGPO/utils/graph.py` | FLOT licence (Valeo) |
| `licenses/GPL-3.0-PointPWC.txt` | `AGPO/utils/pointconv_util.py` | GPL-3.0 |

The supervoxel binary and the SPNet-derived point operators are redistributed as
distributed by their respective projects, cited above.