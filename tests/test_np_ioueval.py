import numpy as np

from AGPO.utils import np_ioueval

def test_perfect_prediction_gives_unit_iou():
    ev = np_ioueval.iouEval(3, 0)
    gt = np.array([1, 1, 2, 2], dtype=np.int32)
    ev.addBatch(gt, gt)
    miou, iou = ev.getIoU()
    assert abs(float(miou) - 1.0) < 1e-6

def test_ignore_label_is_excluded():
    ev = np_ioueval.iouEval(3, 0)
    gt = np.array([0, 1, 1, 2], dtype=np.int32)
    pred = np.array([1, 1, 1, 2], dtype=np.int32)
    ev.addBatch(pred, gt)
    miou, iou = ev.getIoU()
    assert abs(float(iou[1]) - 1.0) < 1e-6
    assert abs(float(iou[2]) - 1.0) < 1e-6
