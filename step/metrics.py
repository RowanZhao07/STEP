"""VOC confusion matrices and class-averaged metrics."""

import numpy as np

CLASSES = "background aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()


def histogram(target, pred):
    valid = target != 255
    keys = target[valid].astype(np.int32) * 21 + pred[valid]
    return np.bincount(keys.ravel(), minlength=441).reshape(21, 21)


def summarize(cm):
    diag = cm.diagonal()
    iou = 100 * diag / (cm.sum(0) + cm.sum(1) - diag)
    return dict(
        mIoU=iou.mean(),
        pAcc=100 * diag.sum() / cm.sum(),
        mAcc=(100 * diag / cm.sum(1)).mean(),
        IoU=dict(zip(CLASSES, iou)),
        confusion=cm.tolist(),
    )


def confusion(y, pred):
    # VOC's void label 255 falls beyond the 21 x 21 matrix and contributes no counts.
    keys = y.astype(np.int32) * 21 + pred
    return np.bincount(keys.ravel(), minlength=441)[:441].reshape(21, 21)
