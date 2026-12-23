"""WL-aware Ultralytics YOLODataset.

Subclass `WLAwareDataset` of UL's `YOLODataset` that:
  * Returns the WL 4-tuple `(image, str(idx), labels, metadata)` from
    `__getitem__` so the WL `DataSampleTrackingWrapper` can wrap it and
    replace `str(idx)` with the wrapper's globally-unique uid.
  * Exposes `class_names` / `num_classes` for studio's bbox renderer.
  * Sets `task_type = "detection"` explicitly so the WL ledger init doesn't
    misclassify zero-GT samples as classification.
  * Provides `fast_get_label(i)` so WL's ledger init skips image decode —
    with a PIL fallback when `lab["shape"]` is missing (val sets whose
    labels.cache predates YOLO's shape population).
"""
from __future__ import annotations

import numpy as np

from ultralytics.data.dataset import YOLODataset
from ultralytics.utils.ops import xywh2xyxy, xywhn2xyxy


def _to_six_col(xyxy: np.ndarray, cls: np.ndarray) -> np.ndarray:
    """Pack `(N, 4)` xyxy + class ids into the studio's `[N, 6]` target row:
    `[x1, y1, x2, y2, class_id, confidence=1.0]`. Empty input → `(0, 6)`.
    Confidence is fixed at 1.0 because targets are ground truth."""
    n = xyxy.shape[0]
    if n == 0:
        return np.zeros((0, 6), dtype=np.float32)
    cls_col = cls.reshape(-1, 1).astype(np.float32)
    return list(
        np.concatenate(
            [xyxy.astype(np.float32), cls_col, np.ones((n, 1), dtype=np.float32)],
            axis=1,
        )
    )


class WLAwareDataset(YOLODataset):
    """YOLODataset that also speaks WL's preview protocol via `get_items()`."""

    task_type = "detection"

    @property
    def class_names(self):
        return self.data.get("names")

    @property
    def num_classes(self):
        return len(self.data.get("names") or {})

    def __getitem__(self, idx):
        return self.get_items(idx, include_metadata=True, include_labels=True, include_images=True)

    def _letterbox(self, i):
        """`(width, height, left, top)` of image *i* inside the square it is trained in."""
        lab = self.labels[i]
        shp = lab.get("shape")
        if shp is None:
            from PIL import Image as _PIL
            with _PIL.open(lab["im_file"]) as im:
                w0, h0 = im.size # PIL: (w, h)
                shp = (h0, w0)
                lab["shape"] = shp # memoize
        h0, w0 = shp
        new = self.imgsz
        r = min(new / h0, new / w0)
        nw, nh = round(w0 * r), round(h0 * r)
        return nw, nh, (new - nw) / 2, (new - nh) / 2

    def boxes_to_pixels(self, i, boxes):
        """The studio's boxes ([0, 1] of the letterboxed square) in pixels of
        the image file: what an annotation export needs."""
        nw, nh, padw, padh = self._letterbox(i)
        h0, w0 = self.labels[i]["shape"]
        xyxy = np.asarray(boxes, dtype=np.float64).reshape(-1, 4) * self.imgsz
        xyxy[:, [0, 2]] = ((xyxy[:, [0, 2]] - padw) * w0 / nw).clip(0, w0)
        xyxy[:, [1, 3]] = ((xyxy[:, [1, 3]] - padh) * h0 / nh).clip(0, h0)
        return xyxy

    def fast_get_label(self, i):
        """No-image-decode label access for WL ledger init.

        PIL fallback when `lab["shape"]` is missing (memoized for next call)."""
        lab = self.labels[i]
        nw, nh, padw, padh = self._letterbox(i)
        new = self.imgsz
        xyxy = xywhn2xyxy(lab["bboxes"], w=nw, h=nh, padw=padw, padh=padh) / float(new)
        target = _to_six_col(xyxy, lab["cls"])
        return None, str(i), target, {"img_path": lab["im_file"], "cls": lab["cls"]}

    def get_items(self, i, include_metadata=False, include_labels=False, include_images=False):
        data = super().__getitem__(i)
        image = data["img"] if include_images else None
        metadata = (
            {"img_path": data["im_file"], "cls": data["cls"], "batch": data}
            if include_metadata else {}
        )
        labels = None
        if include_labels:
            xyxy = xywh2xyxy(data["bboxes"])
            xyxy_np = (
                xyxy.detach().cpu().numpy().astype(np.float32)
                if hasattr(xyxy, "detach")
                else np.asarray(xyxy, dtype=np.float32)
            )
            labels = _to_six_col(xyxy_np, np.asarray(data["cls"]))
        return image, str(i), labels, metadata


class WLAwareSegmentationDataset(WLAwareDataset):
    """YOLO segmentation dataset that speaks WL's preview protocol.

    The parent `WLAwareDataset` already extracts the per-instance bboxes that
    YOLO segmentation labels carry (`lab["bboxes"]` / `data["bboxes"]`), and
    the full UL sample dict — masks included — rides through
    `metadata["batch"]` untouched, so `wl_ul_dict_collate` -> UL's own
    `collate_fn` still assembles the `masks` tensor the segmentation loss
    needs. We therefore only need to (a) keep the segmentation dataset build
    flags intact (this class is assigned onto an already-built segment dataset
    via ``dataset.__class__ = WLAwareSegmentationDataset``, which preserves
    ``use_segments`` / ``task``), and (b) advertise the task.

    Studio tracks and renders these runs at the **bbox** level (the per-sample
    signals and overlays are box-based), so `task_type` stays ``"detection"``
    — masks are trained on but not yet streamed to the grid. When per-sample
    mask signals/overlays land, flip this to ``"segmentation"``.
    """

    task_type = "detection"
