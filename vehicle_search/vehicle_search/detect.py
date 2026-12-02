"""Vehicle detection on every frame of a camera: YOLO26x (ultralytics) or RT-DETRv2-R50 (Hugging Face transformers).

Frames are decoded in order and passed to the detector in batches of `batch` consecutive frames. Output per camera: rows
[frame, x, y, w, h, score, cls] (float32, top-left corner and size in pixels, cls = the model's class id).
"""
import os

import numpy as np

from . import cache, config, dataset

VERSION = 2  # part of the detections cache key: bump when the logic of this stage changes
DETECTORS = {
    # COCO car / bus / truck = classes 2, 5, 7
    "yolo26x": dict(weights="weights/yolo26x.pt", imgsz=640, score=0.1, classes=[2, 5, 7], fp16=True, batch=8, device="auto"),
    "rtdetrv2_r50": dict(repo="PekingU/rtdetr_v2_r50vd", revision="282494075698cab9faa1096ae26856890030c817", score=0.1,
                         labels=["car", "bus", "truck"], fp16=True, batch=8, device="auto"),
}


def resolve(section):
    """-> (resolved settings, weights path or None). The resolved settings identify the detections (cache key, manifest);
    fp16 applies on CUDA only."""
    cfg = config.component(section, DETECTORS)
    cfg["device"] = config.resolve_device(cfg["device"])
    cfg["fp16"] = bool(cfg["fp16"] and cfg["device"].startswith("cuda"))
    if cfg["name"] == "yolo26x":
        import ultralytics
        from ultralytics.utils.downloads import attempt_download_asset

        path = config.project_path(cfg["weights"])
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            attempt_download_asset(path)  # official ultralytics release asset of that file name
            if not os.path.exists(path):
                raise FileNotFoundError(f"detector weights {path} not found and not downloadable")
        cfg.update(weights=os.path.basename(path), weights_sha256=cache.sha256_file(path), ultralytics=ultralytics.__version__)
        return cfg, path
    import transformers

    cfg["transformers"] = transformers.__version__
    return cfg, None


def provenance(cfg):
    if cfg["name"] == "yolo26x":
        return dict(name=cfg["name"], weights=cfg["weights"], sha256=cfg["weights_sha256"])
    return dict(name=cfg["name"], repo=cfg["repo"], revision=cfg["revision"])


def load(cfg, path):
    """-> fn(list of BGR frames) -> list of float32 arrays [n, 6] (x, y, w, h, score, cls)"""
    return _yolo(cfg, path) if cfg["name"] == "yolo26x" else _rtdetr(cfg)


def _yolo(cfg, path):
    from ultralytics import YOLO

    model = YOLO(path)

    def run(frames):
        out = []
        for r in model.predict(frames, imgsz=cfg["imgsz"], conf=cfg["score"], classes=cfg["classes"], quantize=16 if cfg["fp16"] else None,
                               device=cfg["device"], verbose=False):
            xyxy = r.boxes.xyxy.cpu().numpy()
            out.append(np.c_[xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2], r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()].astype(np.float32))
        return out
    return run


def _rtdetr(cfg):
    import cv2
    import torch
    from transformers import AutoImageProcessor, RTDetrV2ForObjectDetection

    dev, dtype = cfg["device"], torch.float16 if cfg["fp16"] else torch.float32
    proc = AutoImageProcessor.from_pretrained(cfg["repo"], revision=cfg["revision"])
    model = RTDetrV2ForObjectDetection.from_pretrained(cfg["repo"], revision=cfg["revision"]).to(dev, dtype).eval()
    keep = [int(i) for i, n in model.config.id2label.items() if n in cfg["labels"]]
    if len(keep) != len(cfg["labels"]):
        raise ValueError(f"labels {cfg['labels']} not all in the model's id2label")
    keep = torch.tensor(keep, device=dev)

    @torch.inference_mode()
    def run(frames):
        x = proc(images=[cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames], return_tensors="pt", device=dev)["pixel_values"]
        o = model(pixel_values=x.to(dev, dtype))
        out = []
        for (sc, lab, b, _), f in zip(select_queries(o.logits.float(), o.pred_boxes.float(), [f.shape[:2] for f in frames],
                                                     cfg["score"], keep), frames):
            b = b.cpu().numpy()
            b[:, [0, 2]] = b[:, [0, 2]].clip(0, f.shape[1])
            b[:, [1, 3]] = b[:, [1, 3]].clip(0, f.shape[0])
            out.append(np.c_[b[:, :2], b[:, 2:] - b[:, :2], sc.cpu().numpy(), lab.cpu().numpy()].astype(np.float32))
        return out
    return run


def select_queries(logits, pred_boxes, sizes, threshold, keep_labels):
    """RT-DETR post-processing of transformers' post_process_object_detection, with the query index kept: sigmoid scores,
    top-k over the flattened query x class scores with k = number of queries, label = index % classes,
    query = index // classes, boxes from relative (cx, cy, w, h) to absolute (x0, y0, x1, y1). Then the score threshold
    (score > threshold) and the label filter, and of each query only its highest-scoring remaining label: a query whose
    car and truck scores both pass would otherwise give the same box twice.
    logits [B, Q, C], pred_boxes [B, Q, 4], sizes [(height, width)] * B, keep_labels: tensor of class ids
    -> per image (scores, labels, boxes, queries), in decreasing score order"""
    import torch
    from transformers.image_transforms import center_to_corners_format

    boxes = center_to_corners_format(pred_boxes)
    img_h, img_w = torch.as_tensor(sizes).unbind(1)
    boxes = boxes * torch.stack([img_w, img_h, img_w, img_h], dim=1).to(boxes.device)[:, None, :]
    nq, nc = logits.shape[1], logits.shape[2]
    scores, index = torch.topk(torch.nn.functional.sigmoid(logits).flatten(1), nq, axis=-1)
    labels, queries = index % nc, index // nc
    boxes = boxes.gather(dim=1, index=queries.unsqueeze(-1).repeat(1, 1, boxes.shape[-1]))
    out = []
    for s, lab, b, q in zip(scores, labels, boxes, queries):
        m = (s > threshold) & torch.isin(lab, keep_labels.to(lab.device))
        s, lab, b, q = s[m], lab[m], b[m], q[m]
        first = np.sort(np.unique(q.cpu().numpy(), return_index=True)[1])  # scores are sorted: first = best label
        first = torch.as_tensor(first, device=q.device, dtype=torch.long)
        out.append((s[first], lab[first], b[first], q[first]))
    return out


def check_frames(frames):
    """frames: None (whole video) or (first, last), 1-based and inclusive."""
    if frames is not None and (int(frames[0]) < 1 or int(frames[1]) < int(frames[0])):
        raise ValueError(f"invalid frame range {tuple(frames)}: need 1 <= first <= last")


def detect_camera(run, video, expected, frames=None, batch=8):
    """expected: frames a full decode yields (dataset.expected_frames). Raises if decoding stops before
    min(last, expected), so that a truncated result is never cached.
    -> (rows [frame, x, y, w, h, score, cls] float32, (first, last) frame decoded)"""
    if expected < 1:
        raise ValueError(f"expected frame count of {video} must be at least 1, got {expected}")
    check_frames(frames)
    start, end = frames or (1, None)
    if start > expected:
        raise ValueError(f"frame range {start}-{end} starts after the last frame ({expected}) of {video}")
    rows, buf, last = [], [], start - 1

    def flush():
        for (f, _), d in zip(buf, run([b[1] for b in buf])):
            rows.append(np.c_[np.full(len(d), f, np.float32), d])
        buf.clear()

    for f, frame in dataset.iter_frames(video, start, end):
        buf.append((f, frame))
        last = f
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    need = expected if end is None else min(end, expected)
    if last < need:
        raise RuntimeError(f"decoding of {video} stopped at frame {last}, expected frames {start}-{need}")
    return (np.concatenate(rows) if rows else np.zeros((0, 7), np.float32)), (start, last)
