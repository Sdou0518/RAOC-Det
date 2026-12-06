"""Shared prediction features, COCO I/O, and evaluation for box calibration."""

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


EPS = 1e-6


def xywh_to_xyxy(boxes):
    boxes = np.asarray(boxes, dtype=np.float32)
    out = boxes.copy()
    out[..., 2] = boxes[..., 0] + boxes[..., 2]
    out[..., 3] = boxes[..., 1] + boxes[..., 3]
    return out


def xyxy_to_xywh(boxes):
    boxes = np.asarray(boxes, dtype=np.float32)
    out = boxes.copy()
    out[..., 2] = np.maximum(0.0, boxes[..., 2] - boxes[..., 0])
    out[..., 3] = np.maximum(0.0, boxes[..., 3] - boxes[..., 1])
    return out


def pairwise_iou(boxes1, boxes2):
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    boxes1 = boxes1.astype(np.float32)
    boxes2 = boxes2.astype(np.float32)
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[..., 0] * wh[..., 1]
    area1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    area2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])
    return inter / np.maximum(area1[:, None] + area2[None, :] - inter, EPS)


def logit_np(x):
    x = np.clip(x, 1e-5, 1.0 - 1e-5)
    return np.log(x / (1.0 - x))


def safe_float(value, default=0.0):
    try:
        value = float(value)
        if math.isfinite(value):
            return value
    except Exception:
        pass
    return default


def load_coco_annotations(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    images = {}
    for img in data.get("images", []):
        image_id = int(img["id"])
        images[image_id] = {
            "width": float(img.get("width", 1) or 1),
            "height": float(img.get("height", 1) or 1),
            "file_name": img.get("file_name", ""),
        }

    gt_by_key = defaultdict(list)
    for ann in data.get("annotations", []):
        if int(ann.get("iscrowd", 0)):
            continue
        bbox = ann.get("bbox", None)
        if bbox is None or len(bbox) != 4:
            continue
        if bbox[2] <= 0 or bbox[3] <= 0:
            continue
        key = (int(ann["image_id"]), int(ann.get("category_id", 0)))
        gt_by_key[key].append(bbox)

    gt_by_key = {k: xywh_to_xyxy(v) for k, v in gt_by_key.items()}
    return images, gt_by_key


def load_predictions(path):
    preds = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for det in preds:
        bbox = det.get("bbox", None)
        if bbox is None or len(bbox) != 4:
            continue
        score = safe_float(det.get("score", 0.0))
        if bbox[2] <= 0 or bbox[3] <= 0 or score <= 0:
            continue
        item = dict(det)
        # Diagnostic exporters may include oracle_iou for analysis.  Never use
        # or propagate it here, so the reranker cannot accidentally depend on GT.
        item.pop("oracle_iou", None)
        item["image_id"] = int(item["image_id"])
        item["category_id"] = int(item.get("category_id", 0))
        item["bbox"] = [float(v) for v in bbox]
        item["score"] = score
        out.append(item)
    return out


def select_predictions(preds, score_thr, topk_per_image):
    per_image = defaultdict(list)
    for det in preds:
        if float(det["score"]) >= score_thr:
            per_image[int(det["image_id"])].append(det)

    selected = []
    for image_id in sorted(per_image):
        dets = sorted(per_image[image_id], key=lambda d: float(d["score"]), reverse=True)
        if topk_per_image > 0:
            dets = dets[:topk_per_image]
        selected.extend(dets)
    return selected


def image_size(images, image_id):
    info = images.get(int(image_id), {})
    return max(float(info.get("width", 1.0)), 1.0), max(float(info.get("height", 1.0)), 1.0)


def box_iou_to_vote(box, vote_box):
    return float(pairwise_iou(box[None, :], vote_box[None, :])[0, 0])


def vote_features(boxes, scores, ious, idx, thr):
    mask = ious[idx] >= thr
    mask[idx] = True
    inds = np.where(mask)[0]
    if inds.size == 0:
        return [0.0, 0.0, 0.0]

    weights = np.maximum(scores[inds], EPS)
    vote_box = (boxes[inds] * weights[:, None]).sum(axis=0) / weights.sum()
    iou_to_vote = box_iou_to_vote(boxes[idx], vote_box)

    box = boxes[idx]
    bw = max(float(box[2] - box[0]), 1.0)
    bh = max(float(box[3] - box[1]), 1.0)
    diag = max(math.sqrt(bw * bw + bh * bh), 1.0)
    cx = 0.5 * (box[0] + box[2])
    cy = 0.5 * (box[1] + box[3])
    vcx = 0.5 * (vote_box[0] + vote_box[2])
    vcy = 0.5 * (vote_box[1] + vote_box[3])
    center_shift = math.sqrt((cx - vcx) ** 2 + (cy - vcy) ** 2) / diag

    vw = max(float(vote_box[2] - vote_box[0]), 1.0)
    vh = max(float(vote_box[3] - vote_box[1]), 1.0)
    size_delta = abs(math.log(vw / bw)) + abs(math.log(vh / bh))
    return [iou_to_vote, center_shift, size_delta]


FEATURE_NAMES = [
    "score",
    "score_logit",
    "score_sqrt",
    "score_sq",
    "cx_norm",
    "cy_norm",
    "w_norm",
    "h_norm",
    "area_norm",
    "area_sqrt",
    "log_area_norm",
    "log_aspect",
    "rank_frac",
    "inv_rank",
    "group_log",
    "score_over_top",
    "score_gap_top",
    "score_mean",
    "score_std",
    "score_z",
    "max_iou_other",
    "weighted_iou_other",
    "mean_iou_other",
    "higher_max_iou",
    "higher_score_max",
    "higher_score_gap",
    "count_iou_030",
    "score_sum_iou_030",
    "count_iou_050",
    "score_sum_iou_050",
    "count_iou_070",
    "score_sum_iou_070",
    "vote050_iou",
    "vote050_shift",
    "vote050_size_delta",
    "vote060_iou",
    "vote060_shift",
    "vote060_size_delta",
    "cls_score_raw",
    "quality_score_raw",
    "quality_sqrt",
    "quality_sq",
    "quality_pow4",
    "score_times_quality",
    "cls_times_quality",
    "cls_times_quality_sq",
    "query_index_norm",
    "inv_query_index",
]


def build_feature_matrix(preds, images):
    groups = defaultdict(list)
    boxes_xyxy = xywh_to_xyxy([d["bbox"] for d in preds]) if preds else np.zeros((0, 4), dtype=np.float32)
    scores_all = np.asarray([float(d["score"]) for d in preds], dtype=np.float32)
    cls_scores_all = np.asarray(
        [safe_float(d.get("cls_score", d.get("score_before_rerank", d["score"]))) for d in preds],
        dtype=np.float32,
    )
    quality_all = np.asarray([safe_float(d.get("quality_score", 1.0), 1.0) for d in preds], dtype=np.float32)
    query_index_all = np.asarray([safe_float(d.get("query_index", -1.0), -1.0) for d in preds], dtype=np.float32)
    for idx, det in enumerate(preds):
        key = (int(det["image_id"]), int(det.get("category_id", 0)))
        groups[key].append(idx)

    x = np.zeros((len(preds), len(FEATURE_NAMES)), dtype=np.float32)
    for (image_id, _), inds_list in groups.items():
        inds = np.asarray(inds_list, dtype=np.int64)
        boxes = boxes_xyxy[inds]
        scores = scores_all[inds]
        cls_scores = cls_scores_all[inds]
        qualities = np.clip(quality_all[inds], EPS, 1.0)
        query_indices = query_index_all[inds]
        width, height = image_size(images, image_id)
        n = len(inds)
        if n == 0:
            continue
        max_query_index = float(query_indices[query_indices >= 0].max()) if np.any(query_indices >= 0) else float(max(n - 1, 1))
        max_query_index = max(max_query_index, 1.0)

        order = np.argsort(-scores)
        ranks = np.empty(n, dtype=np.float32)
        ranks[order] = np.arange(n, dtype=np.float32)
        top_score = max(float(scores[order[0]]), EPS)
        score_mean = float(scores.mean())
        score_std = float(scores.std() + EPS)
        ious = pairwise_iou(boxes, boxes)
        np.fill_diagonal(ious, 0.0)
        score_sum = max(float(scores.sum()), EPS)
        higher_score = scores[None, :] > scores[:, None]
        higher_ious = np.where(higher_score, ious, 0.0)
        higher_max = higher_ious.max(axis=1) if n > 1 else np.zeros((n,), dtype=np.float32)
        higher_score_vals = np.where(higher_score, scores[None, :], -1.0)
        higher_score_max = higher_score_vals.max(axis=1) if n > 1 else np.full((n,), -1.0, dtype=np.float32)
        higher_score_max = np.maximum(higher_score_max, 0.0)

        weighted_iou = (ious * scores[None, :]).sum(axis=1) / score_sum
        mean_iou = ious.sum(axis=1) / max(n - 1, 1)
        max_iou = ious.max(axis=1) if n > 1 else np.zeros((n,), dtype=np.float32)

        for local_idx, global_idx in enumerate(inds):
            box = boxes[local_idx]
            bw = max(float(box[2] - box[0]), 1.0)
            bh = max(float(box[3] - box[1]), 1.0)
            cx = 0.5 * (box[0] + box[2])
            cy = 0.5 * (box[1] + box[3])
            area_norm = max((bw * bh) / max(width * height, 1.0), EPS)
            score = float(scores[local_idx])
            cls_score = float(np.clip(cls_scores[local_idx], EPS, 1.0))
            quality = float(np.clip(qualities[local_idx], EPS, 1.0))
            query_index = float(query_indices[local_idx])
            if query_index < 0:
                query_index = float(ranks[local_idx])

            feats = [
                score,
                logit_np(score) / 8.0,
                math.sqrt(max(score, 0.0)),
                score * score,
                cx / width,
                cy / height,
                bw / width,
                bh / height,
                area_norm,
                math.sqrt(area_norm),
                math.log(area_norm + EPS),
                math.log((bw + EPS) / (bh + EPS)),
                float(ranks[local_idx]) / max(n - 1, 1),
                1.0 / (1.0 + float(ranks[local_idx])),
                math.log1p(n) / 8.0,
                score / top_score,
                top_score - score,
                score_mean,
                score_std,
                (score - score_mean) / score_std,
                float(max_iou[local_idx]),
                float(weighted_iou[local_idx]),
                float(mean_iou[local_idx]),
                float(higher_max[local_idx]),
                float(higher_score_max[local_idx]),
                max(float(higher_score_max[local_idx]) - score, 0.0),
            ]

            for thr in (0.30, 0.50, 0.70):
                mask = ious[local_idx] >= thr
                feats.append(math.log1p(float(mask.sum())) / math.log1p(max(n, 1)))
                feats.append(float(scores[mask].sum() / score_sum))

            feats.extend(vote_features(boxes, scores, ious, local_idx, 0.50))
            feats.extend(vote_features(boxes, scores, ious, local_idx, 0.60))
            feats.extend([
                cls_score,
                quality,
                math.sqrt(quality),
                quality * quality,
                quality ** 4,
                score * quality,
                cls_score * quality,
                cls_score * quality * quality,
                query_index / max_query_index,
                1.0 / (1.0 + query_index),
            ])
            x[int(global_idx)] = np.asarray(feats, dtype=np.float32)

    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x


def run_coco_eval(ann_json, pred_json):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_gt = COCO(str(ann_json))
    coco_dt = coco_gt.loadRes(str(pred_json))
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    stats = evaluator.stats
    return {
        "AP": float(stats[0]),
        "AP50": float(stats[1]),
        "AP75": float(stats[2]),
        "APs": float(stats[3]),
        "APm": float(stats[4]),
        "APl": float(stats[5]),
    }


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f)


TRAIN_PREDS_CACHE = []


