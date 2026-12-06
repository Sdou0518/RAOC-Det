#!/usr/bin/env python3
"""Diagnose whether the learned quality head tracks oracle IoU.#这个脚本用来诊断质量头学到的 quality_score 是否真的和 oracle IoU 一致。
#这里的 oracle IoU 指的是：预测框和 GT 框实际算出来的 IoU

This script exports per-detection class score, predicted quality score, final
score, and validation oracle IoU. It also sweeps score = cls * quality^p so we
can separate "wrong power" from "quality is not predictive enough".
"""#说明这个脚本会导出：分类分数 cls_score、质量分数 quality_score、最终分数 score、验证用 oracle_iou。还会扫描：score = cls_score * quality_score^p。这样可以判断：是 p 选得不合适，还是 quality_score 本身没学好。

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision


#加载模块二 checkpoint-> 跑 train/test 图像-> 导出每个候选框的 bbox、cls_score、quality_score-> 根据不同 p 生成 predictions_power_*.json-> 顺便算 AP 和 quality 与 IoU 的相关性

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


EPS = 1e-9

#框格式转换
def xywh_to_xyxy(boxes): #定义一个函数，把 COCO 格式框转成普通 IoU 计算格式。
    boxes = np.asarray(boxes, dtype=np.float32)  #把输入转成 numpy 数组，并用 float32 类型。
    out = boxes.copy() #复制一份，避免直接修改原始数据。
    out[..., 2] = boxes[..., 0] + boxes[..., 2]
    out[..., 3] = boxes[..., 1] + boxes[..., 3]
    return out


def xyxy_to_xywh(boxes): #定义反向转换函数。把：x1, y1, x2, y2转成：x, y, w, h。COCO 评估需要 xywh 格式，所以保存 JSON 时会用到。
    boxes = np.asarray(boxes, dtype=np.float32)
    out = boxes.copy()
    out[..., 2] = np.maximum(0.0, boxes[..., 2] - boxes[..., 0])
    out[..., 3] = np.maximum(0.0, boxes[..., 3] - boxes[..., 1])
    return out

#计算 IoU
def pairwise_iou(boxes1, boxes2): #定义两组框之间两两 IoU 的函数。输入：boxes1: N 个框，boxes2: M 个框 输出：N x M 的 IoU 矩阵
    if len(boxes1) == 0 or len(boxes2) == 0: #如果任何一组框为空，就没法算 IoU。
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32) #返回一个全 0 的矩阵，形状仍然保持正确。
    boxes1 = boxes1.astype(np.float32) #确保两组框都是 float32。
    boxes2 = boxes2.astype(np.float32)
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2]) #计算交集左上角坐标。lt 是 left-top 的意思。boxes1[:, None, :2] -> [N, 1, 2]boxes2[None, :, :2] -> [1, M, 2]最后得到：[N, M, 2]也就是每个 boxes1 和每个 boxes2 的交集左上角。
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:]) #计算交集右下角坐标。
    wh = np.maximum(0.0, rb - lt) #计算交集宽高。 如果两个框没有重叠，rb - lt 可能是负数，所以用 maximum(0) 截断。
    inter = wh[..., 0] * wh[..., 1] #交集面积：
    area1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1]) #计算 boxes1 每个框的面积。area = (x2 - x1) * (y2 - y1)
    area2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1]) #计算 boxes2 每个框的面积。
    return inter / np.maximum(area1[:, None] + area2[None, :] - inter, EPS) #计算 IoU：IoU = 交集 / 并集,并集 = area1 + area2 - 交集,EPS 是防止分母为 0。这个函数后面用于：给预测框计算 oracle_iou,判断 quality_score 是否真的和真实 IoU 对齐

#保存 JSON
def save_json(path, data):
    path = Path(path) #定义保存 JSON 的函数。把路径转成 Path 对象，方便处理目录。
    path.parent.mkdir(parents=True, exist_ok=True) #创建父目录。如果目录不存在，就自动创建。parents=True 表示多级目录一起创建。exist_ok=True 表示目录已经存在也不报错。
    with path.open("w", encoding="utf-8") as f: #用 UTF-8 编码打开文件，准备写入。
        json.dump(data, f) #把 Python 数据写成 JSON 文件。

#读取 GT
def load_gt_by_key(ann_json): #定义一个函数，用来读取 COCO 标注里的 GT 框。
    data = json.loads(Path(ann_json).read_text(encoding="utf-8")) #读取标注 JSON 文件，并解析成 Python 字典。
    gt_by_key = defaultdict(list) #创建一个字典，用来按 (image_id, category_id) 存 GT 框。
    for ann in data.get("annotations", []): #遍历所有标注框。
        if int(ann.get("iscrowd", 0)): #如果是 crowd 标注，就跳过。COCO 评估里 crowd 框通常特殊处理，这里诊断不使用它。
            continue
        bbox = ann.get("bbox") #取出 bbox。
        if bbox is None or len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0: #过滤非法框。如果 bbox 不存在、长度不是 4、宽高小于等于 0，就跳过。
            continue
        key = (int(ann["image_id"]), int(ann.get("category_id", 0))) #构造 key。比如(image_id=123, category_id=0)，这样后面可以只拿同一张图同一类别的 GT 去匹配预测框。
        gt_by_key[key].append([float(v) for v in bbox]) #把这个 GT 框加入对应 key 的列表里。
    return {k: xywh_to_xyxy(v) for k, v in gt_by_key.items()} #返回 GT 字典，但会把每组 GT 框从 xywh 转成 xyxy。

#COCO AP 评估开头
def run_coco_eval(ann_json, pred_json): #定义一个函数，用 COCO 官方评估方式计算 AP。
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_gt = COCO(str(ann_json)) #读取 GT 标注。
    preds = json.loads(Path(pred_json).read_text(encoding="utf-8")) #读取预测结果 JSON。
    coco_dt = coco_gt.loadRes(str(pred_json)) if preds else coco_gt.loadRes([])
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


def corrcoef(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2 or np.std(x) < EPS or np.std(y) < EPS:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def rankdata(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    i = 0
    while i < values.size:
        j = i + 1
        while j < values.size and values[order[j]] == values[order[i]]:
            j += 1
        rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = rank
        i = j
    return ranks


def spearman(x, y):
    if len(x) < 2:
        return 0.0
    return corrcoef(rankdata(x), rankdata(y))


def compute_oracle_iou(items, gt_by_key):
    qualities = np.zeros((len(items),), dtype=np.float32)
    for idx, det in enumerate(items):
        key = (int(det["image_id"]), int(det["category_id"]))
        gt_boxes = gt_by_key.get(key)
        if gt_boxes is None or len(gt_boxes) == 0:
            continue
        pred_box = xywh_to_xyxy([det["bbox"]])
        qualities[idx] = float(pairwise_iou(pred_box, gt_boxes).max())
    return qualities


def parse_powers(text):
    out = []
    for item in text.split(","):
        item = item.strip()
        if item:
            out.append(float(item))
    return out


def get_default_power(postprocessor):
    if getattr(postprocessor, "use_quality_score", False):
        return float(getattr(postprocessor, "quality_score_power", 1.0))
    return 0.0


def quality_from_logits(quality_logits, postprocessor):
    if quality_logits.dim() == 3 and quality_logits.shape[-1] > 1:
        prob = F.softmax(quality_logits, dim=-1)
        bins = getattr(postprocessor, "quality_score_bins", None)
        if bins is None:
            centers = torch.linspace(
                0.0, 1.0, quality_logits.shape[-1],
                device=quality_logits.device,
                dtype=quality_logits.dtype,
            )
        else:
            centers = torch.tensor(bins, device=quality_logits.device, dtype=quality_logits.dtype)
            if centers.numel() != quality_logits.shape[-1]:
                centers = torch.linspace(
                    0.0, 1.0, quality_logits.shape[-1],
                    device=quality_logits.device,
                    dtype=quality_logits.dtype,
                )
        quality = (prob * centers.view(1, 1, -1)).sum(dim=-1)
        mode = str(getattr(postprocessor, "quality_score_mode", "expected_iou")).lower()
        if mode in ("tail", "tail_expected", "expected_tail"):
            thr = float(getattr(postprocessor, "quality_score_tail_threshold", 0.75))
            quality = quality * prob[..., centers >= thr].sum(dim=-1)
        elif mode in ("tail_prob", "prob_tail"):
            thr = float(getattr(postprocessor, "quality_score_tail_threshold", 0.75))
            quality = prob[..., centers >= thr].sum(dim=-1)
        return quality
    quality = F.sigmoid(quality_logits)
    if quality.dim() == 3:
        quality = quality.squeeze(-1)
    return quality


def detections_from_candidates(candidates, power, final_topk, score_thr):
    per_image = defaultdict(list)
    for cand in candidates:
        q = max(float(cand.get("quality_score", 1.0)), EPS)
        score = float(cand["cls_score"]) * (q ** float(power))
        if score < score_thr:
            continue
        item = {
            "image_id": int(cand["image_id"]),
            "category_id": int(cand["category_id"]),
            "bbox": [float(v) for v in cand["bbox"]],
            "score": float(np.clip(score, EPS, 1.0)),
            "cls_score": float(cand["cls_score"]),
            "quality_score": float(cand.get("quality_score", 1.0)),
            "query_index": int(cand["query_index"]),
        }
        per_image[item["image_id"]].append(item)

    out = []
    for image_id in sorted(per_image):
        dets = sorted(per_image[image_id], key=lambda d: float(d["score"]), reverse=True)
        if final_topk > 0:
            dets = dets[:final_topk]
        out.extend(dets)
    return out


def add_oracle_iou(items, gt_by_key):
    oracle = compute_oracle_iou(items, gt_by_key)
    for item, quality in zip(items, oracle):
        item["oracle_iou"] = float(quality)
    return oracle


def summarize_alignment(items):
    if not items:
        return {
            "detections": 0,
            "pearson_quality_iou": 0.0,
            "spearman_quality_iou": 0.0,
            "pearson_cls_iou": 0.0,
            "spearman_cls_iou": 0.0,
            "pearson_final_iou": 0.0,
            "spearman_final_iou": 0.0,
            "mean_quality": 0.0,
            "mean_iou": 0.0,
        }
    q = np.asarray([float(d["quality_score"]) for d in items], dtype=np.float32)
    cls = np.asarray([float(d["cls_score"]) for d in items], dtype=np.float32)
    score = np.asarray([float(d["score"]) for d in items], dtype=np.float32)
    iou = np.asarray([float(d["oracle_iou"]) for d in items], dtype=np.float32)
    return {
        "detections": len(items),
        "pearson_quality_iou": corrcoef(q, iou),
        "spearman_quality_iou": spearman(q, iou),
        "pearson_cls_iou": corrcoef(cls, iou),
        "spearman_cls_iou": spearman(cls, iou),
        "pearson_final_iou": corrcoef(score, iou),
        "spearman_final_iou": spearman(score, iou),
        "mean_quality": float(np.mean(q)),
        "mean_iou": float(np.mean(iou)),
    }


def write_rows(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def bin_by_iou(items):
    bins = [
        ("[0,0.3)", 0.0, 0.3),
        ("[0.3,0.5)", 0.3, 0.5),
        ("[0.5,0.75)", 0.5, 0.75),
        ("[0.75,0.9)", 0.75, 0.9),
        ("[0.9,1.0]", 0.9, 1.000001),
    ]
    rows = []
    for name, lo, hi in bins:
        subset = [d for d in items if lo <= float(d["oracle_iou"]) < hi]
        if subset:
            rows.append({
                "bin": name,
                "count": len(subset),
                "mean_iou": float(np.mean([float(d["oracle_iou"]) for d in subset])),
                "mean_quality": float(np.mean([float(d["quality_score"]) for d in subset])),
                "mean_cls_score": float(np.mean([float(d["cls_score"]) for d in subset])),
                "mean_final_score": float(np.mean([float(d["score"]) for d in subset])),
            })
        else:
            rows.append({
                "bin": name,
                "count": 0,
                "mean_iou": 0.0,
                "mean_quality": 0.0,
                "mean_cls_score": 0.0,
                "mean_final_score": 0.0,
            })
    return rows


def bin_by_quality_quantile(items, num_bins=10):
    if not items:
        return []
    q = np.asarray([float(d["quality_score"]) for d in items], dtype=np.float32)
    edges = np.quantile(q, np.linspace(0.0, 1.0, num_bins + 1))
    rows = []
    for i in range(num_bins):
        lo = float(edges[i])
        hi = float(edges[i + 1])
        if i == num_bins - 1:
            subset = [d for d in items if lo <= float(d["quality_score"]) <= hi]
        else:
            subset = [d for d in items if lo <= float(d["quality_score"]) < hi]
        if not subset:
            continue
        ious = np.asarray([float(d["oracle_iou"]) for d in subset], dtype=np.float32)
        rows.append({
            "qbin": i,
            "quality_min": lo,
            "quality_max": hi,
            "count": len(subset),
            "mean_quality": float(np.mean([float(d["quality_score"]) for d in subset])),
            "mean_iou": float(np.mean(ious)),
            "iou_ge_50": float(np.mean(ious >= 0.50)),
            "iou_ge_75": float(np.mean(ious >= 0.75)),
        })
    return rows


@torch.no_grad()
def export_candidates(args):
    from src.core import YAMLConfig
    from src.solver import TASKS
    import src.misc.dist as dist

    dist.init_distributed()
    cfg = YAMLConfig(
        args.config,
        config_profile=f'export_{args.split}',
        resume=args.resume,
        tuning=args.tuning,
        use_amp=False,
        output_dir=args.out_dir,
    )
    configured_ann = cfg.yaml_cfg['val_dataloader']['dataset']['ann_file']
    if Path(args.ann_json).resolve() != Path(configured_ann).resolve():
        raise ValueError(
            f'--ann-json must match the selected split: {configured_ann}. '
            'Check --split and the dataset configuration.'
        )
    solver = TASKS[cfg.yaml_cfg["task"]](cfg)
    solver.eval()

    model = solver.ema.module if solver.ema else solver.model
    model.eval()
    postprocessor = solver.postprocessor
    device = solver.device
    num_classes = int(getattr(postprocessor, "num_classes", 1))

    candidates = []
    for batch in solver.val_dataloader:
        if len(batch) == 3:
            samples, samples_rgb, targets = batch
            samples = samples.to(device)
            samples_rgb = samples_rgb.to(device)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            outputs = model(samples, samples_rgb)
        else:
            samples, targets = batch
            samples = samples.to(device)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            outputs = model(samples)

        logits = outputs["pred_logits"]
        pred_boxes = outputs["pred_boxes"]
        cls_scores = F.sigmoid(logits)
        if "pred_quality_logits" in outputs:
            quality = quality_from_logits(outputs["pred_quality_logits"], postprocessor)
        else:
            quality = torch.ones(cls_scores.shape[:2], device=cls_scores.device, dtype=cls_scores.dtype)

        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        boxes_xyxy = torchvision.ops.box_convert(pred_boxes, in_fmt="cxcywh", out_fmt="xyxy")
        boxes_xyxy = boxes_xyxy * orig_target_sizes.repeat(1, 2).unsqueeze(1)

        boxes_np = boxes_xyxy.detach().cpu().numpy().astype(np.float32)
        cls_np = cls_scores.detach().cpu().numpy().astype(np.float32)
        q_np = quality.detach().cpu().numpy().astype(np.float32)

        for b, target in enumerate(targets):
            image_id = int(target["image_id"].detach().cpu().item())
            boxes_xywh = xyxy_to_xywh(boxes_np[b])
            for query_idx in range(boxes_xywh.shape[0]):
                box = boxes_xywh[query_idx]
                if box[2] <= 0 or box[3] <= 0:
                    continue
                for label in range(num_classes):
                    candidates.append({
                        "image_id": image_id,
                        "category_id": int(label),
                        "bbox": [float(v) for v in box],
                        "cls_score": float(cls_np[b, query_idx, label]),
                        "quality_score": float(q_np[b, query_idx]),
                        "query_index": int(query_idx),
                    })

    return candidates, get_default_power(postprocessor)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test",
                        help="Dataset split to export from a unified configuration.")
    parser.add_argument("--resume", "-r", default="")
    parser.add_argument("--tuning", "-t", default="")
    parser.add_argument("--ann-json", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--score-thr", type=float, default=0.0)
    parser.add_argument("--final-topk", type=int, default=300)
    parser.add_argument("--powers", default="0,0.5,1,1.5,2,2.5,3,3.5,4,5")
    parser.add_argument("--candidates-only", action="store_true",
                        help="Export predictions without metric sweeps or ground-truth diagnostics.")
    args = parser.parse_args()

    if bool(args.resume) and bool(args.tuning):
        raise ValueError("Use only one of --resume or --tuning.")
    if not (args.resume or args.tuning):
        raise ValueError("Need --resume or --tuning.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates, default_power = export_candidates(args)
    print(f"exported candidates: {len(candidates)}")
    print(f"default postprocessor quality power: {default_power}")
    save_json(out_dir / "candidates_with_cls_quality.json", candidates)

    if args.candidates_only:
        save_json(out_dir / "predictions_power_0.json",
                  detections_from_candidates(candidates, 0.0, args.final_topk, args.score_thr))
        return

    gt_by_key = load_gt_by_key(args.ann_json)
    powers = parse_powers(args.powers)
    if default_power not in powers:
        powers.append(default_power)
        powers = sorted(powers)

    power_rows = []
    analysis_items = None
    for power in powers:
        dets = detections_from_candidates(candidates, power, args.final_topk, args.score_thr)
        add_oracle_iou(dets, gt_by_key)
        out_json = out_dir / f"predictions_power_{power:g}.json"
        save_json(out_json, dets)
        row = {
            "power": power,
            "detections": len(dets),
            "json": str(out_json),
            **summarize_alignment(dets),
        }
        row.update(run_coco_eval(args.ann_json, out_json))
        power_rows.append(row)
        if abs(float(power) - float(default_power)) < 1e-9:
            analysis_items = dets

    if analysis_items is None:
        analysis_items = detections_from_candidates(candidates, default_power, args.final_topk, args.score_thr)
        add_oracle_iou(analysis_items, gt_by_key)

    save_json(out_dir / "detections_default_power_with_quality_iou.json", analysis_items)
    alignment = summarize_alignment(analysis_items)
    write_rows(out_dir / "power_sweep.csv", power_rows)
    write_rows(out_dir / "iou_bins_default_power.csv", bin_by_iou(analysis_items))
    write_rows(out_dir / "quality_quantile_bins_default_power.csv", bin_by_quality_quantile(analysis_items))

    print("\n=== Quality alignment at default power ===")
    print(
        f"detections={alignment['detections']} "
        f"q-vs-iou pearson={alignment['pearson_quality_iou']:.4f} "
        f"spearman={alignment['spearman_quality_iou']:.4f} "
        f"score-vs-iou spearman={alignment['spearman_final_iou']:.4f}"
    )

    print("\n=== Power sweep ===")
    for row in power_rows:
        print(
            f"p={row['power']:>4g} AP={row['AP']:.4f} AP75={row['AP75']:.4f} "
            f"APs={row['APs']:.4f} APm={row['APm']:.4f} "
            f"spearman(q,iou)={row['spearman_quality_iou']:.4f}"
        )

    print(f"\nsummary files: {out_dir}")


if __name__ == "__main__":
    main()
