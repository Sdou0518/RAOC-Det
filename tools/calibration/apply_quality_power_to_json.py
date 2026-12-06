#!/usr/bin/env python3
"""Apply query-quality score powers to an existing COCO prediction JSON.

This is useful for chaining box refinement and quality reranking:
1) box refiner changes bbox while preserving cls_score / quality_score fields;
2) this script recomputes score = cls_score * quality_score ** power.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


EPS = 1e-9

#读取已有预测 JSON
#根据 cls_score 和 quality_score 重新计算 score
#score = cls_score * quality_score^p
#然后每张图重新排序、截取 top-k、保存新 JSON   然后每张图重新排序、截取 top-k、保存新 JSON--->再做 p4 quality rerank

def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f)


def parse_powers(text):
    return [float(x) for x in str(text).split(",") if str(x).strip()]

#用来取一条检测结果的分类基础分数。
def base_score(det):
    if "cls_score" in det: #如果检测结果里有 cls_score 字段，就优先用它。
        return float(det["cls_score"]) #返回分类分数。这是最理想的情况，因为 cls_score 代表原始分类置信度。
    if "score_before_rerank" in det: #如果没有 cls_score，但有 score_before_rerank，就用这个字段。
        return float(det["score_before_rerank"]) #返回重排序之前的分数。
    return float(det["score"]) #如果前两个字段都没有，就退而求其次用当前 score。

#用来取一条检测结果的质量分数。
def quality_score(det):
    if "quality_score" in det: #如果检测结果里有 quality_score 字段，就用它。
        return float(det["quality_score"])
    if "pred_quality" in det:
        return float(det["pred_quality"]) #返回旧字段里的质量分数。
    return 1.0 #如果没有任何质量分数字段，就返回 1。 score = cls_score * 1 ** p 等于不改变原始分数。

#定义核心重排序函数。
def rerank(preds, power, final_topk):
    #preds 是预测结果列表。power 是质量分数幂指数，比如 4。final_topk 是每张图最多保留多少个框。
    per_image = defaultdict(list) #创建一个按图片 ID 分组的字典。
    for det in preds: #遍历每一个预测框。
        item = dict(det) #复制一份检测结果，避免直接改原始数据。
        cls = np.clip(base_score(item), EPS, 1.0) #取分类分数，并限制到 [EPS, 1.0]。如果分数太小，就设成 EPS；如果超过 1，就设成 1。
        quality = np.clip(quality_score(item), EPS, 1.0) #取质量分数，也限制到 [EPS, 1.0]。
        item["score_before_quality_power"] = float(item.get("score", cls)) #保存修改前的 score，方便后面分析。这个字段记录重排序前分数是多少。
        item["score"] = float(np.clip(cls * (quality ** float(power)), EPS, 1.0)) #重新计算最终检测分数：score = cls_score * quality_score ** power
        #质量分数越低，分数压得越狠。 质量分数越高，保留得越多。
        item["quality_power"] = float(power) #记录当前用了哪个 power。
        per_image[int(item["image_id"])].append(item) #把这条检测结果放到对应图片 ID 的列表里。

    out = []
    for image_id in sorted(per_image): #按图片 ID 遍历每张图。
        dets = sorted(per_image[image_id], key=lambda d: float(d["score"]), reverse=True) #把当前图片的预测框按照新的 score 从高到低排序。
        if final_topk > 0: #如果设置了每张图最多保留多少个框，就进入截断逻辑。
            dets = dets[:final_topk] #每张图只保留分数最高的前 final_topk 个框。
        out.extend(dets) #把当前图片保留下来的检测结果加入最终输出列表。
    return out #返回重排序后的预测结果。

#给一个预测 JSON 跑 COCO 风格 AP 评估，输出 AP、AP50、AP75、APs、APm、APl。
def run_coco_eval(ann_json, pred_json):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_gt = COCO(str(ann_json))
    preds = load_json(pred_json)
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

#定义保存 summary 表格的函数。
def write_summary(path, rows):
    keys = ["power", "AP", "AP50", "AP75", "APs", "APm", "APl", "detections", "json"]
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in keys})

#定义按照指定指标排序的函数。
def sort_rows_by_metric(rows, metric):
    missing = [row.get("json", "") for row in rows if metric not in row]
    if missing:
        raise ValueError(f"selection metric {metric!r} is missing from evaluated rows")
    return sorted(rows, key=lambda r: r[metric], reverse=True)

#读取预测 JSON，如果有 val，就先在 val 上选择最好的 power，然后用选好的 power 处理 pred-json，最后保存结果和 summary.csv
def main():
    parser = argparse.ArgumentParser() #创建命令行参数解析器。
    parser.add_argument("--pred-json", required=True) #指定要处理的预测 JSON。
    parser.add_argument("--ann-json", default="") #指定评估用的标注 JSON。
    parser.add_argument("--val-pred-json", default="")
    parser.add_argument("--val-ann-json", default="")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--powers", default="0,1,3,5,7")
    parser.add_argument("--final-topk", type=int, default=100)
    parser.add_argument("--select-metric", default="AP", choices=["AP", "AP50", "AP75", "APs", "APm", "APl"])
    args = parser.parse_args()  #读取命令行参数，并保存到 args 里。

    if bool(args.val_pred_json) != bool(args.val_ann_json): #检查验证集预测和验证集标注是否成对出现。
        raise ValueError("--val-pred-json and --val-ann-json must be provided together")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds = load_json(args.pred_json) #读取最终要处理的预测 JSON。
    stem = Path(args.pred_json).stem #取预测 JSON 文件名，不带后缀。

    powers = parse_powers(args.powers) #把命令行里的 power 字符串转成列表。
    if args.val_pred_json and args.val_ann_json: #如果传了验证集预测和验证集标注，就先在验证集上选 p。
        val_preds = load_json(args.val_pred_json)
        val_stem = Path(args.val_pred_json).stem
        val_rows = []
        for power in powers: #遍历所有候选 p 值。
            dets = rerank(val_preds, power, args.final_topk) #对验证集预测结果应用当前 power。也就是计算：score = cls_score * quality_score ** power 然后每张图重新排序并截取 top-k。
            out_json = out_dir / f"val_{val_stem}_quality_power_{power:g}.json"
            save_json(out_json, dets)
            row = {
                "power": power,
                "detections": len(dets), #记录当前输出预测框数量。
                "json": str(out_json), #记录当前输出 JSON 的路径。
            }
            row.update(run_coco_eval(args.val_ann_json, out_json)) #用验证集 GT 对当前 p 的预测结果进行 COCO 评估。评估结果包括 AP、AP50、AP75 等。row.update() 会把这些指标加入当前结果行。
            val_rows.append(row) #把当前 p 的验证集结果加入列表。
        val_rows = sort_rows_by_metric(val_rows, args.select_metric) #按照指定指标排序。默认按 AP 从高到低排。排序后，val_rows[0] 就是验证集上最好的 p。
        val_summary_path = out_dir / "val_summary.csv"
        write_summary(val_summary_path, val_rows)
        powers = [float(val_rows[0]["power"])]
        print(
            f"selected power on val by {args.select_metric}: "
            f"p={powers[0]:g} {args.select_metric}={val_rows[0][args.select_metric]:.4f}"
        )
        print(f"val summary: {val_summary_path}")

    rows = [] #创建最终结果列表。
    for power in powers: #遍历最终要应用的 p。如果前面用了 val 选 p，这里通常只有一个 p。如果没有 val，就会遍历命令行里给的所有 p。
        dets = rerank(preds, power, args.final_topk) #对最终预测 JSON 应用当前 p，重新计算分数、排序、截取 top-k。
        out_json = out_dir / f"{stem}_quality_power_{power:g}.json"
        save_json(out_json, dets)
        row = { #创建最终结果记录。
            "power": power,
            "detections": len(dets),
            "json": str(out_json),
        }
        if args.ann_json: #如果传了最终评估标注，就跑 COCO AP。
            row.update(run_coco_eval(args.ann_json, out_json))
        rows.append(row)

    if args.ann_json: #如果有 AP 评估结果，就进行排序。
        rows = sorted(rows, key=lambda r: r["AP"], reverse=True) #按 AP 从高到低排序。如果 val 已经选过 p，这里通常只有一行，所以排序没影响。
    summary_path = out_dir / "summary.csv" #设置最终 summary.csv 路径。
    write_summary(summary_path, rows)

    print("\n=== Quality power on refined boxes summary ===")
    for row in rows: #遍历最终结果。
        if "AP" in row: #如果这一行有 AP 指标，就打印详细指标。
            print(
                f"p={row['power']:>4g} AP={row['AP']:.4f} AP50={row['AP50']:.4f} "
                f"AP75={row['AP75']:.4f} APs={row['APs']:.4f} APm={row['APm']:.4f} "
                f"det={row['detections']}"
            )
        else:
            print(f"p={row['power']:>4g} det={row['detections']} json={row['json']}")
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()

# 1. 读取 pred-json
# 2. 读取候选 p 列表
# 3. 如果提供 val：
#       在 val 上测试每个 p
#       按 AP/AP75 等指标选最好的 p
#       后面只使用这个 p
# 4. 对最终 pred-json 应用选好的 p
# 5. 每张图按新 score 排序并保留 top-k
# 6. 如果提供 ann-json，就评估 AP
# 7. 保存 JSON 和 summary.csv