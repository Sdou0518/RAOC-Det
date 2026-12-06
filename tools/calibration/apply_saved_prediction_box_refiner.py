#!/usr/bin/env python3
"""Apply a validation-selected BoxRefiner checkpoint to one prediction JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from train_prediction_box_refiner import (
    BoxRefiner,
    apply_refinement,
    build_feature_matrix,
    load_coco_annotations,
    load_predictions,
    predict_delta,
    run_coco_eval,
    save_json,
    select_predictions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pred-json", required=True)
    parser.add_argument("--ann-json", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--blend", required=True, type=float)
    parser.add_argument("--refine-score-thr", required=True, type=float)
    parser.add_argument("--score-thr", type=float, default=None)
    parser.add_argument("--apply-topk", type=int, default=None)
    parser.add_argument("--final-topk", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eval", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu")
    saved = SimpleNamespace(**payload["args"])
    saved.device = args.device
    if args.score_thr is not None:
        saved.score_thr = args.score_thr
    if args.apply_topk is not None:
        saved.apply_topk = args.apply_topk
    if args.final_topk is not None:
        saved.final_topk = args.final_topk
    if args.batch_size is not None:
        saved.batch_size = args.batch_size

    mean = np.asarray(payload["mean"], dtype=np.float32)
    std = np.asarray(payload["std"], dtype=np.float32)
    model = BoxRefiner(
        len(mean),
        hidden_dim=int(saved.hidden_dim),
        dropout=float(saved.dropout),
    ).to(torch.device(saved.device))
    model.load_state_dict(payload["state_dict"])

    images, _ = load_coco_annotations(args.ann_json)
    raw = load_predictions(args.pred_json)
    predictions = select_predictions(raw, float(saved.score_thr), int(saved.apply_topk))
    features = build_feature_matrix(predictions, images)
    delta = predict_delta(
        model,
        features,
        mean,
        std,
        torch.device(saved.device),
        int(saved.batch_size),
    )
    refined = apply_refinement(
        predictions,
        images,
        delta,
        args.blend,
        args.refine_score_thr,
        saved,
    )

    output = Path(args.out_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, refined)
    metadata = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "pred_json": str(Path(args.pred_json).resolve()),
        "ann_json": str(Path(args.ann_json).resolve()),
        "out_json": str(output.resolve()),
        "blend": args.blend,
        "refine_score_thr": args.refine_score_thr,
        "detections": len(refined),
    }
    if args.eval:
        metadata.update(run_coco_eval(args.ann_json, output))
    with output.with_suffix(".meta.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
