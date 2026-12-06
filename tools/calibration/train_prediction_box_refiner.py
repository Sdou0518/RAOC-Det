#!/usr/bin/env python3
"""Train a supervised box-delta refiner from COCO prediction JSON files.

Learn box corrections from training predictions matched to training ground
truth, then apply the fitted refiner to a separate prediction JSON.
"""

import argparse
import csv
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from prediction_utils import (
    build_feature_matrix, #把预测框的信息变成特征，例如分数、面积、质量分数等。
    load_coco_annotations, #读取 COCO 格式标注文件。
    load_predictions, #读取预测结果 JSON。
    pairwise_iou, #计算预测框和真实框之间的 IoU。
    run_coco_eval, #跑 COCO AP 评估。
    save_json, #保存预测 JSON。
    select_predictions, # Filter predictions by score and per-image count.
    xywh_to_xyxy, #把 COCO 的 [x, y, w, h] 转成 [x1, y1, x2, y2]
    xyxy_to_xywh, #把 [x1, y1, x2, y2] 转回 COCO 格式
)


EPS = 1e-6 #一个很小的数，防止除零或者 log(0) 这种数学错误。

#把框从 xyxy 格式转成 cxcywh 格式。为什么要转成中心点格式？因为修框时更适合学习“中心点偏移多少、宽高缩放多少”，比直接学习 x1,y1,x2,y2 更稳定。
def xyxy_to_cxcywh(boxes):
    boxes = np.asarray(boxes, dtype=np.float32)
    out = np.zeros_like(boxes, dtype=np.float32)
    out[..., 0] = (boxes[..., 0] + boxes[..., 2]) * 0.5
    out[..., 1] = (boxes[..., 1] + boxes[..., 3]) * 0.5
    out[..., 2] = np.maximum(1.0, boxes[..., 2] - boxes[..., 0])
    out[..., 3] = np.maximum(1.0, boxes[..., 3] - boxes[..., 1])
    return out

#反向转换函数，把 [cx, cy, w, h] 转回 [x1, y1, x2, y2]。这个函数后面用于“模型预测完修正量之后，把修正后的中心点格式转回真实检测框坐标”。
def cxcywh_to_xyxy(boxes):
    boxes = np.asarray(boxes, dtype=np.float32)
    out = np.zeros_like(boxes, dtype=np.float32)
    out[..., 0] = boxes[..., 0] - boxes[..., 2] * 0.5 #计算左上角 x1 = cx - w/2
    out[..., 1] = boxes[..., 1] - boxes[..., 3] * 0.5 #计算左上角 y1 = cy - h/2
    out[..., 2] = boxes[..., 0] + boxes[..., 2] * 0.5 #计算右下角 x2 = cx + w/2
    out[..., 3] = boxes[..., 1] + boxes[..., 3] * 0.5 #计算右下角 y2 = cy + h/2
    return out

#定义函数，拿某张图片的宽和高。这个函数后面用于防止修正后的框跑到图片外面。
def image_size(images, image_id):
    info = images.get(int(image_id), {}) #从 images 字典里按 image_id 找图片信息。
    return max(float(info.get("width", 1.0)), 1.0), max(float(info.get("height", 1.0)), 1.0) #返回图片宽度和高度。如果找不到，就默认 1，并且保证不会小于 1。

#定义函数，把框限制在图片范围内。
def clip_xyxy_to_image(boxes, images, image_ids):
    out = boxes.copy()
    for i, image_id in enumerate(image_ids):
        width, height = image_size(images, int(image_id))
        out[i, 0] = np.clip(out[i, 0], 0.0, width) #把 x1,y1,x2,y2 限制在 [0, width] 和 [0, height] 里面。
        out[i, 1] = np.clip(out[i, 1], 0.0, height)
        out[i, 2] = np.clip(out[i, 2], 0.0, width)
        out[i, 3] = np.clip(out[i, 3], 0.0, height)
        if out[i, 2] <= out[i, 0] + 1.0: #如果修正后宽度太小，就强行让宽度至少 1 像素。
            out[i, 2] = min(width, out[i, 0] + 1.0)
        if out[i, 3] <= out[i, 1] + 1.0: #如果修正后高度太小，就强行让高度至少 1 像素。
            out[i, 3] = min(height, out[i, 1] + 1.0)
    return out

#定义“预测框匹配真实框”的函数。
def match_predictions_to_gt(preds, gt_by_key):
    pred_boxes = xywh_to_xyxy([d["bbox"] for d in preds]) if preds else np.zeros((0, 4), dtype=np.float32) #把预测框从 COCO 的 [x,y,w,h] 转成 [x1,y1,x2,y2]。如果没有预测，就创建空数组。
    matched_gt = np.zeros_like(pred_boxes, dtype=np.float32) #创建 matched_gt，用于保存每个预测框匹配到的真实框。
    matched_iou = np.zeros((len(preds),), dtype=np.float32) #创建 matched_iou，用于保存每个预测框和最佳真实框的 IoU。
    grouped = defaultdict(list) #创建分组字典
    for idx, det in enumerate(preds): #把预测框按照 (image_id, category_id) 分组。也就是说，只会让同一张图、同一类别的预测框和真实框匹配。
        grouped[(int(det["image_id"]), int(det.get("category_id", 0)))].append(idx)

    for key, inds_list in grouped.items():
        gt_boxes = gt_by_key.get(key)
        if gt_boxes is None or len(gt_boxes) == 0:
            continue
        inds = np.asarray(inds_list, dtype=np.int64)
        ious = pairwise_iou(pred_boxes[inds], gt_boxes) #算这一组预测框和对应真实框之间的 IoU 矩阵
        best = ious.argmax(axis=1)
        matched_gt[inds] = gt_boxes[best]
        matched_iou[inds] = ious[np.arange(len(inds)), best]
    return pred_boxes, matched_gt, matched_iou

#：把“预测框”和“真实框”的差距，编码成模型要学习的 4 个修正量：中心点 x 偏移、中心点 y 偏移、宽度缩放、高度缩放。
#它的作用是把预测框 pred_xyxy 和真实框 gt_xyxy 之间的差距，转换成修框器要学习的目标值。
def encode_box_delta(pred_xyxy, gt_xyxy, max_center_delta, max_log_scale):
    pred = xyxy_to_cxcywh(pred_xyxy) #把预测框从 [x1, y1, x2, y2] 格式转换成 [中心点x, 中心点y, 宽, 高] 格式。因为修框时学习“中心点移动多少、宽高变大变小多少”更方便。
    gt = xyxy_to_cxcywh(gt_xyxy)   #把真实框也转换成 [中心点x, 中心点y, 宽, 高] 格式。
    dx = (gt[:, 0] - pred[:, 0]) / np.maximum(pred[:, 2], 1.0) #计算中心点 x 方向要移动多少。gt[:, 0] 是真实框中心点 x，pred[:, 0] 是预测框中心点 x。二者相减就是“预测框中心点离真实框中心点差多少”。再除以预测框宽度 pred[:, 2]，是为了归一化，让大框和小框的偏移尺度更统一。
    dy = (gt[:, 1] - pred[:, 1]) / np.maximum(pred[:, 3], 1.0) #计算中心点 y 方向要移动多少。这里和上一行类似，只不过是纵向偏移。除以预测框高度，是为了把 y 偏移归一化。
    dw = np.log(np.maximum(gt[:, 2], 1.0) / np.maximum(pred[:, 2], 1.0)) #计算宽度应该放大还是缩小。gt[:, 2] 是真实框宽度，pred[:, 2] 是预测框宽度。如果真实框比预测框宽，比例就大于 1，log 后是正数。如果真实框比预测框窄，比例就小于 1，log 后是负数。
    dh = np.log(np.maximum(gt[:, 3], 1.0) / np.maximum(pred[:, 3], 1.0)) #计算高度应该放大还是缩小。
    delta = np.stack([dx, dy, dw, dh], axis=1).astype(np.float32) #把刚才算出来的四个修正量合并成一个数组。每个预测框对应 4 个值：[dx, dy, dw, dh]。这就是修框器要学习的目标。
    delta[:, 0:2] = np.clip(delta[:, 0:2], -max_center_delta, max_center_delta) #限制中心点偏移不要太大。delta[:, 0:2] 表示取出 dx 和 dy。如果某个预测框和真实框差得特别远，偏移量会很大，训练会不稳定，所以这里把它裁剪到一个最大范围内。
    delta[:, 2:4] = np.clip(delta[:, 2:4], -max_log_scale, max_log_scale) #限制宽高缩放不要太夸张。delta[:, 2:4] 表示取出 dw 和 dh。如果预测框宽高和真实框差太多，log 缩放值会很大，所以也要裁剪，防止模型学到极端修正。
    return delta #返回最终的修框目标。也就是每个预测框对应的 [dx, dy, dw, dh]。后面训练 BoxRefiner 的时候，模型预测的就是这 4 个值。
#这一小段的本质是：预测框 + 匹配到的真实框---->计算中心点偏移和宽高缩放------>得到修框器的训练标签 [dx, dy, dw, dh]

#把修框器预测出来的 [dx, dy, dw, dh] 应用到原始预测框上，得到修正后的框。
#输入是原始预测框 pred_xyxy，模型预测的修正量 delta，融合强度 blend，以及两个裁剪参数。
def apply_box_delta(pred_xyxy, delta, blend, max_center_delta, max_log_scale):
    pred = xyxy_to_cxcywh(pred_xyxy) #先把原始预测框从 [x1, y1, x2, y2] 转成 [中心点x, 中心点y, 宽, 高]。因为 delta 的含义就是基于中心点和宽高定义的，所以必须先转换格式
    delta = np.asarray(delta, dtype=np.float32).copy() #把输入的修正量 delta 转成 numpy.float32 数组，并复制一份。复制的目的是避免后面修改 delta 时影响原始数据。
    delta[:, 0:2] = np.clip(delta[:, 0:2], -max_center_delta, max_center_delta) #限制中心点修正量。delta[:, 0:2] 是 [dx, dy]。这一步防止模型预测出特别大的中心点移动，导致框乱飞。
    delta[:, 2:4] = np.clip(delta[:, 2:4], -max_log_scale, max_log_scale)  #限制宽高缩放量。delta[:, 2:4] 是 [dw, dh]。这一步防止模型把框放大或缩小得太夸张。
    refined = pred.copy() #复制一份原始预测框的中心点格式。后面会在这个副本上修改，得到修正后的框。
    refined[:, 0] = pred[:, 0] + float(blend) * delta[:, 0] * pred[:, 2] #修正中心点 x 坐标。pred[:, 0] 是原始中心点 x。delta[:, 0] 是模型预测的 x 方向偏移比例。pred[:, 2] 是原始框宽度。所以 delta[:, 0] * pred[:, 2] 就是实际要移动的像素距离。blend 控制只修多少比例，比如 blend=0.20 就表示只使用 20% 的修正量。
    refined[:, 1] = pred[:, 1] + float(blend) * delta[:, 1] * pred[:, 3]
    refined[:, 2] = pred[:, 2] * np.exp(float(blend) * delta[:, 2]) #修正框的宽度。delta[:, 2] 是宽度的 log 缩放量。用 np.exp() 是因为前面编码时用了 log(gt_width / pred_width)。这里用指数函数把它还原成真正的缩放比例。
    refined[:, 3] = pred[:, 3] * np.exp(float(blend) * delta[:, 3])
    return cxcywh_to_xyxy(refined) #把修正后的框从 [中心点x, 中心点y, 宽, 高] 转回 [x1, y1, x2, y2]。因为最终 COCO 检测结果需要的是坐标框，而不是中心点格式。
#最终修框不是激进地完全相信 refiner，而是轻微修正预测框。这也是为什么 AP50 没有崩，AP75 有提升。

#一对一计算两组框的 IoU。它和 pairwise_iou() 不一样：pairwise_iou：每个框和每个框都算，得到 N x M 的矩阵,paired_iou：第 1 个对第 1 个，第 2 个对第 2 个，得到 N 个 IoU
def paired_iou(boxes1, boxes2):#输入是两组框 boxes1 和 boxes2。它默认这两组框是一一对应的。
    boxes1 = np.asarray(boxes1, dtype=np.float32) #把第一组框转成 numpy.float32 数组。这样后面可以做向量化计算。
    boxes2 = np.asarray(boxes2, dtype=np.float32) #把第二组框也转成 numpy.float32 数组。两组框格式都应该是 [x1, y1, x2, y2]。
    if len(boxes1) == 0: #判断第一组框是不是空的。如果没有框，就没必要继续计算。
        return np.zeros((0,), dtype=np.float32) #如果没有框，就返回一个空的 IoU 数组。
    lt = np.maximum(boxes1[:, :2], boxes2[:, :2]) #计算两个框交集区域的左上角坐标。boxes1[:, :2] 是第一组框的 [x1, y1]。boxes2[:, :2] 是第二组框的 [x1, y1]。两个框重叠区域的左上角，要取两个左上角中更靠右、更靠下的那个。
    rb = np.minimum(boxes1[:, 2:], boxes2[:, 2:]) #计算两个框交集区域的右下角坐标。boxes1[:, 2:] 是第一组框的 [x2, y2]。boxes2[:, 2:] 是第二组框的 [x2, y2]。两个框重叠区域的右下角，要取两个右下角中更靠左、更靠上的那个。
    wh = np.maximum(0.0, rb - lt) #计算交集区域的宽和高。如果两个框没有重叠，rb - lt 可能是负数。所以这里用 np.maximum(0.0, ...)，保证交集宽高不会小于 0。
    inter = wh[:, 0] * wh[:, 1] #计算交集面积。交集面积 = 交集宽度 × 交集高度。
    area1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1]) #计算第一组框每个框的面积。宽度是 x2 - x1，高度是 y2 - y1。同样用 np.maximum(0.0, ...) 防止出现负宽度或负高度。
    area2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1]) #计算第二组框每个框的面积。这通常是匹配到的真实框面积，或者修正前后对应框的面积。
    return inter / np.maximum(area1 + area2 - inter, EPS)  #area1 + area2 - inter算的是 两个框的并集面积。

#真正的修框小网络.它的作用是：输入：每个预测框的一些特征.输出：这个预测框应该怎么修 [dx, dy, dw, dh]
class BoxRefiner(nn.Module): #定义一个类，名字叫 BoxRefiner
    def __init__(self, in_dim, hidden_dim=128, dropout=0.05): #表示训练时随机丢弃 5% 神经元，防止过拟合
        super().__init__()
        self.net = nn.Sequential( #定义一个顺序网络 self.net
            nn.Linear(in_dim, hidden_dim),#第一层全连接层。它把输入特征从 in_dim 维映射到 hidden_dim 维。比如输入可能是预测框位置、分数、面积、质量分数等特征。
            nn.LayerNorm(hidden_dim), #做层归一化。它可以让隐藏特征的数值分布更稳定，训练更容易。
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), #输入 128 维，输出还是 128 维。这是继续提取更复杂的修框特征。
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2), #把特征从 128 维压到 64 维。这里 hidden_dim // 2 表示隐藏维度的一半。
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 4), #最后一层全连接层。它输出 4 个数，也就是修框量：dx, dy, dw, dh
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x): # Predict box deltas from detection features.
        return self.net(x) #把输入特征送进刚才定义的网络，然后输出 4 个修正量。

#训练时用的损失函数
def weighted_smooth_l1(pred, target, weight):
    # 定义一个加权的 Smooth L1 损失函数。pred 是修框器预测出来的 [dx, dy, dw, dh]。target 是真实监督目标，也就是 encode_box_delta() 生成的 [dx, dy, dw, dh]。weight 是每个样本的权重。
    loss = F.smooth_l1_loss(pred, target, reduction="none", beta=0.05).sum(dim=1) #计算预测修框量和真实修框量之间的误差。F.smooth_l1_loss() 是 Smooth L1 损失，比普通 L2 更稳，不容易被极端误差带偏。
    #reduction="none" 表示先不要求平均，每个样本都保留自己的损失。beta=0.05 控制 Smooth L1 的平滑范围。.sum(dim=1) 表示把每个框的 4 个误差 [dx, dy, dw, dh] 加起来，得到每个预测框的总损失。
    return (loss * weight).sum() / weight.sum().clamp_min(EPS) #返回加权平均损失。loss * weight 表示不同样本的重要性不同。IoU 更高的预测框通常更可靠，所以后面会给它更高权重。weight.sum() 是总权重。.clamp_min(EPS) 是防止分母为 0。
    #最终结果就是：加权总损失 / 总权重

#训练过程中检查修框有没有让 IoU 变好，定义一个评估修框质量的函数。它不是最终 COCO AP 评估，而是训练过程中用来观察：修框前 IoU 是多少？修框后 IoU 是多少？平均提升了多少？
def eval_delta_quality(pred_xyxy, gt_xyxy, before_iou, pred_delta, keep_mask, images, image_ids, args):
    if keep_mask.sum() == 0: #判断当前要评估的样本是不是空的。
        return {}
    refined = apply_box_delta( #开始调用 apply_box_delta()，把预测出来的修框量真正应用到预测框上。
        pred_xyxy[keep_mask], #只取被选中的预测框。
        pred_delta[keep_mask], #只取这些预测框对应的修正量。
        blend=1.0, #这里用完整修正量。blend=1.0 表示模型预测多少，就修多少。
        max_center_delta=args.max_center_delta, #传入中心点偏移的最大限制。
        max_log_scale=args.max_log_scale,
    )
    refined = clip_xyxy_to_image(refined, images, image_ids[keep_mask]) #把修正后的框裁剪到图片范围内。因为修框之后，框可能跑到图片外面。这一步保证修正后的框仍然合法。
    after_iou = paired_iou(refined, gt_xyxy[keep_mask]) #计算修框后的 IoU。
    before = before_iou[keep_mask] #取出修框前的 IoU。before_iou 是原始预测框和匹配 GT 的 IoU。这一行只是筛选出当前这批样本的修框前 IoU。
    return { #准备返回一个字典，里面保存修框前后的统计指标。
        "iou_before": float(before.mean()),
        "iou_after": float(after_iou.mean()),
        "iou_gain": float((after_iou - before).mean()),
        "p75_before": float((before >= 0.75).mean()),
        "p75_after": float((after_iou >= 0.75).mean()),
    }

#定义训练修框器的函数。这个函数是整个修框器训练的核心流程。它的作用是：准备训练样本、划分训练/验证、标准化特征、创建 BoxRefiner、训练模型、保存训练过程中 IoU 提升最好的模型
def train_refiner(x, target_delta, labels, preds, images, pred_xyxy, matched_gt, args, monitor=None):
    #x 是每个预测框的输入特征。target_delta 是监督目标 [dx, dy, dw, dh]。labels 是每个预测框和匹配 GT 的 IoU。preds 是原始预测结果。images 是图片信息。pred_xyxy 是预测框坐标。matched_gt 是每个预测框匹配到的 GT 框。args 是命令行参数。
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed) #创建一个随机数生成器。
    image_ids = np.asarray([int(d["image_id"]) for d in preds], dtype=np.int64) #从所有预测结果里取出每个预测框对应的图片 ID。最后得到一个数组，长度等于预测框数量。
    unique_images = np.asarray(sorted(set(int(i) for i in image_ids)), dtype=np.int64) #得到所有不重复的图片 ID。
    rng.shuffle(unique_images) #随机打乱图片 ID。后面会从这些图片里划一部分作为 holdout，也就是内部验证集。
    holdout_count = max(1, int(len(unique_images) * args.holdout_frac)) if len(unique_images) > 8 else 0 #计算要拿多少张图片做内部验证。args.holdout_frac 是验证比例。如果图片数大于 8，就至少拿 1 张。如果图片数太少，就不划分验证集。
    holdout_images = set(unique_images[:holdout_count].tolist()) #取前 holdout_count 张图片作为 holdout 图片。这些图片不参与训练，只用来观察修框器效果。

    valid = labels >= args.train_min_iou #筛选有效训练样本。labels 是预测框和 GT 的 IoU。只有 IoU 大于等于 train_min_iou 的预测框，才拿来训练修框器。只让比较靠谱的预测框参与修框训练。
    train_mask = valid & np.asarray([int(i) not in holdout_images for i in image_ids], dtype=bool) #生成训练样本 mask。条件有两个：1.这个预测框是有效样本，也就是 IoU >= train_min_iou 2. 这个预测框不属于 holdout 图片
    hold_mask = valid & (~train_mask) #生成内部验证样本 mask。它也是有效样本，但是不在训练样本里。通常就是 holdout 图片里的那些预测框。
    if train_mask.sum() < 256: #如果训练样本太少，小于 256 个，就进入这个判断。样本太少时再划分 holdout 会让训练更不稳定。
        train_mask = valid #如果训练样本太少，就把所有有效样本都用于训练。
        hold_mask = np.zeros_like(valid, dtype=bool) #同时取消 holdout 验证集。这里创建一个全 False 的 mask，表示没有内部验证样本。

    mean = x[train_mask].mean(axis=0) #计算训练特征的均值。每一维特征都算一个平均值。
    std = np.maximum(x[train_mask].std(axis=0), 1e-4) #计算训练特征的标准差。np.maximum(..., 1e-4) 是防止标准差太小或者为 0。如果标准差为 0，后面标准化时会除以 0。
    x_norm = (x - mean) / std #对所有输入特征做标准化。标准化公式是：标准化特征 = (原始特征 - 均值) / 标准差，这样不同尺度的特征会变得更接近，模型更容易训练。

    x_train = torch.from_numpy(x_norm[train_mask].astype(np.float32)).to(device) #取出训练样本的输入特征。
    y_train = torch.from_numpy(target_delta[train_mask].astype(np.float32)).to(device) #取出训练样本的监督目标。也就是这些预测框对应的真实 [dx, dy, dw, dh]。
    iou_train = torch.from_numpy(labels[train_mask].astype(np.float32)).to(device) #取出训练样本的 IoU 标签。这个 IoU 后面用来给样本设置权重。
    x_hold = torch.from_numpy(x_norm[hold_mask].astype(np.float32)).to(device) if hold_mask.any() else None #如果有 holdout 样本，就把它们的特征也转成 Tensor。如果没有 holdout 样本，就设为 None。
    monitor_data = None
    if monitor is not None:
        monitor_mask = monitor["labels"] >= args.train_min_iou
        if monitor_mask.any():
            monitor_x_norm = (monitor["x"] - mean) / std
            monitor_data = {
                "x": torch.from_numpy(monitor_x_norm[monitor_mask].astype(np.float32)).to(device),
                "mask": monitor_mask,
                "pred_xyxy": monitor["pred_xyxy"],
                "matched_gt": monitor["matched_gt"],
                "labels": monitor["labels"],
                "images": monitor["images"],
                "image_ids": monitor["image_ids"],
            }

    weight_train = (0.25 + iou_train.pow(2) * 2.0 + (iou_train >= 0.75).float()).to(device) #给每个训练样本设置权重。IoU 越高，权重越大。如果 IoU 大于等于 0.75，还会额外加权。因为高 IoU 的框本来就离 GT 更近，修一下更容易变成高质量框。而低 IoU 框可能偏得太离谱，强行学习反而会干扰模型。

    model = BoxRefiner(x.shape[1], hidden_dim=args.hidden_dim, dropout=args.dropout).to(device) #创建修框器模型。
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay) #创建优化器。
    n = x_train.shape[0] #得到训练样本数量。
    batch_size = min(args.batch_size, max(n, 1)) #如果样本数量少于命令行指定的 batch size，就用样本数量。max(n, 1) 是防止 n 为 0。
    steps_per_epoch = max(1, math.ceil(n / batch_size)) #计算每个 epoch 需要多少个训练 step。
    best_state = None
    best_gain = -1e9

    #开始训练多个 epoch。
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(n, device=device) #随机打乱训练样本顺序。n 是训练样本数量。torch.randperm(n) 会生成一个随机排列，比如：[7, 2, 9, 1, 0, ...]这样每个 epoch 训练样本顺序都不一样，有助于训练稳定。
        losses = []
        for step in range(steps_per_epoch): #开始一个 epoch 内的 batch 循环。
            batch = order[step * batch_size : (step + 1) * batch_size] #从随机打乱后的样本顺序里，取出当前 batch 的样本编号。例如 batch size 是 16384，就每次取 16384 个样本。
            pred = model(x_train[batch]) #把当前 batch 的输入特征送进 BoxRefiner。模型输出预测的修框量：pred = [dx, dy, dw, dh]
            loss = weighted_smooth_l1(pred, y_train[batch], weight_train[batch]) #计算损失。pred 是模型预测的修框量。y_train[batch] 是真实修框目标。weight_train[batch] 是每个样本的权重。
            opt.zero_grad(set_to_none=True) #清空上一轮梯度
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))

        model.eval()
        with torch.no_grad(): #进入不计算梯度的环境。
            pred_delta_train = np.zeros_like(target_delta, dtype=np.float32) #创建一个数组，用来保存所有预测框的修框预测量。
            pred_delta_train[train_mask] = model(x_train).detach().cpu().numpy() #对训练样本预测修框量，并放回总数组里。model(x_train) 输出训练样本的 [dx, dy, dw, dh]。然后转成 numpy，存到 pred_delta_train 对应位置。
            if x_hold is not None: #判断有没有内部 holdout 样本。如果前面切出了 holdout，就继续处理。
                pred_delta_train[hold_mask] = model(x_hold).detach().cpu().numpy() #对 holdout 样本也预测修框量。注意这里只是预测，不参与训练参数更新。
            pred_delta_monitor = None
            if monitor_data is not None:
                pred_delta_monitor = np.zeros((len(monitor_data["labels"]), 4), dtype=np.float32)
                pred_delta_monitor[monitor_data["mask"]] = model(monitor_data["x"]).detach().cpu().numpy()
        train_metric = eval_delta_quality( #开始评估训练样本上的修框质量。
            pred_xyxy, matched_gt, labels, pred_delta_train, train_mask, images, image_ids, args
            #传入评估需要的数据：原始预测框、匹配 GT、修框前 IoU、模型预测修正量、训练样本 mask、图片信息、图片 ID 和参数。
        )
        hold_metric = eval_delta_quality( #开始评估 holdout 样本上的修框质量。
            pred_xyxy, matched_gt, labels, pred_delta_train, hold_mask, images, image_ids, args
        ) if hold_mask.any() else {}
        monitor_metric = eval_delta_quality(
            monitor_data["pred_xyxy"],
            monitor_data["matched_gt"],
            monitor_data["labels"],
            pred_delta_monitor,
            monitor_data["mask"],
            monitor_data["images"],
            monitor_data["image_ids"],
            args,
        ) if monitor_data is not None else {}
        metric = monitor_metric.get("iou_gain", hold_metric.get("iou_gain", train_metric.get("iou_gain", -1e9))) #选择用哪个指标判断当前 epoch 好不好。优先看验证集上的 iou_gain。
        if metric > best_gain: #如果当前 epoch 的 IoU 提升比历史最好还高，就进入保存逻辑。
            best_gain = metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        #每个 epoch：训练 BoxRefiner，计算修框后 IoU 是否提升，如果这个 epoch 最好，就保存模型参数。它不是直接看 AP 保存模型，而是看：修框后 IoU gain，也就是框有没有更贴近 GT。

        if epoch == 0 or (epoch + 1) % args.print_every == 0 or epoch + 1 == args.epochs: #判断当前 epoch 要不要打印训练日志。满足三个条件之一就打印：1. 第 1 个 epoch 2. 每隔 print_every 个 epoch 3. 最后一个 epoch
            msg = ( # Format training progress.
                f"epoch {epoch + 1:03d}/{args.epochs} loss={np.mean(losses):.5f} " #日志里打印当前 epoch 编号、总 epoch 数，以及这一轮平均 loss。
                f"train_iou {train_metric.get('iou_before', 0):.4f}->{train_metric.get('iou_after', 0):.4f} " #打印训练集上修框前后的平均 IoU。
                f"gain={train_metric.get('iou_gain', 0):+.4f}" #打印训练集上的 IoU 提升。
            )
            if hold_metric: #判断有没有内部 holdout 结果。如果 hold_metric 不是空字典，就继续把 holdout 指标也加到日志里。
                msg += (
                    f" hold_iou {hold_metric.get('iou_before', 0):.4f}->{hold_metric.get('iou_after', 0):.4f} "
                    f"gain={hold_metric.get('iou_gain', 0):+.4f}"
                )
            if monitor_metric: #判断有没有外部验证集指标。
                msg += (
                    f" val_iou {monitor_metric.get('iou_before', 0):.4f}->{monitor_metric.get('iou_after', 0):.4f} " #打印验证集上修框前后的平均 IoU。
                    f"gain={monitor_metric.get('iou_gain', 0):+.4f}" #打印验证集上的 IoU 提升。
                )
            print(msg)

    if best_state is not None: #训练结束后，判断有没有保存过最好的模型参数。
        model.load_state_dict(best_state) #把模型恢复到训练过程中表现最好的那个 epoch。不是直接用最后一个 epoch，而是用 best_gain 最大的那个版本。

    meta = { #创建一个字典，用来保存训练过程的一些元信息。
        "train_samples": int(train_mask.sum()), #记录实际参与训练的样本数量。
        "holdout_samples": int(hold_mask.sum()), #记录内部 holdout 样本数量。
        "val_monitor_samples": int(monitor_data["mask"].sum()) if monitor_data is not None else 0, #记录外部验证集参与监控的样本数量。如果没有传 val，就记为 0。
        "best_iou_gain": float(best_gain), #记录训练过程中最好的 IoU 提升值。
    }
    return model, mean.astype(np.float32), std.astype(np.float32), meta #返回训练好的修框器模型，以及特征标准化用的均值 mean 和标准差 std，还有训练元信息 meta。
#train_refiner()完整做的事情是：1. 从训练预测框里筛选 IoU >= train_min_iou 的样本   2. 把输入特征标准化   3. 建立 BoxRefiner 网络   4. 用 Smooth L1 损失训练预测 [dx, dy, dw, dh]
#5. 每轮评估修框后 IoU 是否提升   6. 保存 IoU gain 最好的模型   7. 返回模型和标准化参数

#用训练好的 BoxRefiner，对新的预测框特征预测修框量 [dx, dy, dw, dh]。训练结束以后，真正应用到 val/test 预测框时，会走这个函数。
def predict_delta(model, x, mean, std, device, batch_size): #model 是训练好的 BoxRefiner，x 是新的预测框特征，比如 val/test 的预测框特征。mean/std 是训练阶段保存下来的标准化参数。
    model.eval() #把模型切换到评估模式。这样 Dropout 不会随机丢弃特征，预测结果更稳定。
    x_norm = (x - mean) / std #对新的输入特征做标准化。这里必须使用训练阶段的 mean/std，不能重新计算新的均值标准差。
    outs = []
    with torch.no_grad(): #进入不计算梯度的模式。
        for start in range(0, len(x_norm), batch_size): #按 batch 分批处理预测框。
            batch = torch.from_numpy(x_norm[start : start + batch_size].astype(np.float32)).to(device) #取出当前 batch 的特征。先转成 float32，再转成 PyTorch Tensor，最后放到 GPU 或 CPU 上。
            outs.append(model(batch).detach().cpu().numpy()) #把当前 batch 输入模型，得到预测修框量。model(batch) 输出 [dx, dy, dw, dh]。
    if not outs: #如果 outs 是空的，说明没有任何预测框。
        return np.zeros((0, 4), dtype=np.float32) #如果没有预测框，就返回一个形状为 (0, 4) 的空数组。这里的 4 仍然对应 [dx, dy, dw, dh]
    return np.concatenate(outs, axis=0).astype(np.float32) #把所有 batch 的预测结果拼接起来。

#把 BoxRefiner 预测出来的修框量真正应用到预测结果 JSON 上，它会输出新的预测结果，每个检测框可能被修正，也可能保持原样。
def apply_refinement(preds, images, pred_delta, blend, refine_score_thr, args): #preds 是原始预测结果列表，images 是图片信息，pred_delta 是 BoxRefiner 预测出来的 [dx, dy, dw, dh]
    boxes = xywh_to_xyxy([d["bbox"] for d in preds]) if preds else np.zeros((0, 4), dtype=np.float32) #从预测结果里取出所有 bbox，预测 JSON 里的 bbox 是 COCO 格式 [x, y, w, h]，这里把它们转换成 [x1, y1, x2, y2]
    image_ids = np.asarray([int(d["image_id"]) for d in preds], dtype=np.int64) #取出每个预测框对应的图片 ID，后面裁剪框到图片范围时，需要知道每个框属于哪张图
    refined = apply_box_delta( #调用前面讲过的 apply_box_delta()，开始生成修正后的框。
        boxes,
        pred_delta,
        blend=blend,
        max_center_delta=args.max_center_delta, #传入中心点最大偏移限制。
        max_log_scale=args.max_log_scale, #传入宽高最大缩放限制。
    )
    refined = clip_xyxy_to_image(refined, images, image_ids) #把修正后的框裁剪到图片范围内。

    out = []
    for det, old_box, new_box in zip(preds, boxes, refined): #逐个处理预测框。det 是原始预测项。old_box 是原始框。new_box 是修正后的框。
        item = dict(det) #复制一份原始预测结果。这样后面改 bbox 时，不会直接破坏原始输入。
        if float(det["score"]) >= refine_score_thr: #判断这个预测框的分数是否达到修框阈值。只有分数大于等于 refine_score_thr 的框才会被修正。因为低分框通常不可靠，强行修它们可能会引入噪声。所以只对相对可信的框做修正。
            item["bbox"] = xyxy_to_xywh(new_box[None, :])[0].tolist() #如果这个框需要修正，就把 bbox 换成修正后的框。因为输出 JSON 要用 COCO 格式 [x, y, w, h]，所以这里把 new_box 从 [x1,y1,x2,y2] 转回 [x,y,w,h]。
            item["box_refined"] = 1 #给这个预测结果加一个标记。box_refined = 1 表示这个框被修正过。
        else: #如果预测框分数低于修框阈值，就走这里。
            item["bbox"] = xyxy_to_xywh(old_box[None, :])[0].tolist() #低分框不修正，仍然使用原始框。
            item["box_refined"] = 0 #标记这个框没有被修正。
        out.append(item) #把处理后的预测结果加入输出列表。

    per_image = defaultdict(list) #创建一个按图片 ID 分组的字典。后面要保证每张图最多保留 final_topk 个预测框。
    for det in out: #遍历所有处理后的预测结果。
        per_image[int(det["image_id"])].append(det) #按照 image_id 把预测框放到对应图片下面。也就是每张图单独管理自己的预测框。
    final = []
    for image_id in sorted(per_image): #按图片 ID 顺序遍历每一张图。
        dets = sorted(per_image[image_id], key=lambda d: float(d["score"]), reverse=True) #把当前图片的所有预测框按分数从高到低排序。分数高的排前面。
        if args.final_topk > 0: #判断是否限制每张图片最多保留多少个框。如果 final_topk > 0，就进行限制。
            dets = dets[: args.final_topk] # Retain at most final_topk detections per image.
        final.extend(dets) #把当前图片保留下来的预测框加入最终结果列表。
    return final

#定义一个函数，用来把命令行传进来的字符串转成浮点数列表。
def parse_float_list(text):
    return [float(x) for x in str(text).split(",") if str(x).strip()] #把字符串按逗号分开，然后每个元素转成 float。

#定义一个函数，根据某个指标对结果排序。
def sort_rows_by_metric(rows, metric):
    missing = [row.get("name", row.get("json", "")) for row in rows if metric not in row] # Require the selection metric in every result row.
    if missing:
        raise ValueError(f"selection metric {metric!r} is missing from evaluated rows")
    return sorted(rows, key=lambda r: r[metric], reverse=True)

#定义一个函数，用来把结果保存成 CSV 文件。
def write_summary(path, rows):
    keys = ["name", "AP", "AP50", "AP75", "APs", "APm", "APl", "detections", "blend", "refine_score_thr", "json"] #定义 CSV 文件的列名。里面包括 AP 指标、检测框数量、blend 参数、阈值参数、对应 JSON 文件路径。
    with Path(path).open("w", encoding="utf-8", newline="") as f: #打开一个 CSV 文件准备写入。"w" 表示写模式。encoding="utf-8" 表示使用 UTF-8 编码。newline="" 是写 CSV 时推荐的写法，避免多余空行。
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in keys})


def main():
    parser = argparse.ArgumentParser() #创建命令行参数解析器。后面所有 --xxx 参数都靠它读取。
    parser.add_argument("--train-ann-json", required=True) #训练集标注文件，里面有 train 的 GT 框。BoxRefiner 学修框时需要它。
    parser.add_argument("--train-pred-json", required=True) #训练集预测结果 JSON。它里面是模块二导出的预测框候选。
    parser.add_argument("--val-ann-json", default="")
    parser.add_argument("--val-pred-json", default="")
    parser.add_argument("--pred-json", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--apply-ann-json", default="") #应用阶段的数据标注文件，主要用来读取图片宽高，方便把框裁剪到图片范围内。
    parser.add_argument("--eval-ann-json", default="") #评估用的标注文件。如果传了它，脚本会跑 COCO AP。
    parser.add_argument("--score-thr", type=float, default=0.001) #预测框最低分数阈值。低于这个分数的预测框会被过滤掉。
    parser.add_argument("--train-topk", type=int, default=300) #训练 BoxRefiner 时，每张图最多取多少个预测框候选。
    parser.add_argument("--apply-topk", type=int, default=300) #应用 BoxRefiner 到 val/test 时，每张图最多取多少个预测框候选。
    parser.add_argument("--final-topk", type=int, default=300) #最终输出时，每张图最多保留多少个预测框。
    parser.add_argument("--train-min-iou", type=float, default=0.35) # Minimum matched IoU for refiner training samples.
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--holdout-frac", type=float, default=0.08) #如果没有外部 val，也可以从 train 里面切一小部分当内部 holdout。
    parser.add_argument("--max-center-delta", type=float, default=0.35)
    parser.add_argument("--max-log-scale", type=float, default=0.50)
    parser.add_argument("--blends", default="0.15,0.25,0.35,0.50,0.75,1.00") #候选修框强度列表。比如 0.20 表示只采用 20% 的修正量。
    parser.add_argument("--refine-score-thrs", default="0.001,0.01,0.03,0.05,0.10") #候选修框分数阈值列表。只有 score 高于这个阈值的框才修。
    parser.add_argument("--select-metric", default="AP", choices=["AP", "AP50", "AP75", "APs", "APm", "APl"]) #验证集上按哪个指标选参数。默认按 AP 选。
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--print-every", type=int, default=10)
    args = parser.parse_args()

    if bool(args.val_ann_json) != bool(args.val_pred_json): #检查 val 标注和 val 预测是不是同时传入
        raise ValueError("--val-ann-json and --val-pred-json must be provided together") #如果只传了一个，就报错。因为 val 评估必须同时有预测和 GT。

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("loading train annotations/predictions")
    train_images, train_gt_by_key = load_coco_annotations(args.train_ann_json) #读取训练集 COCO 标注。train_images 保存图片信息，train_gt_by_key 保存按图片和类别分组的 GT 框。
    train_preds_raw = load_predictions(args.train_pred_json) #读取训练集预测结果 JSON。
    train_preds = select_predictions(train_preds_raw, args.score_thr, args.train_topk) #过滤训练预测框：去掉低分框，并且每张图最多保留 train_topk 个。
    print(f"train detections: raw={len(train_preds_raw)} selected={len(train_preds)}") #解释：打印原始预测框数量和筛选后的预测框数量。

    print("building train features/box targets") #打印提示，开始构造训练特征和修框监督目标。
    x_train = build_feature_matrix(train_preds, train_images) #把训练预测框转换成特征矩阵。每个预测框会变成一行特征。
    pred_xyxy, matched_gt, matched_iou = match_predictions_to_gt(train_preds, train_gt_by_key) #给每个训练预测框找匹配的 GT，并计算它和 GT 的 IoU。
    target_delta = encode_box_delta( #根据预测框和匹配 GT，计算修框器要学习的目标 [dx, dy, dw, dh]。
        pred_xyxy,
        matched_gt,
        max_center_delta=args.max_center_delta,
        max_log_scale=args.max_log_scale,
    )
    print(
        f"match stats: mean_iou={float(matched_iou.mean()):.4f} "
        f"p50={float(np.quantile(matched_iou, 0.50)):.4f} "
        f"p75={(matched_iou >= 0.75).mean():.4f} train_pos={(matched_iou >= args.train_min_iou).mean():.4f}"
    )

    val_data = None #先把验证集数据设为空。如果没传 val 参数，就保持为空。
    if args.val_ann_json and args.val_pred_json: #如果传了验证集标注和验证集预测，就进入 val 数据准备流程。
        print("loading validation annotations/predictions")
        val_images, val_gt_by_key = load_coco_annotations(args.val_ann_json)
        val_preds_raw = load_predictions(args.val_pred_json)
        val_preds = select_predictions(val_preds_raw, args.score_thr, args.apply_topk)
        val_x = build_feature_matrix(val_preds, val_images) #把验证集预测框也转换成特征矩阵。
        val_pred_xyxy, val_matched_gt, val_matched_iou = match_predictions_to_gt(val_preds, val_gt_by_key) #验证集上也做预测框和 GT 的匹配，用来评估修框前后 IoU 是否提升。
        val_data = { #把验证集需要的信息打包成一个字典，后面训练监控和参数选择都会用它。
            "images": val_images,
            "preds": val_preds,
            "x": val_x,
            "pred_xyxy": val_pred_xyxy,
            "matched_gt": val_matched_gt,
            "labels": val_matched_iou,
            "image_ids": np.asarray([int(d["image_id"]) for d in val_preds], dtype=np.int64),
        }
        print(
            f"val detections: raw={len(val_preds_raw)} selected={len(val_preds)} "
            f"mean_iou={float(val_matched_iou.mean()):.4f} "
            f"val_pos={(val_matched_iou >= args.train_min_iou).mean():.4f}"
        )

        print("training box refiner")
    model, mean, std, meta = train_refiner( #调用前面讲过的 train_refiner()，真正训练修框器。
        x_train, target_delta, matched_iou, train_preds, train_images, pred_xyxy, matched_gt, args, monitor=val_data
        #这里把训练特征、监督目标、IoU 标签、预测框、GT、参数都传进去。如果有 val，还会用 val 监控最佳 epoch。
    )
    model_path = out_dir / "box_refiner.pt" #设置修框器模型保存路径。
    torch.save( #保存训练好的 BoxRefiner。
        {
            "state_dict": model.state_dict(),
            "mean": mean,
            "std": std,
            "args": vars(args),
            "meta": meta,
        },
        model_path,
    )
    print(f"saved box refiner: {model_path}")

    selected_blend = None
    selected_refine_thr = None
    if val_data is not None: #如果有验证集，就用验证集选择 blend 和 refine_score_thr。
        print("selecting blend/refine threshold on validation set")
        val_delta = predict_delta(model, val_data["x"], mean, std, torch.device(args.device), args.batch_size) #用训练好的 BoxRefiner 给验证集预测修框量。
        val_rows = [] #创建列表，保存不同参数组合在验证集上的结果。
        val_stem = Path(args.val_pred_json).stem #取验证集预测 JSON 的文件名主体，用来命名输出文件。
        for blend in parse_float_list(args.blends): #遍历所有候选 blend。
            for refine_thr in parse_float_list(args.refine_score_thrs): #遍历所有候选修框阈值。
                name = f"blend{blend:.2f}_thr{refine_thr:.3f}".replace(".", "p") #生成参数组合名字，比如 blend0p20_thr0p030。
                refined = apply_refinement(val_data["preds"], val_data["images"], val_delta, blend, refine_thr, args) #在验证集上应用当前参数组合进行修框。
                out_json = out_dir / f"val_{val_stem}_boxref_{name}.json" #设置验证集修框结果 JSON 路径。
                save_json(out_json, refined) #保存当前参数组合的验证集修框结果。
                row = { #记录当前参数组合的信息，包括名字、blend、阈值、检测框数量、JSON 路径。
                    "name": name,
                    "blend": blend,
                    "refine_score_thr": refine_thr,
                    "detections": len(refined),
                    "json": str(out_json),
                }
                row.update(run_coco_eval(args.val_ann_json, out_json)) #用验证集 GT 评估当前参数组合的 AP、AP50、AP75 等指标。
                val_rows.append(row) #把当前参数组合结果加入验证集结果列表。
        val_rows = sort_rows_by_metric(val_rows, args.select_metric) # Rank validation results by the selection metric.
        val_summary_path = out_dir / "val_summary.csv"
        write_summary(val_summary_path, val_rows)
        selected_blend = float(val_rows[0]["blend"]) #取验证集排名第一的 blend。
        selected_refine_thr = float(val_rows[0]["refine_score_thr"]) #取验证集排名第一的修框阈值。
        print(
            f"selected on val by {args.select_metric}: {val_rows[0]['name']} "
            f"{args.select_metric}={val_rows[0][args.select_metric]:.4f}"
        )
        print(f"val summary: {val_summary_path}")

    print("loading predictions to refine")
    apply_ann_json = args.apply_ann_json or args.eval_ann_json #优先使用 apply-ann-json 读取图片信息；如果没有，就用 eval-ann-json。
    apply_images, _ = load_coco_annotations(apply_ann_json) if apply_ann_json else (train_images, {}) #读取最终应用数据的图片信息。这里 _ 表示 GT 框不用，只拿图片宽高等信息。
    apply_preds_raw = load_predictions(args.pred_json) #读取最终要修框的预测 JSON。通常是 test predictions。
    apply_preds = select_predictions(apply_preds_raw, args.score_thr, args.apply_topk) #筛选最终应用阶段的预测框。
    print(f"apply detections: raw={len(apply_preds_raw)} selected={len(apply_preds)}")
    x_apply = build_feature_matrix(apply_preds, apply_images) #把最终预测框转换成特征矩阵。
    pred_delta = predict_delta(model, x_apply, mean, std, torch.device(args.device), args.batch_size) #用训练好的 BoxRefiner 预测最终数据的修框量。
    np.save(out_dir / "pred_box_delta.npy", pred_delta) #把预测出来的修框量保存成 .npy 文件，方便后面分析。
    print(
        f"delta stats: abs_dxdy={float(np.abs(pred_delta[:, :2]).mean()):.4f} "
        f"abs_dwdh={float(np.abs(pred_delta[:, 2:]).mean()):.4f}"
    )

    rows = []
    pred_stem = Path(args.pred_json).stem #取最终预测 JSON 的文件名主体，用来命名输出文件。
    if selected_blend is not None: #如果前面用 val 选出了参数，就只用这一组参数应用到最终数据。
        blend_thr_pairs = [(selected_blend, selected_refine_thr)] #最终只跑验证集选出的 blend/refine_thr，这就是严谨流程。
    else:
        blend_thr_pairs = [
            (blend, refine_thr)
            for blend in parse_float_list(args.blends)
            for refine_thr in parse_float_list(args.refine_score_thrs)
        ]
    for blend, refine_thr in blend_thr_pairs:
        name = f"blend{blend:.2f}_thr{refine_thr:.3f}".replace(".", "p")
        refined = apply_refinement(apply_preds, apply_images, pred_delta, blend, refine_thr, args) #把 BoxRefiner 的修框量真正应用到最终预测框上。
        out_json = out_dir / f"{pred_stem}_boxref_{name}.json"
        save_json(out_json, refined)
        row = {
            "name": name,
            "blend": blend,
            "refine_score_thr": refine_thr,
            "detections": len(refined),
            "json": str(out_json),
        }
        if args.eval_ann_json:
            row.update(run_coco_eval(args.eval_ann_json, out_json))
        rows.append(row)

    if args.eval_ann_json:
        rows = sorted(rows, key=lambda r: r["AP"], reverse=True)
    summary_path = out_dir / "summary.csv"
    write_summary(summary_path, rows)

    print("\n=== Box refiner summary ===")
    for row in rows[:20]:
        if "AP" in row:
            print(
                f"{row['name']:22s} AP={row['AP']:.4f} AP50={row['AP50']:.4f} "
                f"AP75={row['AP75']:.4f} APs={row['APs']:.4f} APm={row['APm']:.4f} "
                f"det={row['detections']}"
            )
        else:
            print(f"{row['name']:22s} det={row['detections']} json={row['json']}")
    print(f"summary: {summary_path}")


if __name__ == "__main__":
    main()
