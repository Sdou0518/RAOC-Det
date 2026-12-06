"""
reference:
https://github.com/facebookresearch/detr/blob/main/models/detr.py

by lyuwenyu
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from .box_ops import box_cxcywh_to_xyxy, box_iou, generalized_box_iou
from src.misc.dist import get_world_size, is_dist_available_and_initialized
from src.core import register


@register
class SetCriterion(nn.Module):
    """Compute RT-DETR losses plus the final query-quality auxiliary loss."""

    __share__ = ["num_classes"]
    __inject__ = ["matcher"]

    def __init__(
        self,
        matcher,
        weight_dict,
        losses,
        alpha=0.2,
        gamma=2.0,
        eos_coef=1e-4,
        num_classes=80,
        vfl_quality_type="iou",
        quality_loss_neg_weight=0.02,   # 负样本权重
        quality_loss_gamma=2.0, #负样本 focal 权重指数
        quality_loss_type="bce", #质量损失类型
        quality_qfl_beta=2.0, #QFL 调制项指数
        quality_target_type="max_iou",
        align_quality_tau=0.75,
        align_quality_min=0.05,
        align_quality_neutral=0.5,
        quality_topk=10,
        quality_rank_topk=10,
        quality_rank_margin=0.03,
    ):
        """Create the criterion.

        Parameters:
            num_classes: number of object categories, omitting no-object.
            matcher: module able to compute matching between targets and predictions.
            weight_dict: loss weights.
            eos_coef: classification weight for no-object.
            losses: list of losses to apply. See get_loss.
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses

        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[-1] = eos_coef
        self.register_buffer("empty_weight", empty_weight)

        self.alpha = alpha
        self.gamma = gamma
        self.vfl_quality_type = str(vfl_quality_type).lower()
        self.quality_loss_neg_weight = float(quality_loss_neg_weight)
        self.quality_loss_gamma = float(quality_loss_gamma)
        self.quality_loss_type = str(quality_loss_type).lower()
        if self.quality_loss_type not in {"bce", "qfl"}:
            raise ValueError(f"Unsupported quality loss: {quality_loss_type}")
        self.quality_qfl_beta = float(quality_qfl_beta)
        self.quality_target_type = str(quality_target_type).lower()
        self.align_quality_tau = float(align_quality_tau)
        self.align_quality_min = float(align_quality_min)
        self.align_quality_neutral = float(align_quality_neutral)
        self.quality_topk = int(quality_topk)
        self.quality_rank_topk = int(quality_rank_topk)
        self.quality_rank_margin = float(quality_rank_margin)


    def loss_labels_vfl(self, outputs, targets, indices, num_boxes, log=True):
        assert "pred_boxes" in outputs
        idx = self._get_src_permutation_idx(indices)

        src_boxes = outputs["pred_boxes"][idx]
        target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)
        src_boxes_xyxy = box_cxcywh_to_xyxy(src_boxes)
        target_boxes_xyxy = box_cxcywh_to_xyxy(target_boxes)
        if self.vfl_quality_type == "giou":
            quality = (torch.diag(generalized_box_iou(src_boxes_xyxy, target_boxes_xyxy)) + 1.0) * 0.5
            quality = quality.clamp(min=0.0, max=1.0)
        else:
            ious, _ = box_iou(src_boxes_xyxy, target_boxes_xyxy)
            quality = torch.diag(ious)
        quality = quality.detach()

        src_logits = outputs["pred_logits"]
        target_classes_o = torch.cat([t["labels"][j] for t, (_, j) in zip(targets, indices)])
        target_classes = torch.full(
            src_logits.shape[:2],
            self.num_classes,
            dtype=torch.int64,
            device=src_logits.device,
        )
        target_classes[idx] = target_classes_o
        target = F.one_hot(target_classes, num_classes=self.num_classes + 1)[..., :-1]

        target_score_o = torch.zeros_like(target_classes, dtype=src_logits.dtype)
        target_score_o[idx] = quality.to(target_score_o.dtype)
        target_score = target_score_o.unsqueeze(-1) * target

        pred_score = torch.sigmoid(src_logits).detach()
        weight = self.alpha * pred_score.pow(self.gamma) * (1 - target) + target_score

        loss = F.binary_cross_entropy_with_logits(src_logits, target_score, weight=weight, reduction="none")
        loss = loss.mean(1).sum() * src_logits.shape[1] / num_boxes
        return {"loss_vfl": loss}


    def loss_boxes(self, outputs, targets, indices, num_boxes):
        """L1 and GIoU losses for bounding boxes."""
        assert "pred_boxes" in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs["pred_boxes"][idx]
        target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)

        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction="none")
        loss_giou = 1 - torch.diag(generalized_box_iou(
            box_cxcywh_to_xyxy(src_boxes),
            box_cxcywh_to_xyxy(target_boxes),
        ))
        return {
            "loss_bbox": loss_bbox.sum() / num_boxes,
            "loss_giou": loss_giou.sum() / num_boxes,
        }

    def _target_image_size(self, target, boxes):
        spatial_size = getattr(boxes, "spatial_size", None)
        if spatial_size is not None:
            return float(spatial_size[1]), float(spatial_size[0])

        for key in ("size", "orig_size"):
            size = target.get(key, None)
            if size is not None and torch.as_tensor(size).numel() >= 2:
                size = torch.as_tensor(size, device=boxes.device).flatten()
                return float(size[0].item()), float(size[1].item())
        return None, None

    def _as_normalized_cxcywh(self, boxes, target):
        if boxes.numel() == 0:
            return boxes.reshape(-1, 4)
        if float(boxes.detach().max().item()) <= 1.5:
            return boxes

        img_w, img_h = self._target_image_size(target, boxes)
        if not img_w or not img_h:
            x_max = boxes[:, [0, 2]].max().clamp(min=1.0)
            y_max = boxes[:, [1, 3]].max().clamp(min=1.0)
            img_w = float(x_max.item())
            img_h = float(y_max.item())

        x1, y1, x2, y2 = boxes.unbind(-1)
        cx = (x1 + x2) * 0.5 / img_w
        cy = (y1 + y2) * 0.5 / img_h
        bw = (x2 - x1).clamp(min=0) / img_w
        bh = (y2 - y1).clamp(min=0) / img_h
        return torch.stack([cx, cy, bw, bh], dim=-1).clamp(0, 1)

    def _get_alignment_quality(self, target, tgt_idx, dtype, device):
        boxes = target.get("boxes", None)
        rgb_boxes = target.get("rgb_boxes", None)
        if boxes is None or rgb_boxes is None or boxes.numel() == 0 or rgb_boxes.numel() == 0:
            return torch.full((len(tgt_idx),), self.align_quality_neutral, dtype=dtype, device=device)

        boxes = self._as_normalized_cxcywh(boxes.to(device=device, dtype=dtype), target)
        rgb_boxes = self._as_normalized_cxcywh(rgb_boxes.to(device=device, dtype=dtype), target)
        max_len = min(boxes.shape[0], rgb_boxes.shape[0])
        valid_idx = tgt_idx < max_len
        quality = torch.full((len(tgt_idx),), self.align_quality_neutral, dtype=dtype, device=device)
        if not bool(valid_idx.any().item()):
            return quality

        selected = tgt_idx[valid_idx]
        ir = boxes[selected]
        rgb = rgb_boxes[selected]
        scale = ir[:, 2:4].clamp(min=1e-3)
        center_delta = (rgb[:, 0:2] - ir[:, 0:2]).abs() / scale
        distance = torch.linalg.vector_norm(center_delta, dim=-1)
        align_quality = torch.exp(-distance / max(self.align_quality_tau, 1e-6))
        align_quality = align_quality.clamp(min=self.align_quality_min, max=1.0)

        rgb_valid = target.get("rgb_boxes_valid", None)
        if rgb_valid is not None:
            rgb_valid = rgb_valid.to(device=device, dtype=torch.bool)
            if rgb_valid.numel() > 0:
                rgb_valid = rgb_valid[:max_len]
                valid_rgb = rgb_valid[selected]
                neutral = torch.full_like(align_quality, self.align_quality_neutral)
                align_quality = torch.where(valid_rgb, align_quality, neutral)

        quality[valid_idx] = align_quality
        return quality

# 这个函数决定：quality_score 应该学成什么样。拿到模型输出的 pred_quality_logits，再根据预测框和 GT 框的 IoU，生成 target_quality，作为 quality head 的训练标签。
    def _get_quality_logits_and_targets(self, outputs, targets, indices=None): #它用预测框和 GT 框算 IoU，并生成质量监督标签。
#outputs: 模型输出，里面有 pred_boxes、pred_logits、pred_quality_logits；targets: GT 标注；indices: 匈牙利匹配结果，有些质量标签模式会用到
        if "pred_quality_logits" not in outputs or "pred_boxes" not in outputs: #如果 decoder 没有输出质量分数，或者没有预测框，就不计算模块二 loss。
            return None, None

        quality_logits = outputs["pred_quality_logits"] #取出质量头输出。它来自 decoder 里的：out['pred_quality_logits']   形状一般是：[B, num_queries]
        if quality_logits.dim() == 3: #判断质量头输出是不是 3 维。有时形状可能是：[B, num_queries, 1]
            quality_logits = quality_logits.squeeze(-1) #如果最后一维是 1，就压掉，变成 [B, num_queries]

        target_quality = torch.zeros_like(quality_logits) #初始化质量标签，默认所有 query 的质量都是 0
        pred_boxes = outputs["pred_boxes"] #取出预测框。格式是归一化的 cxcywh

        # Generate quality targets using the configured labeling strategy.
        if self.quality_target_type in ("alignment", "align", "matched_alignment", "alignment_quality"):
            if indices is None:
                return quality_logits, target_quality

            for batch_idx, (src_idx, tgt_idx) in enumerate(indices): #src_idx 是匹配到 GT 的预测 query 索引，tgt_idx 是对应 GT 的索引。
                if len(src_idx) == 0: #如果这张图没有匹配到的目标，就跳过。
                    continue
                align_quality = self._get_alignment_quality( #根据 GT 的 alignment 信息生成质量标签。
                    targets[batch_idx],
                    tgt_idx,
                    dtype=target_quality.dtype,
                    device=target_quality.device,
                )
                target_quality[batch_idx, src_idx] = align_quality #把这些 matched query 的质量标签填进去。
            return quality_logits, target_quality #返回质量头输出和质量标签。

        if self.quality_target_type in ("matched", "hungarian"): #如果质量标签类型是 matched/hungarian，就用匈牙利匹配结果生成质量标签。
            if indices is None:
                return quality_logits, target_quality

            src_boxes_all = [] #准备几个列表，用来收集所有 batch 中匹配到的预测框和 GT 框。
            tgt_boxes_all = []
            batch_indices = []
            src_indices = []
            for batch_idx, (src_idx, tgt_idx) in enumerate(indices): #遍历每张图的匹配结果。
                if len(src_idx) == 0: #这张图没有匹配 query，就跳过。
                    continue
                batch_indices.append(torch.full_like(src_idx, batch_idx)) #记录这些 query 属于 batch 里的第几张图。
                src_indices.append(src_idx) #记录预测 query 的索引。
                src_boxes_all.append(pred_boxes[batch_idx, src_idx]) #取出匹配到 GT 的预测框。
                tgt_boxes_all.append(targets[batch_idx]["boxes"][tgt_idx]) #取出对应的 GT 框。

            if src_boxes_all: #如果确实收集到了匹配框，就继续计算 IoU。
                src_boxes = torch.cat(src_boxes_all, dim=0) #把所有预测框拼接到一起。
                tgt_boxes = torch.cat(tgt_boxes_all, dim=0) #把所有 GT 框拼接到一起。
                matched_ious = torch.diag(box_iou( #计算每个预测框和对应 GT 框的 IoU。
                    box_cxcywh_to_xyxy(src_boxes),
                    box_cxcywh_to_xyxy(tgt_boxes),
                )[0]).detach().to(target_quality.dtype)
                batch_idx = torch.cat(batch_indices, dim=0)
                src_idx = torch.cat(src_indices, dim=0)
                target_quality[batch_idx, src_idx] = matched_ious
            return quality_logits, target_quality

        if self.quality_target_type in ("topk_iou", "topk", "gt_topk"):
            topk = max(1, int(self.quality_topk)) #读取 top-k 数量。
            for batch_idx, target in enumerate(targets):
                target_boxes = target.get("boxes") #取出这张图的 GT 框。
                if target_boxes is None or target_boxes.numel() == 0:
                    continue
                ious, _ = box_iou( #计算这张图里所有预测 query 和所有 GT 框之间的 IoU。
                    box_cxcywh_to_xyxy(pred_boxes[batch_idx]),
                    box_cxcywh_to_xyxy(target_boxes), #预测框和 GT 框原来都是 cxcywh，所以先转成 xyxy。
                ) #得到的 ious 形状大概是：[num_queries, num_gt]，每个 query 和每个 GT 的 IoU
                k = min(topk, ious.shape[0]) #实际取多少个 query。
                if k <= 0:
                    continue
                values, query_indices = torch.topk(ious, k=k, dim=0) #对每个 GT，找 IoU 最高的 top-k 个 query。
                #dim=0 表示沿着 query 维度找 top-k。输出两个东西：values: top-k IoU 值；query_indices: 这些 top-k query 的索引
                flat_indices = query_indices.reshape(-1) #把 query 索引拉平成一维。
                flat_values = values.reshape(-1).detach().to(target_quality.dtype) #把对应的 IoU 值也拉平成一维
                current = target_quality[batch_idx, flat_indices] #取出这些 query 当前已经有的质量标签
                target_quality[batch_idx, flat_indices] = torch.maximum(current, flat_values) #把这些 query 的质量标签更新为更大的 IoU。
            return quality_logits, target_quality #返回：quality_logits: 模型预测的质量 logit，target_quality: 根据 top-k IoU 生成的监督标签
            #这一段的核心就是：对每个 GT，找 IoU 最高的 top-10 个 query；这些 query 的 target_quality = 它们和 GT 的 IoU；其他 query 的 target_quality = 0。
            #为了使质量分支关注候选框的定位可靠性，本文为每个 GT 选择 IoU 最高的 top-K query，并以其真实 IoU 作为软质量监督信号。
            #不是只监督匈牙利匹配到的一个 query，而是监督每个 GT 周围的 top-10 高质量候选 query，这样质量头能学会区分多个候选框谁定位更准。

        for batch_idx, target in enumerate(targets): #逐张图处理
            target_boxes = target.get("boxes") #取当前图的 GT 框，也是 cxcywh
            if target_boxes is None or target_boxes.numel() == 0: #如果这张图没有 GT，就跳过，所有 query 质量保持 0
                continue
            ious, _ = box_iou( #把预测框和 GT 框都从 cxcywh 转成 xyxy，然后计算 IoU 得到的 ious 形状是：[num_queries, num_gt]，也就是每个 query 和每个 GT 的 IoU
                box_cxcywh_to_xyxy(pred_boxes[batch_idx]),
                box_cxcywh_to_xyxy(target_boxes),
            )
            target_quality[batch_idx] = ious.max(dim=1).values.detach().to(target_quality.dtype) #每个 query 的质量标签 = 这个 query 和所有 GT 框的最大 IoU，detach() 表示这个标签不参与反向传播，只作为监督目标。
        return quality_logits, target_quality

    def loss_quality(self, outputs, targets, indices, num_boxes): #计算质量损失   模块二的 loss 函数。
        quality_logits, target_quality = self._get_quality_logits_and_targets(outputs, targets, indices) #先拿到质量头输出和 IoU 质量标签，举例：某个 query 的预测框和 GT 的 IoU = 0.73，那么它的 target_quality 可能就是 0.73
        if quality_logits is None:
            return {} #如果没启用质量头，就返回空 loss

        pred_quality = torch.sigmoid(quality_logits) #把 logit 转成 0-1 的质量分数
        pos_mask = target_quality > 0 #只要 query 和某个 GT 有重叠，质量标签大于 0，就视为正质量监督区域。完全没重叠的是负样本。
        if self.quality_loss_type == "qfl": #如果质量 loss 类型是 qfl，就走这个分支。当前模块二真正用到的 loss。
            weight = torch.where( #设置每个 query 的 loss 权重。
                pos_mask,
                target_quality.clamp(min=0.05),
                torch.full_like(target_quality, self.quality_loss_neg_weight),
            )
            modulating = (pred_quality - target_quality).abs().pow(self.quality_qfl_beta) #计算 QFL 的调制项，预测越接近 target_quality，loss 越小；预测越偏离 target_quality，loss 越大。
            loss = F.binary_cross_entropy_with_logits( #计算最终质量回归 loss。
                quality_logits,
                target_quality,
                reduction="none",
            ) * weight * modulating
        else: # BCE quality loss.
            neg_weight = self.quality_loss_neg_weight * pred_quality.detach().pow(self.quality_loss_gamma) #普通分支里也给负样本设置动态权重
            weight = torch.where(pos_mask, target_quality.clamp(min=0.05), neg_weight) #正样本按 IoU 加权，负样本按动态权重加权
            loss = F.binary_cross_entropy_with_logits(
                quality_logits,
                target_quality,
                weight=weight,
                reduction="none",
            )
        return {"loss_quality": loss.sum() / weight.sum().clamp(min=1.0)} #归一化：不要让样本数量影响 loss 大小，而是按权重平均

    def loss_quality_rank(self, outputs, targets, indices, num_boxes):  #让高 IoU 框排在低 IoU 框前面 ，定义质量排序 loss。它不是让 quality_score 精确等于 IoU，而是让：IoU 更高的框，quality_score 也更高。
    #loss_quality_rank 的作用：在每个 GT 的 top-k 候选框里，如果一个框 IoU 更高，那么它的 quality_score 也应该更高。
    #也就是它训练的是排序关系：IoU 高 -> quality_score 高，IoU 低 -> quality_score 低
        if "pred_quality_logits" not in outputs or "pred_boxes" not in outputs: #如果模型没有质量头输出，或者没有预测框，就不算排序 loss。
            return {}

        quality_logits = outputs["pred_quality_logits"] #取出质量头输出。
        if quality_logits.dim() == 3: #如果形状是 [B, Q, 1]，就压成 [B, Q]。
            quality_logits = quality_logits.squeeze(-1) #把 logit 转成 0 到 1 的质量分数
        pred_quality = torch.sigmoid(quality_logits)
        pred_boxes = outputs["pred_boxes"]
        topk = max(2, int(self.quality_rank_topk)) #排序 loss 需要至少两个候选框才能比较，所以最少取 2 个。
        margin = float(self.quality_rank_margin) #读取排序 margin，两个候选框 IoU 差距超过 0.03，才认为它们排序应该有明显区别。

        total_loss = quality_logits.new_tensor(0.0) #初始化总排序 loss
        total_pairs = quality_logits.new_tensor(0.0) #初始化参与排序的候选框对数量
        for batch_idx, target in enumerate(targets):
            target_boxes = target.get("boxes")
            if target_boxes is None or target_boxes.numel() == 0:
                continue
            ious, _ = box_iou( #计算所有预测框和所有 GT 框的 IoU，得到的 ious 形状是：[num_queries, num_gt]
                box_cxcywh_to_xyxy(pred_boxes[batch_idx]),
                box_cxcywh_to_xyxy(target_boxes),
            )
            k = min(topk, ious.shape[0]) #决定实际取多少个 query。
            if k < 2: #如果候选框少于 2 个，没法做两两排序，就跳过。
                continue
            values, query_indices = torch.topk(ious, k=k, dim=0) #对每个 GT，找 IoU 最高的 top-k query。values 是 IoU 值。query_indices 是对应 query 编号。
            for gt_idx in range(values.shape[1]): #逐个 GT 做排序约束
                cand_iou = values[:, gt_idx].detach() #取出当前 GT 的 top-k 候选框 IoU
                valid = cand_iou > 0 #只保留 IoU 大于 0 的候选框。
                if int(valid.sum().item()) < 2: #如果有效候选框少于 2 个，就没法比较排序，跳过。
                    continue
                cand_iou = cand_iou[valid] #保留有效候选框的 IoU。
                cand_query = query_indices[:, gt_idx][valid] #保留这些有效候选框对应的 query 索引。
                cand_score = pred_quality[batch_idx, cand_query] #取出这些候选 query 的预测质量分数。

                iou_diff = cand_iou.unsqueeze(1) - cand_iou.unsqueeze(0) #计算候选框两两之间的 IoU 差距。
                pair_mask = iou_diff > margin #只保留 IoU 差距大于 margin 的候选框对。
                if not bool(pair_mask.any().item()): #如果没有任何需要排序的候选框对，就跳过。
                    continue
                score_diff = cand_score.unsqueeze(1) - cand_score.unsqueeze(0) #计算候选框两两之间的预测质量分数差。理想情况是：iou_diff > 0 时，score_diff 也应该 > 0，也就是 IoU 高的框，quality_score 也高。
                pair_weight = iou_diff[pair_mask].clamp(max=1.0)  #给每个候选框对设置权重。IoU 差距越大，这个排序关系越重要。
                pair_loss = F.softplus(-score_diff[pair_mask]) * pair_weight #计算排序 loss。F.softplus(-score_diff)如果高 IoU 框的 score 比低 IoU 框高：score_diff > 0那么：-soft_diff < 0，softplus(-score_diff) 比较小，loss 小
                #如果高 IoU 框的 score 反而更低：score_diff < 0那么 loss 会变大。所以这行的意思就是：强迫高 IoU 框的 quality_score 高于低 IoU 框。
                total_loss = total_loss + pair_loss.sum() #把当前 GT 的排序 loss 累加到总 loss。
                total_pairs = total_pairs + pair_loss.new_tensor(float(pair_loss.numel())) #累计参与排序的候选框对数量。

        return {"loss_quality_rank": total_loss / total_pairs.clamp(min=1.0)} #返回平均排序 loss。

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            "boxes": self.loss_boxes,
            "vfl": self.loss_labels_vfl,
            "quality": self.loss_quality,
            "quality_rank": self.loss_quality_rank,
        }
        assert loss in loss_map, f"do you really want to compute {loss} loss?"
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets):
        outputs_without_aux = {k: v for k, v in outputs.items() if "aux" not in k}
        indices = self.matcher(outputs_without_aux, targets)

        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device)
        if is_dist_available_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        losses = {}
        for loss in self.losses:
            l_dict = self.get_loss(loss, outputs, targets, indices, num_boxes)
            l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict}
            losses.update(l_dict)

        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                indices = self.matcher(aux_outputs, targets)
                for loss in self.losses:
                    kwargs = {}
                    if loss == "labels":
                        kwargs = {"log": False}

                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes, **kwargs)
                    l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict}
                    l_dict = {k + f"_aux_{i}": v for k, v in l_dict.items()}
                    losses.update(l_dict)

        if "dn_aux_outputs" in outputs:
            assert "dn_meta" in outputs, ""
            indices = self.get_cdn_matched_indices(outputs["dn_meta"], targets)
            dn_num_boxes = num_boxes * outputs["dn_meta"]["dn_num_group"]

            for i, aux_outputs in enumerate(outputs["dn_aux_outputs"]):
                for loss in self.losses:
                    kwargs = {}
                    if loss == "labels":
                        kwargs = {"log": False}

                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, dn_num_boxes, **kwargs)
                    l_dict = {k: l_dict[k] * self.weight_dict[k] for k in l_dict if k in self.weight_dict}
                    l_dict = {k + f"_dn_{i}": v for k, v in l_dict.items()}
                    losses.update(l_dict)

        if "loss_field" in outputs:
            losses["loss_field"] = outputs["loss_field"] * self.weight_dict.get("loss_field", 1.0)
        if "loss_weight" in outputs:
            losses["loss_weight"] = outputs["loss_weight"] * self.weight_dict.get("loss_weight", 1.0)

        return losses

    @staticmethod
    def get_cdn_matched_indices(dn_meta, targets):
        dn_positive_idx, dn_num_group = dn_meta["dn_positive_idx"], dn_meta["dn_num_group"]
        num_gts = [len(t["labels"]) for t in targets]
        device = targets[0]["labels"].device

        dn_match_indices = []
        for i, num_gt in enumerate(num_gts):
            if num_gt > 0:
                gt_idx = torch.arange(num_gt, dtype=torch.int64, device=device).tile(dn_num_group)
                assert len(dn_positive_idx[i]) == len(gt_idx)
                dn_match_indices.append((dn_positive_idx[i], gt_idx))
            else:
                dn_match_indices.append((
                    torch.zeros(0, dtype=torch.int64, device=device),
                    torch.zeros(0, dtype=torch.int64, device=device),
                ))
        return dn_match_indices


