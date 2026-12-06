"""by lyuwenyu
"""

import torch 
import torch.nn as nn 
import torch.nn.functional as F 

import torchvision

from src.core import register


__all__ = ['RTDETRPostProcessor']


@register
class RTDETRPostProcessor(nn.Module): #定义后处理类。它继承 nn.Module，所以可以像模型模块一样被调用。
    __share__ = ['num_classes', 'use_focal_loss', 'num_top_queries', 'remap_mscoco_category'] #这些参数可以从全局配置共享，比如类别数、top query 数量等。
    
    def __init__(self,
                 num_classes=80,
                 use_focal_loss=True,
                 num_top_queries=300,
                 remap_mscoco_category=False,
                 use_quality_score=False, #是否启用质量分数参与后处理。如果是 False：score = cls_score/如果是 True：score = cls_score * quality_score^p或者 residual 形式。
                 quality_score_power=1.0, #质量分数的幂指数 p。例如：p=4，score = cls_score * quality_score^4
                 quality_score_mode='multiply', #质量分数怎么和分类分数结合。multiply：乘法模式/residual：温和校准模式
                 quality_score_alpha=0.2, #residual 模式下的强度系数。
                 use_nms=False, #是否使用 NMS。
                 nms_iou_threshold=0.6,
                 nms_score_threshold=0.0, #nms_max_detections：NMS 后最多保留多少框
                 nms_max_detections=100) -> None:
        super().__init__()
        self.use_focal_loss = use_focal_loss
        self.num_top_queries = num_top_queries
        self.num_classes = num_classes
        self.remap_mscoco_category = remap_mscoco_category 
        self.use_quality_score = bool(use_quality_score)
        self.quality_score_power = float(quality_score_power)
        self.quality_score_mode = str(quality_score_mode).lower()
        self.quality_score_alpha = float(quality_score_alpha)
        self.use_nms = bool(use_nms)
        self.nms_iou_threshold = float(nms_iou_threshold)
        self.nms_score_threshold = float(nms_score_threshold)
        self.nms_max_detections = int(nms_max_detections)
        self.deploy_mode = False 

    def extra_repr(self) -> str:
        return f'use_focal_loss={self.use_focal_loss}, num_classes={self.num_classes}, num_top_queries={self.num_top_queries}'

    def _classwise_nms(self, labels, boxes, scores):
        keep_mask = scores >= self.nms_score_threshold
        labels = labels[keep_mask]
        boxes = boxes[keep_mask]
        scores = scores[keep_mask]
        if scores.numel() == 0:
            return labels, boxes, scores

        keep_all = []
        for cls_id in labels.unique():
            cls_mask = labels == cls_id
            cls_indices = cls_mask.nonzero(as_tuple=False).flatten()
            keep = torchvision.ops.nms(
                boxes[cls_indices],
                scores[cls_indices],
                self.nms_iou_threshold,
            )
            keep_all.append(cls_indices[keep])

        keep = torch.cat(keep_all, dim=0)
        keep = keep[scores[keep].argsort(descending=True)]
        if self.nms_max_detections > 0:
            keep = keep[:self.nms_max_detections]
        return labels[keep], boxes[keep], scores[keep]
    
    # def forward(self, outputs, orig_target_sizes):
    def forward(self, outputs, orig_target_sizes):

        logits, boxes = outputs['pred_logits'], outputs['pred_boxes']
        # orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)         说明原图尺寸一般来自 target

        bbox_pred = torchvision.ops.box_convert(boxes, in_fmt='cxcywh', out_fmt='xyxy') #把预测框格式从：cx, cy, w, h转成x1, y1, x2, y2，最终评估和可视化一般都用左上角和右下角坐标。
        bbox_pred *= orig_target_sizes.repeat(1, 2).unsqueeze(1) #把归一化坐标还原成原图像素坐标。模型输出的框一般是 0 到 1 的归一化值。这一行乘以原图宽高，变成真实像素位置。

        if self.use_focal_loss: #如果模型使用 focal loss 风格分类输出，就走 sigmoid 多标签分支。
            scores = F.sigmoid(logits) #把分类 logits 转成分类置信度。得到的 scores 形状大概是：[B, Q, C]也就是每张图每个 query 对每个类别都有一个分类分数。
            if self.use_quality_score and 'pred_quality_logits' in outputs: #判断是否使用质量分数。必须同时满足两个条件： 配置里 use_quality_score=True，模型输出里有 pred_quality_logits
                quality = F.sigmoid(outputs['pred_quality_logits']) #把质量 logit 转成质量分数。
                if quality.dim() == 3:
                    quality = quality.squeeze(-1)
                quality = quality.clamp(min=1e-6) #把质量分数最小值限制为 1e-6。因为后面有幂运算：如果 quality 是 0，可能导致数值不稳定，或者把分数直接压成 0。加一个极小下限可以更稳。
                if self.quality_score_mode in ('residual', 'residual_calib', 'residual_calibration'): #判断是否使用 residual 模式。residual 模式是一种温和校准，不会像 p4/p7 那样强烈改变排序。
                    # Use quality as a gentle calibration gate so alpha=0 exactly recovers the base detector.意思是 residual 是温和门控，alpha=0 时完全恢复原检测器。
                    gate = 1.0 + self.quality_score_alpha * (quality - 0.5) #计算 gate。 如果：quality = 0.5，那么：gate = 1.0分数不变。如果：quality > 0.5gate 大于 1，分类分数略微提高。如果：quality < 0.5gate 小于 1，分类分数略微降低。
                    scores = scores * gate.clamp(min=1e-6).unsqueeze(-1) #用 gate 调整分类分数，同一个 query 的质量分数可以作用到所有类别分数上。
                else: #如果不是 residual 模式，就走 multiply 模式。最终 p4/p7 属于这个逻辑
                    if self.quality_score_power != 1.0: #如果 p 不等于 1，就先对质量分数做幂运算。
                        quality = quality.pow(self.quality_score_power) #计算：quality_score^p比如 p=4：quality = quality_score^4这一步会放大质量差异。高质量框还能保留较高分数，低质量框会被明显压低。
                    scores = scores * quality.unsqueeze(-1) #最终分数融合。
            scores, index = torch.topk(scores.flatten(1), self.num_top_queries, axis=-1) #把所有 query、所有类别的分数展平成一维，然后取 top-k。原来 scores 是：[B, Q, C]flatten(1) 后变成：[B, Q*C]然后取前 num_top_queries 个最高分检测结果。
            labels = index % self.num_classes #根据展平后的索引恢复类别编号。因为展平时是把 query 和类别揉在一起了。取模可以得到类别：label = index % num_classes
            index = index // self.num_classes #根据展平索引恢复 query 编号。整除类别数可以得到这个检测结果来自哪个 query。
            boxes = bbox_pred.gather(dim=1, index=index.unsqueeze(-1).repeat(1, 1, bbox_pred.shape[-1])) #根据 top-k 选出来的 query index，把对应的预测框取出来。
            #最后得到：scores: top-k 分数、labels: top-k 类别、boxes: top-k 框。rtdetr_postprocessor.py 的创新点二作用：把分类分数 cls_score 和质量头输出 quality_score 结合起来，用 quality_score 调整检测排序。
            
        else:
            scores = F.softmax(logits)[:, :, :-1]
            scores, labels = scores.max(dim=-1)
            if scores.shape[1] > self.num_top_queries:
                scores, index = torch.topk(scores, self.num_top_queries, dim=-1)
                labels = torch.gather(labels, dim=1, index=index)
                boxes = torch.gather(boxes, dim=1, index=index.unsqueeze(-1).tile(1, 1, boxes.shape[-1]))
        
        if self.deploy_mode:
            return labels, boxes, scores

        if self.remap_mscoco_category:
            from ...data.coco import mscoco_label2category
            labels = torch.tensor([mscoco_label2category[int(x.item())] for x in labels.flatten()])\
                .to(boxes.device).reshape(labels.shape)

        results = []
        for lab, box, sco in zip(labels, boxes, scores):
            if self.use_nms:
                lab, box, sco = self._classwise_nms(lab, box, sco)
            result = dict(labels=lab, boxes=box, scores=sco)
            results.append(result)
        
        return results
        

    def deploy(self, ):
        self.eval()
        self.deploy_mode = True
        return self 

    @property
    def iou_types(self, ):
        return ('bbox', )
