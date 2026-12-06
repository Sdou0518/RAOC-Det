import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_base_grid(b, h, w, device, dtype):
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype),
        torch.arange(w, device=device, dtype=dtype),
        indexing="ij",
    )
    return torch.stack([xx, yy], dim=-1).unsqueeze(0).repeat(b, 1, 1, 1)


def warp_feature_by_pixel_offset(x, offset_xy):
    b, _, h, w = x.shape
    base_grid = _make_base_grid(b, h, w, x.device, x.dtype)
    sample_grid = base_grid + offset_xy.permute(0, 2, 3, 1)
    gx = 2.0 * sample_grid[..., 0] / max(w - 1, 1) - 1.0
    gy = 2.0 * sample_grid[..., 1] / max(h - 1, 1) - 1.0
    grid = torch.stack([gx, gy], dim=-1)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def resize_pixel_offset(offset_xy, size):
    old_h, old_w = offset_xy.shape[-2:]
    new_h, new_w = size
    if (old_h, old_w) == (new_h, new_w):
        return offset_xy
    offset = F.interpolate(offset_xy, size=size, mode="bilinear", align_corners=False)
    offset = offset.clone()
    offset[:, 0] *= float(new_w) / max(float(old_w), 1.0)
    offset[:, 1] *= float(new_h) / max(float(old_h), 1.0)
    return offset


def _target_image_size(target, boxes):
    spatial_size = getattr(boxes, "spatial_size", None)
    if spatial_size is not None:
        return float(spatial_size[1]), float(spatial_size[0])

    for key in ("size", "orig_size"):
        size = target.get(key, None)
        if size is not None and torch.as_tensor(size).numel() >= 2:
            size = torch.as_tensor(size).flatten()
            return float(size[0].item()), float(size[1].item())
    return None, None


def _as_normalized_cxcywh(boxes, target):
    if boxes.numel() == 0:
        return boxes.reshape(-1, 4)
    if float(boxes.detach().max().item()) <= 1.5:
        return boxes

    img_w, img_h = _target_image_size(target, boxes)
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


def _draw_gaussian_box_heatmap(heatmap, box):
    h, w = heatmap.shape
    cx, cy, bw, bh = box
    xc = cx * w
    yc = cy * h
    box_w = torch.clamp(bw * w, min=2.0)
    box_h = torch.clamp(bh * h, min=2.0)

    x1 = int(torch.clamp(xc - box_w / 2.0, 0, w - 1).item())
    y1 = int(torch.clamp(yc - box_h / 2.0, 0, h - 1).item())
    x2 = int(torch.clamp(xc + box_w / 2.0, 0, w - 1).item())
    y2 = int(torch.clamp(yc + box_h / 2.0, 0, h - 1).item())
    if x2 <= x1 or y2 <= y1:
        return

    yy, xx = torch.meshgrid(
        torch.arange(y1, y2 + 1, device=heatmap.device, dtype=heatmap.dtype),
        torch.arange(x1, x2 + 1, device=heatmap.device, dtype=heatmap.dtype),
        indexing="ij",
    )
    sigma_x = torch.clamp(box_w / 6.0, min=1e-3)
    sigma_y = torch.clamp(box_h / 6.0, min=1e-3)
    gauss = torch.exp(-(((xx - xc) ** 2) / (2.0 * sigma_x ** 2) + ((yy - yc) ** 2) / (2.0 * sigma_y ** 2)))
    heatmap[y1:y2 + 1, x1:x2 + 1] = torch.maximum(heatmap[y1:y2 + 1, x1:x2 + 1], gauss)


def _box_offset_mask(box, feat_h, feat_w, device, dtype):
    heatmap = torch.zeros((feat_h, feat_w), device=device, dtype=dtype)
    _draw_gaussian_box_heatmap(heatmap, box)
    if heatmap.max() <= 0:
        return None
    expanded = F.max_pool2d((heatmap > 0).to(dtype)[None, None], kernel_size=5, stride=1, padding=2)[0, 0] > 0
    return expanded


def build_box_offset_targets(targets, feat_h, feat_w, device, dtype): #用目标框生成特征图上的 offset 标签。
    b = len(targets)
    field_label = torch.zeros((b, 2, feat_h, feat_w), device=device, dtype=dtype)
    mask = torch.zeros((b, 1, feat_h, feat_w), device=device, dtype=dtype)
    weight_label = torch.zeros((b, 1), device=device, dtype=dtype)

    for bi, tgt in enumerate(targets):
        if "boxes" not in tgt or "rgb_boxes" not in tgt:
            continue

        ir_boxes = _as_normalized_cxcywh(tgt["boxes"].to(device=device, dtype=dtype), tgt)
        rgb_boxes = _as_normalized_cxcywh(tgt["rgb_boxes"].to(device=device, dtype=dtype), tgt)
        rgb_valid = tgt.get("rgb_boxes_valid", None)
        if rgb_valid is not None:
            rgb_valid = rgb_valid.to(device=device, dtype=torch.bool)

        if ir_boxes.numel() == 0 or rgb_boxes.numel() == 0:
            continue

        n = min(ir_boxes.shape[0], rgb_boxes.shape[0])
        field_sum = torch.zeros((2, feat_h, feat_w), device=device, dtype=dtype)
        mask_sum = torch.zeros((1, feat_h, feat_w), device=device, dtype=dtype)

        for i in range(n):
            if rgb_valid is not None and not bool(rgb_valid[i].item()):
                continue
            obj_mask = _box_offset_mask(ir_boxes[i], feat_h, feat_w, device, dtype)
            if obj_mask is None:
                continue
            obj_mask = obj_mask.to(dtype)
            dx = (rgb_boxes[i, 0] - ir_boxes[i, 0]) * feat_w
            dy = (rgb_boxes[i, 1] - ir_boxes[i, 1]) * feat_h
            field_sum[0] += dx * obj_mask
            field_sum[1] += dy * obj_mask
            mask_sum[0] += obj_mask

        valid_mask = mask_sum > 0
        if bool(valid_mask.any().item()):
            field_label[bi] = field_sum / mask_sum.clamp(min=1.0)
            mask[bi] = valid_mask.to(dtype)
            weight_label[bi, 0] = 1.0

    return field_label, mask, weight_label


def build_center_offset_targets(targets, feat_h, feat_w, device, dtype, mode="box", box_alpha=1.0):
    if mode not in ("box", "template"):
        raise ValueError(f"Clean RAZB-OC only supports box offset labels, got: {mode}")
    return build_box_offset_targets(targets, feat_h, feat_w, device, dtype)


def build_global_center_offset_targets(targets, feat_h, feat_w, device, dtype):
    b = len(targets)
    field_label = torch.zeros((b, 2, feat_h, feat_w), device=device, dtype=dtype)
    mask = torch.zeros((b, 1, feat_h, feat_w), device=device, dtype=dtype)
    weight_label = torch.zeros((b, 1), device=device, dtype=dtype)

    for bi, tgt in enumerate(targets):
        if "boxes" not in tgt or "rgb_boxes" not in tgt:
            continue

        ir_boxes = _as_normalized_cxcywh(tgt["boxes"].to(device=device, dtype=dtype), tgt)
        rgb_boxes = _as_normalized_cxcywh(tgt["rgb_boxes"].to(device=device, dtype=dtype), tgt)
        rgb_valid = tgt.get("rgb_boxes_valid", None)
        if rgb_valid is not None:
            rgb_valid = rgb_valid.to(device=device, dtype=torch.bool)

        if ir_boxes.numel() == 0 or rgb_boxes.numel() == 0:
            continue

        n = min(ir_boxes.shape[0], rgb_boxes.shape[0])
        ir_boxes = ir_boxes[:n]
        rgb_boxes = rgb_boxes[:n]
        if rgb_valid is not None:
            rgb_valid = rgb_valid[:n]
            if not bool(rgb_valid.any().item()):
                continue
            ir_boxes = ir_boxes[rgb_valid]
            rgb_boxes = rgb_boxes[rgb_valid]

        if ir_boxes.numel() == 0 or rgb_boxes.numel() == 0:
            continue

        dx = (rgb_boxes[:, 0] - ir_boxes[:, 0]).mean() * float(feat_w)
        dy = (rgb_boxes[:, 1] - ir_boxes[:, 1]).mean() * float(feat_h)
        field_label[bi, 0].fill_(dx)
        field_label[bi, 1].fill_(dy)
        mask[bi, 0].fill_(1.0)
        weight_label[bi, 0] = 1.0

    return field_label, mask, weight_label


def _expand_level_values(value, n, name):
    if isinstance(value, (list, tuple)):
        if len(value) != n:
            raise ValueError(f"{name} must have {n} values, got {len(value)}")
        return list(value)
    return [value for _ in range(n)]


def _expand_xy_weight(value, n):
    if value is None:
        return [[1.0, 1.0] for _ in range(n)]
    if isinstance(value, (list, tuple)) and len(value) == n and all(isinstance(v, (list, tuple)) for v in value):
        return [list(v) for v in value]
    return [list(value) for _ in range(n)]


def _normalize_level_modes(level_modes, n):
    if level_modes is None:
        level_modes = ["detail", "warp", "zero"]
    if len(level_modes) != n:
        raise ValueError(f"razb_oc_level_modes must have {n} values, got {len(level_modes)}")
    modes = [str(m).lower().replace("-", "_") for m in level_modes]
    allowed = {"detail", "warp", "zero"}
    for mode in modes:
        if mode not in allowed:
            raise ValueError(f"Unsupported RAZB-OC level mode: {mode}")
    return modes


def _loss_from_offset(offset, field_label, mask, xy_weight, loss_type, beta):
    xy_weight = offset.new_tensor(xy_weight).view(1, 2, 1, 1)
    if loss_type == "smooth_l1":
        loss_map = F.smooth_l1_loss(offset, field_label, beta=beta, reduction="none")
    elif loss_type == "l1":
        loss_map = (offset - field_label).abs()
    else:
        loss_map = (offset - field_label) ** 2
    return (loss_map * mask * xy_weight).sum() / mask.sum().clamp(min=1.0)


def _gate_loss(offset, field_label, mask, reliability, xy_weight, tau, bg_weight):
    xy_weight = offset.new_tensor(xy_weight).view(1, 2, 1, 1)
    err = ((offset - field_label).abs() * xy_weight).mean(dim=1, keepdim=True)
    target = torch.exp(-err / max(float(tau), 1e-6)) * mask
    weight = mask + (1.0 - mask) * float(bg_weight)
    with torch.cuda.amp.autocast(enabled=False):
        loss = F.binary_cross_entropy(
            reliability.float().clamp(1e-4, 1.0 - 1e-4),
            target.detach().float(),
            reduction="none",
        ).to(dtype=offset.dtype)
    return (loss * weight).sum() / weight.sum().clamp(min=1.0)


class RangeAwareOffsetBlock(nn.Module):
    """P4: dense candidate offset, range-aware loss, and aligned RGB output."""
#这个 block 主要用于 P4 层，功能是预测 dense offset、做 range-aware loss、输出对齐后的 RGB 特征。
    def __init__(
        self,
        channels,
        lambda_field=0.1,
        lambda_weight=1.0,
        offset_xy_weight=None,
        offset_label_mode="box",
        box_label_alpha=1.0,
        offset_loss_type="smooth_l1",
        offset_loss_beta=1.0,
        max_offset=8.0,
        candidate_radius=4.0, #候选偏移模板的半径。基础 offset 周围再扩展若干候选。
        candidate_temperature=0.25, #候选 softmax 的温度，越小选择越尖锐。
        candidate_selection="soft",
        candidate_zero_offset=False, # Include a zero-offset alignment candidate.
        candidate_bg_zero_weight=0.0, #背景区域选择零偏移候选的 loss 权重。
        candidate_bg_expand=2.0, #背景 mask 生成时，把目标区域向外扩展一点，避免目标边缘被当成背景。
        reliability_tau=1.5,
        gate_floor=0.0, #reliability 下限。如果大于 0，可以避免权重太小。
        gate_bg_weight=0.05, #reliability loss 的阈值/尺度参数。
        shared_channels=64, #RGB/IR 共享投影空间的通道数。
        offset_predictor="dense", #offset 预测器类型 只保留 dense candidate 主线。
        center_aux_weight=0.0, # Weight of the auxiliary center-offset loss.
        candidate_oracle_weight=0.0, #候选分类 oracle loss 权重，即让候选选择更接近真实 offset。
        target_offset_bg_loss_weight=0.0, #背景 offset 接近 0 的正则权重。
        target_offset_smooth_loss_weight=0.0,
        range_aware_offset=False, #是否启用 range-aware offset 监督
        range_aware_margin=0.0, #range-aware 的额外 margin
        range_aware_clip=True, #超出可表达范围的 offset 是否裁剪到边界
        range_aware_min_weight=0.0, #超范围样本的最低监督权重。在 P4 设置=0.35
        range_aware_soft_margin=0.0, #软降权的 margin，越超范围权重越低
        fusion_reliability_blend=0.0,
        fusion_reliability_power=1.0,
    ):
        super().__init__()
        predictor = str(offset_predictor).lower().replace("-", "_")
        if predictor != "dense":
            raise ValueError(f"Clean RAZB-OC only keeps the dense candidate predictor, got: {offset_predictor}")

        self.lambda_field = float(lambda_field)
        self.lambda_weight = float(lambda_weight)
        self.center_aux_weight = float(center_aux_weight)
        self.candidate_oracle_weight = float(candidate_oracle_weight)
        self.target_offset_bg_loss_weight = float(target_offset_bg_loss_weight)
        self.target_offset_smooth_loss_weight = float(target_offset_smooth_loss_weight)
        self.offset_xy_weight = offset_xy_weight if offset_xy_weight is not None else [1.0, 1.0]
        self.offset_label_mode = offset_label_mode
        self.box_label_alpha = float(box_label_alpha)
        self.offset_loss_type = str(offset_loss_type).lower()
        self.offset_loss_beta = float(offset_loss_beta)
        self.max_offset = float(max_offset)
        self.candidate_radius = float(candidate_radius)
        self.candidate_temperature = max(float(candidate_temperature), 1e-6)
        self.candidate_selection = str(candidate_selection).lower().replace("-", "_")
        if self.candidate_selection not in ("hard", "soft"):
            raise ValueError(
                f"candidate_selection must be 'hard' or 'soft', got: {candidate_selection}"
            )
        self.candidate_zero_offset = bool(candidate_zero_offset)
        self.candidate_bg_zero_weight = float(candidate_bg_zero_weight)
        self.candidate_bg_expand = float(candidate_bg_expand)
        self.reliability_tau = float(reliability_tau)
        self.gate_floor = float(gate_floor)
        self.gate_bg_weight = float(gate_bg_weight)
        self.range_aware_offset = bool(range_aware_offset)
        self.range_aware_margin = float(range_aware_margin)
        self.range_aware_clip = bool(range_aware_clip)
        self.range_aware_min_weight = float(range_aware_min_weight)
        self.range_aware_soft_margin = float(range_aware_soft_margin)
        self.fusion_reliability_blend = float(fusion_reliability_blend)
        self.fusion_reliability_power = float(fusion_reliability_power)

        shared_dim = max(16, min(int(shared_channels), channels))
        self.rgb_shared = nn.Sequential(
            nn.Conv2d(channels, shared_dim, 1, bias=False),
            nn.BatchNorm2d(shared_dim),
            nn.ReLU(inplace=True),
        )
        self.ir_shared = nn.Sequential(
            nn.Conv2d(channels, shared_dim, 1, bias=False),
            nn.BatchNorm2d(shared_dim),
            nn.ReLU(inplace=True),
        )
        self.offset_net = nn.Sequential( #定义 offset 预测网络
            nn.Conv2d(shared_dim * 3, 64, 1), #输入是 RGB_shared、IR_shared、RGB-IR差异 三部分拼接，所以通道是 shared_dim*3
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), #3x3 卷积提取局部跨模态错位信息
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 2, 3, padding=1), #最终输出 2 通道 offset，分别是 dx, dy
        )
        self.reliability_net = nn.Sequential( #定义可靠性预测网络，用来判断对齐后的 RGB 特征是否可信。
            nn.Conv2d(shared_dim * 3 + 1, 64, 1), #输入包括 aligned_shared、ir_shared、二者差异，以及一个相似度图 sim01，所以是 shared_dim*3+1
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 3, padding=1), #输出单通道 reliability map
            nn.Sigmoid(),
        )

        pattern = torch.tensor( #开始定义候选偏移模板
            [[0.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0], #五个候选方向：中心、左、右、上、下
             [-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]], #四个对角候选方向。这里用 0.5 是较小的对角偏移
            dtype=torch.float32,
        ) * self.candidate_radius #把单位模板乘以候选半径，例如 radius=4，候选偏移就是 0、±4、±2 等
        self.register_buffer("candidate_pattern", pattern.view(1, -1, 2, 1, 1), persistent=False) #把候选模板注册为 buffer，不参与训练，但会跟着模型放到 GPU。形状变成 [1, K, 2, 1, 1]，方便和 offset 相加
        self.latest_losses = {} #保存该模块最近一次 forward 产生的 loss
        self.latest_values = {}  #保存中间可视化/诊断值，例如 offset、candidate attention 等
        nn.init.zeros_(self.offset_net[-1].weight)
        nn.init.zeros_(self.offset_net[-1].bias)
        nn.init.zeros_(self.reliability_net[-2].weight)
        nn.init.constant_(self.reliability_net[-2].bias, 2.0)   #reliability 初始 bias 设为 2，sigmoid 后大约是 0.88，让训练初期不要过度压低 RGB 特征

    def _sample_candidates(self, feat, candidate_offsets): #定义函数，对每个候选 offset 都采样一次特征
        return torch.stack([ #把所有候选采样结果堆叠起来
            warp_feature_by_pixel_offset(feat, candidate_offsets[:, idx]) #使用第 idx 个候选 offset 对输入特征做 grid_sample warp
            for idx in range(candidate_offsets.shape[1]) #遍历所有候选 offset
        ], dim=1) #输出形状是 [B, K, C, H, W]，K 是候选数量

    def _forward_impl(self, ir_feat, rgb_feat): #核心前向函数，输入 IR 特征和 RGB 特征。
        if ir_feat.shape[-2:] != rgb_feat.shape[-2:]:
            rgb_feat = F.interpolate(rgb_feat, size=ir_feat.shape[-2:], mode="bilinear", align_corners=False)

        rgb_shared = self.rgb_shared(rgb_feat)
        ir_shared = self.ir_shared(ir_feat)
        offset_input = torch.cat([rgb_shared, ir_shared, rgb_shared - ir_shared], dim=1)
        base_offset = torch.tanh(self.offset_net(offset_input)) * self.max_offset  #预测基础 offset。tanh 把输出限制到 [-1,1]，再乘 max_offset 得到像素级偏移范围
        candidate_offsets = base_offset.unsqueeze(1) + self.candidate_pattern.to(base_offset.device, base_offset.dtype) #以基础 offset 为中心，加上 9 个候选偏移模板，得到候选 offset 集合
        if self.candidate_zero_offset: #如果启用 zero-offset candidate。
            candidate_offsets = candidate_offsets.clone() #复制一份，避免原地修改影响计算图。
            candidate_offsets[:, 0] = 0.0 #把第 0 个候选强制设为绝对零偏移。这里非常关键：这就是 zero-background 机制的候选基础

        rgb_candidates = self._sample_candidates(rgb_feat, candidate_offsets) #对原始 RGB 特征按照每个候选 offset 做 warp，得到 K 个 RGB 候选特征
        rgb_shared_candidates = self._sample_candidates(rgb_shared, candidate_offsets) #对共享空间 RGB 特征也做同样 warp，用于后面计算相似度
        sim = F.cosine_similarity(rgb_shared_candidates, ir_shared.unsqueeze(1), dim=2, eps=1e-6) #计算每个候选 RGB 特征和 IR 特征的余弦相似度。输出形状约为 [B, K, H, W]
        candidate_logits = sim / self.candidate_temperature #用温度缩放相似度。温度越低，softmax 越接近硬选择
        soft_attn = F.softmax(candidate_logits, dim=1)
        if self.candidate_selection == "hard":
            hard_index = soft_attn.argmax(dim=1)
            hard_attn = F.one_hot(
                hard_index, num_classes=soft_attn.shape[1]
            ).permute(0, 3, 1, 2).to(dtype=soft_attn.dtype)
            # Hard top-1 selection in the forward pass with soft gradients.
            attn = hard_attn - soft_attn.detach() + soft_attn
        else:
            attn = soft_attn

        aligned_rgb = (rgb_candidates * attn.unsqueeze(2)).sum(dim=1) #用候选权重加权融合 K 个 RGB warp 结果，得到最终对齐 RGB 特征
        aligned_shared = (rgb_shared_candidates * attn.unsqueeze(2)).sum(dim=1) #同样得到共享空间中的对齐 RGB 特征
        offset = (candidate_offsets * attn.unsqueeze(2)).sum(dim=1) #把候选 offset 按权重求和，得到最终 offset 场
        sim01 = ((sim.max(dim=1, keepdim=True).values + 1.0) * 0.5).clamp(0.0, 1.0) #取最大候选相似度，并从 [-1,1] 映射到 [0,1]，作为相似度可靠性提示
        reliability = self.reliability_net(torch.cat([aligned_shared, ir_shared, (aligned_shared - ir_shared).abs(), sim01], dim=1)) #把对齐 RGB、IR、二者差异、相似度提示一起输入可靠性网络，预测对齐结果可信度
        reliability = reliability * sim01 #用最大相似度进一步约束 reliability。相似度低的位置，即使网络预测高，也会被压低
        if self.gate_floor > 0.0:
            reliability = self.gate_floor + (1.0 - self.gate_floor) * reliability
        fused = aligned_rgb
        output_mode = "aligned_rgb_only"
        if self.fusion_reliability_blend > 0.0:
            gate = reliability.clamp(0.0, 1.0)
            if self.fusion_reliability_power != 1.0:
                gate = gate.pow(self.fusion_reliability_power)
            blend = max(0.0, min(1.0, self.fusion_reliability_blend))
            fused = aligned_rgb + blend * (1.0 - gate) * (ir_feat - aligned_rgb)
            output_mode = "reliability_blend"

        return {
            "ir_feat": ir_feat,
            "rgb_before": rgb_feat,
            "offset": offset,
            "offset_base": offset,
            "base_offset": base_offset,
            "rgb_full_warp": aligned_rgb,
            "rgb_after": fused,
            "rgb_weighted": fused,
            "modal_weight": reliability,
            "spatial_weight": sim01,
            "motion_gate": torch.ones_like(reliability),
            "fused": fused,
            "candidate_offsets": candidate_offsets,
            "candidate_logits": candidate_logits,
            "candidate_attn": attn,
            "candidate_selection": self.candidate_selection,
            "offset_predictor": "dense_candidate",
            "output_mode": output_mode,
        }

    def _range_aware_limit(self): #计算当前模块能表达的最大 offset 范围。
        return self.max_offset + self.candidate_radius + self.range_aware_margin #最大范围 = 基础 offset 最大值 + 候选半径 + margin。比如 8 + 4 = 12

#对于超出候选搜索范围的目标偏移，直接拟合会迫使模型学习不可表达的位移，从而破坏 offset 场稳定性。因此本文引入范围感知监督，将超范围标签裁剪到可表达边界，并根据超出程度对其监督权重进行软衰减。
    def _range_aware_target(self, field_label, mask): #定义 range-aware 标签处理函数。输入是真实 offset 标签和监督 mask
        if not self.range_aware_offset:
            return field_label, mask, mask[:, :1]

        limit = float(self._range_aware_limit()) #计算可表达 offset 上限
        if limit <= 0.0:
            return field_label, mask, mask[:, :1]

        overflow_x = (field_label[:, 0:1].abs() - limit).clamp_min(0.0) #计算 x 方向超出范围的部分。没超出就是 0
        overflow_y = (field_label[:, 1:2].abs() - limit).clamp_min(0.0)
        overflow = torch.maximum(overflow_x, overflow_y) #取 x/y 中超出更严重的那个
        in_range = (overflow <= 0.0).to(dtype=mask.dtype) #判断每个位置是否在可表达范围内
        range_mask = mask[:, :1] * in_range #得到“目标区域且 offset 在范围内”的 mask

        min_weight = max(0.0, min(1.0, self.range_aware_min_weight)) #限制最低权重在 0 到 1 之间
        if self.range_aware_soft_margin > 0.0 and min_weight < 1.0: #如果启用软降权
            fade = (overflow / self.range_aware_soft_margin).clamp(0.0, 1.0) #根据超出程度计算衰减比例。超得越多，fade 越接近 1
            range_weight = 1.0 - (1.0 - min_weight) * fade #把监督权重从 1 平滑降到 min_weight
        else:
            range_weight = in_range + (1.0 - in_range) * min_weight #范围内权重为 1，范围外权重为最低权重

        field_for_loss = field_label.clamp(min=-limit, max=limit) if self.range_aware_clip else field_label #如果启用 clip，就把超范围 offset 标签裁剪到可表达范围
        return field_for_loss, mask * range_weight, range_mask #返回处理后的 offset 标签、加权 mask、范围内 mask

#为稳定 offset 场学习，引入弱中心辅助监督作为正则项。
    def _center_aux_loss(self, offset, targets): #中心辅助 loss
        _, _, h, w = offset.shape
        center_label, center_mask, _ = build_global_center_offset_targets( #根据全局目标中心偏移生成辅助 offset 标签。
            targets,
            h,
            w,
            offset.device,
            offset.dtype,
        )
        if not bool((center_mask > 0).any().item()): #如果没有有效中心监督区域
            return None
        center_label, center_mask, _ = self._range_aware_target(center_label, center_mask) #中心辅助标签也经过 range-aware 处理
        if not bool((center_mask > 0).any().item()):
            return None
        return _loss_from_offset(
            offset,
            center_label,
            center_mask,
            self.offset_xy_weight,
            self.offset_loss_type,
            self.offset_loss_beta,
        )

    def forward(self, ir_feat, rgb_feat, targets=None):
        values = self._forward_impl(ir_feat, rgb_feat) #先执行候选 offset、warp、soft selection，得到对齐 RGB 和中间变量
        self.latest_values = values
        self.latest_losses = {}

        if self.training and targets is not None:
            _, _, h, w = values["ir_feat"].shape
            field_label, mask, _ = build_center_offset_targets(
                targets,
                h,
                w,
                values["ir_feat"].device,
                values["ir_feat"].dtype,
                mode=self.offset_label_mode,
                box_alpha=self.box_label_alpha,
            )
            if bool((mask > 0).any().item()):
                field_for_loss, mask_for_loss, range_mask = self._range_aware_target(field_label, mask) #对 offset 标签做 range-aware 处理
                loss_field = _loss_from_offset(
                    values["offset"],
                    field_for_loss,
                    mask_for_loss,
                    self.offset_xy_weight,
                    self.offset_loss_type,
                    self.offset_loss_beta,
                )

                if self.center_aux_weight > 0.0: #center aux 加入主 loss
                    center_loss = self._center_aux_loss(values["offset"], targets)
                    if center_loss is not None:
                        loss_field = loss_field + self.center_aux_weight * center_loss

#为增强候选偏移选择的可学习性，在目标区域内引入弱候选监督，使候选分布更接近真实偏移附近的候选。
                if self.candidate_oracle_weight > 0.0: # Enable candidate-selection supervision when weighted.
                    xy_weight = values["offset"].new_tensor(self.offset_xy_weight).view(1, 1, 2, 1, 1) #构造 x/y 权重，匹配 candidate offset 形状
                    dist = ((values["candidate_offsets"] - field_for_loss.unsqueeze(1)) ** 2 * xy_weight).sum(dim=2) #计算每个候选 offset 与真实 offset 标签的距离
                    target_index = dist.detach().argmin(dim=1) #选距离真实 offset 最近的候选作为 oracle label
                    ce_map = F.cross_entropy(values["candidate_logits"], target_index, reduction="none") #用交叉熵监督候选选择
                    valid = mask_for_loss[:, 0].sum() + 1e-6 #有效监督像素数
                    loss_field = loss_field + self.candidate_oracle_weight * (ce_map * mask_for_loss[:, 0]).sum() / valid

                if self.candidate_bg_zero_weight > 0.0: #启用背景零偏移候选监督
                    object_mask = mask[:, :1].clamp(0.0, 1.0)  #拿目标区域 mask
                    expand = int(round(self.candidate_bg_expand)) #读取目标区域扩展半径
                    if expand > 0:
                        kernel = 2 * expand + 1
                        object_mask = F.max_pool2d(object_mask, kernel_size=kernel, stride=1, padding=expand)
                    bg_mask = (1.0 - object_mask).clamp(0.0, 1.0) #背景区域 = 非目标区域
                    zero_index = torch.zeros( #构造背景候选标签 	values["candidate_logits"].shape = [B, K, H, W]，zero_index.shape = [B, H, W]
                        values["candidate_logits"].shape[0],
                        values["candidate_logits"].shape[2],
                        values["candidate_logits"].shape[3],
                        dtype=torch.long,
                        device=values["candidate_logits"].device,
                    )
                    ce_map = F.cross_entropy(values["candidate_logits"], zero_index, reduction="none") #监督背景区域选择第 0 个候选
                    valid = bg_mask[:, 0].sum() + 1e-6 #背景有效像素数量
                    loss_field = loss_field + self.candidate_bg_zero_weight * (ce_map * bg_mask[:, 0]).sum() / valid #只在背景区域计算 zero-offset candidate loss

                if self.target_offset_bg_loss_weight > 0.0:
                    bg_mask = (1.0 - range_mask.clamp(0.0, 1.0)).to(dtype=values["offset"].dtype)
                    valid = (bg_mask.sum() * values["offset"].shape[1]).clamp(min=1.0)
                    loss_field = loss_field + self.target_offset_bg_loss_weight * (values["offset"].abs() * bg_mask).sum() / valid

                if self.target_offset_smooth_loss_weight > 0.0: #启用平滑正则
                    smooth_terms = [] #创建平滑 loss 列表
                    if values["offset"].shape[-1] > 1: #如果宽度大于 1
                        smooth_terms.append((values["offset"][..., 1:] - values["offset"][..., :-1]).abs().mean()) #计算水平方向相邻位置 offset 差异
                    if values["offset"].shape[-2] > 1:
                        smooth_terms.append((values["offset"][..., 1:, :] - values["offset"][..., :-1, :]).abs().mean())
                    if smooth_terms:
                        loss_field = loss_field + self.target_offset_smooth_loss_weight * (sum(smooth_terms) / len(smooth_terms))

                loss_weight = _gate_loss( #计算 reliability/gate loss
                    values["offset"],
                    field_for_loss,
                    mask_for_loss,
                    values["modal_weight"],
                    self.offset_xy_weight,
                    self.reliability_tau,
                    self.gate_bg_weight,
                )
                self.latest_losses = {
                    "loss_field": loss_field * self.lambda_field,
                    "loss_weight": loss_weight * self.lambda_weight,
                }

        return values["fused"]


class GuidedDetailOffsetBlock(nn.Module):
    """P3: reuse the P4 offset and only add local RGB detail."""

    def __init__(
        self,
        channels,
        lambda_field=0.1,
        lambda_weight=1.0,
        offset_xy_weight=None,
        offset_label_mode="box",
        box_label_alpha=1.0,
        offset_loss_type="smooth_l1",
        offset_loss_beta=1.0,
        reliability_tau=1.5,
        gate_bg_weight=0.05,
        detail_alpha=0.15,
        detail_local_radius=1.5,
        detail_kernel=3,
        shared_channels=64,
    ):
        super().__init__()
        self.lambda_field = float(lambda_field)
        self.lambda_weight = float(lambda_weight)
        self.offset_xy_weight = offset_xy_weight if offset_xy_weight is not None else [1.0, 1.0]
        self.offset_label_mode = offset_label_mode
        self.box_label_alpha = float(box_label_alpha)
        self.offset_loss_type = str(offset_loss_type).lower()
        self.offset_loss_beta = float(offset_loss_beta)
        self.reliability_tau = float(reliability_tau)
        self.gate_bg_weight = float(gate_bg_weight)
        self.detail_alpha = float(detail_alpha)
        self.detail_local_radius = float(detail_local_radius)

        shared_dim = max(16, min(int(shared_channels), channels))
        self.rgb_shared = nn.Sequential(
            nn.Conv2d(channels, shared_dim, 1, bias=False),
            nn.BatchNorm2d(shared_dim),
            nn.ReLU(inplace=True),
        )
        self.ir_shared = nn.Sequential(
            nn.Conv2d(channels, shared_dim, 1, bias=False),
            nn.BatchNorm2d(shared_dim),
            nn.ReLU(inplace=True),
        )
        padding = int(detail_kernel) // 2
        self.local_offset_net = nn.Sequential(
            nn.Conv2d(shared_dim * 3, 32, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 2, int(detail_kernel), padding=padding),
        )
        self.reliability_net = nn.Sequential(
            nn.Conv2d(shared_dim * 3 + 1, 32, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, int(detail_kernel), padding=padding),
            nn.Sigmoid(),
        )
        self.latest_losses = {}
        self.latest_values = {}
        nn.init.zeros_(self.local_offset_net[-1].weight)
        nn.init.zeros_(self.local_offset_net[-1].bias)
        nn.init.zeros_(self.reliability_net[-2].weight)
        nn.init.constant_(self.reliability_net[-2].bias, 2.0)

    def _forward_impl(self, ir_feat, rgb_feat, guide_offset, guide_support=None):  #是当前低层的红外特征,可见光特征，主对齐层传下来的参考偏移。guide_support是引导强度 mask。代码里通常是 None，所以后面会变成全 1。
        if ir_feat.shape[-2:] != rgb_feat.shape[-2:]: #如果 RGB 特征和红外特征尺寸不一样，就把 RGB 特征缩放到红外特征同样大小。因为后面要在同一个特征坐标系里做采样。
            rgb_feat = F.interpolate(rgb_feat, size=ir_feat.shape[-2:], mode="bilinear", align_corners=False)
        raw_guide_offset = resize_pixel_offset(guide_offset, ir_feat.shape[-2:]) #把主对齐层的 offset 调整到当前 Detail 层的分辨率。
        if guide_support is None: #如果没有传入引导 mask，就创建一个全 1 的 mask。
            guide_support = ir_feat.new_ones((ir_feat.shape[0], 1, ir_feat.shape[-2], ir_feat.shape[-1]))
        elif guide_support.shape[-2:] != ir_feat.shape[-2:]: #如果传入了 guide_support，但尺寸不一致，就缩放到当前层大小。
            guide_support = F.interpolate(guide_support, size=ir_feat.shape[-2:], mode="bilinear", align_corners=False)
        guide_support = guide_support.to(dtype=ir_feat.dtype).clamp(0.0, 1.0) #把 guide_support 限制到 [0,1],也就是说，它是一个权重图：1 表示强使用引导偏移;0 表示不使用引导偏移
        guide_offset = raw_guide_offset * guide_support #用 guide_support 控制参考偏移强度

        base_rgb = warp_feature_by_pixel_offset(rgb_feat, guide_offset) #先用主对齐层给出的参考偏移，对当前低层 RGB 特征采样一次。
        rgb_shared = self.rgb_shared(base_rgb)
        ir_shared = self.ir_shared(ir_feat)
        local_offset = torch.tanh(self.local_offset_net(torch.cat([rgb_shared, ir_shared, rgb_shared - ir_shared], dim=1)))
        local_offset = local_offset * self.detail_local_radius * guide_support
        offset = guide_offset + local_offset
        rgb_warped = warp_feature_by_pixel_offset(rgb_feat, offset)
        rgb_detail = rgb_warped - base_rgb #只保留局部残差偏移带来的变化量。
        # Use the warped-minus-original RGB residual to limit added background texture.
        #所以 Detail 的本质不是“完整对齐”，而是“细节增量补偿”。

        aligned_shared = self.rgb_shared(rgb_warped)
        cos01 = ((F.cosine_similarity(aligned_shared, ir_shared, dim=1, eps=1e-6).unsqueeze(1) + 1.0) * 0.5).clamp(0.0, 1.0)
        #计算微调后的 RGB 特征和红外特征之间的余弦相似度。
        reliability = self.reliability_net(torch.cat([aligned_shared, ir_shared, (aligned_shared - ir_shared).abs(), cos01], dim=1)) * cos01
        #预测 Detail 层的可靠性图,输入包括：微调后的 RGB 共享特征,红外共享特征,二者差异,余弦相似度.最后再乘一次 cos01，意思是：如果相似度低，可靠性也要被压低。这主要用于训练里的 loss_weight，不是 Detail 输出的主体。

        guided_detail = rgb_detail * self.detail_alpha * guide_support
        #Detail 最终输出，rgb_detail是局部残差带来的细节变化；self.detail_alpha是细节强度系数，默认 0.15；guide_support是引导 mask。
        # 所以最终输出不是完整 RGB 特征，而是：小比例的局部细节增量
        return {
            "ir_feat": ir_feat,
            "rgb_before": rgb_feat,
            "offset": offset,
            "guide_offset": guide_offset,
            "guide_offset_raw": raw_guide_offset,
            "guide_support": guide_support,
            "rgb_guide_warp": base_rgb,
            "rgb_full_warp": rgb_warped,
            "rgb_after": guided_detail,
            "rgb_weighted": guided_detail,
            "modal_weight": reliability,
            "spatial_weight": cos01,
            "motion_gate": guide_support * self.detail_alpha,
            "fused": guided_detail,
            "warp_alpha": self.detail_alpha,
            "offset_predictor": "p4_guided_p3_detail",
        }

    def forward(self, ir_feat, rgb_feat, guide_offset, guide_support=None, targets=None):
        values = self._forward_impl(ir_feat, rgb_feat, guide_offset, guide_support=guide_support)
        self.latest_values = values
        self.latest_losses = {}

        if self.training and targets is not None:
            _, _, h, w = values["ir_feat"].shape
            field_label, mask, _ = build_center_offset_targets(
                targets,
                h,
                w,
                values["ir_feat"].device,
                values["ir_feat"].dtype,
                mode=self.offset_label_mode,
                box_alpha=self.box_label_alpha,
            )
            if bool((mask > 0).any().item()):
                loss_field = _loss_from_offset(
                    values["offset"],
                    field_label,
                    mask,
                    self.offset_xy_weight,
                    self.offset_loss_type,
                    self.offset_loss_beta,
                )
                loss_weight = _gate_loss(
                    values["offset"],
                    field_label,
                    mask,
                    values["modal_weight"],
                    self.offset_xy_weight,
                    self.reliability_tau,
                    self.gate_bg_weight,
                )
                self.latest_losses = {
                    "loss_field": loss_field * self.lambda_field,
                    "loss_weight": loss_weight * self.lambda_weight,
                }

        return values["fused"]


class RAZBOC(nn.Module):
    """Multiscale compensation: P3 detail, P4 aligned RGB, P5 zero background."""

    def __init__(
        self,
        channels_list,
        lambda_field=0.1,
        lambda_weight=1.0,
        offset_xy_weight=None,
        offset_label_mode="box",
        box_label_alpha=1.0,
        offset_loss_type="smooth_l1",
        offset_loss_beta=1.0,
        max_offset=8.0,
        level_modes=None,
        reliability_tau=1.5,
        gate_floor=0.0,
        candidate_radius=4.0,
        candidate_temperature=0.25,
        candidate_selection="soft",
        candidate_zero_offset=False,
        candidate_bg_zero_weight=0.0,
        candidate_bg_expand=2.0,
        gate_bg_weight=0.05,
        detail_alpha=0.15,
        detail_local_radius=1.5,
        detail_kernel=3,
        shared_channels=64,
        offset_predictor="dense",
        center_aux_weight=0.0,
        candidate_oracle_weight=0.0,
        target_offset_bg_loss_weight=0.0,
        target_offset_smooth_loss_weight=0.0,
        range_aware_offset=False,
        range_aware_margin=0.0,
        range_aware_clip=True,
        range_aware_min_weight=0.0,
        range_aware_soft_margin=0.0,
        fusion_reliability_blend=0.0,
        fusion_reliability_power=1.0,
    ):
        super().__init__()
        n = len(channels_list)
        self.level_modes = _normalize_level_modes(level_modes, n)
        field_values = _expand_level_values(lambda_field, n, "lambda_field")
        weight_values = _expand_level_values(lambda_weight, n, "lambda_weight")
        xy_values = _expand_xy_weight(offset_xy_weight, n)
        label_modes = _expand_level_values(offset_label_mode, n, "offset_label_mode")
        box_alphas = _expand_level_values(box_label_alpha, n, "box_label_alpha")
        max_offsets = _expand_level_values(max_offset, n, "max_offset")
        predictors = _expand_level_values(offset_predictor, n, "offset_predictor")
        center_aux_weights = _expand_level_values(center_aux_weight, n, "center_aux_weight")
        candidate_zero_offsets = _expand_level_values(candidate_zero_offset, n, "candidate_zero_offset")
        candidate_bg_zero_weights = _expand_level_values(candidate_bg_zero_weight, n, "candidate_bg_zero_weight")
        candidate_bg_expands = _expand_level_values(candidate_bg_expand, n, "candidate_bg_expand")
        candidate_oracle_weights = _expand_level_values(candidate_oracle_weight, n, "candidate_oracle_weight")
        target_bg_weights = _expand_level_values(target_offset_bg_loss_weight, n, "target_offset_bg_loss_weight")
        target_smooth_weights = _expand_level_values(target_offset_smooth_loss_weight, n, "target_offset_smooth_loss_weight")
        range_aware_flags = _expand_level_values(range_aware_offset, n, "range_aware_offset")
        range_aware_margins = _expand_level_values(range_aware_margin, n, "range_aware_margin")
        range_aware_clips = _expand_level_values(range_aware_clip, n, "range_aware_clip")
        range_aware_min_weights = _expand_level_values(range_aware_min_weight, n, "range_aware_min_weight")
        range_aware_soft_margins = _expand_level_values(range_aware_soft_margin, n, "range_aware_soft_margin")
        fusion_reliability_blends = _expand_level_values(fusion_reliability_blend, n, "fusion_reliability_blend")
        fusion_reliability_powers = _expand_level_values(fusion_reliability_power, n, "fusion_reliability_power")
        detail_alphas = _expand_level_values(detail_alpha, n, "detail_alpha")
        detail_local_radii = _expand_level_values(detail_local_radius, n, "detail_local_radius")
        detail_kernels = _expand_level_values(detail_kernel, n, "detail_kernel")

        blocks = []
        for idx, (channels, mode) in enumerate(zip(channels_list, self.level_modes)):
            if mode == "detail":
                blocks.append(GuidedDetailOffsetBlock(
                    channels,
                    lambda_field=field_values[idx],
                    lambda_weight=weight_values[idx],
                    offset_xy_weight=xy_values[idx],
                    offset_label_mode=label_modes[idx],
                    box_label_alpha=box_alphas[idx],
                    offset_loss_type=offset_loss_type,
                    offset_loss_beta=offset_loss_beta,
                    reliability_tau=reliability_tau,
                    gate_bg_weight=gate_bg_weight,
                    detail_alpha=detail_alphas[idx],
                    detail_local_radius=detail_local_radii[idx],
                    detail_kernel=detail_kernels[idx],
                    shared_channels=shared_channels,
                ))
            elif mode == "warp":
                blocks.append(RangeAwareOffsetBlock(
                    channels,
                    lambda_field=field_values[idx],
                    lambda_weight=weight_values[idx],
                    offset_xy_weight=xy_values[idx],
                    offset_label_mode=label_modes[idx],
                    box_label_alpha=box_alphas[idx],
                    offset_loss_type=offset_loss_type,
                    offset_loss_beta=offset_loss_beta,
                    max_offset=max_offsets[idx],
                    candidate_radius=candidate_radius,
                    candidate_temperature=candidate_temperature,
                    candidate_selection=candidate_selection,
                    candidate_zero_offset=candidate_zero_offsets[idx],
                    candidate_bg_zero_weight=candidate_bg_zero_weights[idx],
                    candidate_bg_expand=candidate_bg_expands[idx],
                    reliability_tau=reliability_tau,
                    gate_floor=gate_floor,
                    gate_bg_weight=gate_bg_weight,
                    shared_channels=shared_channels,
                    offset_predictor=predictors[idx],
                    center_aux_weight=center_aux_weights[idx],
                    candidate_oracle_weight=candidate_oracle_weights[idx],
                    target_offset_bg_loss_weight=target_bg_weights[idx],
                    target_offset_smooth_loss_weight=target_smooth_weights[idx],
                    range_aware_offset=range_aware_flags[idx],
                    range_aware_margin=range_aware_margins[idx],
                    range_aware_clip=range_aware_clips[idx],
                    range_aware_min_weight=range_aware_min_weights[idx],
                    range_aware_soft_margin=range_aware_soft_margins[idx],
                    fusion_reliability_blend=fusion_reliability_blends[idx],
                    fusion_reliability_power=fusion_reliability_powers[idx],
                ))
            else:
                blocks.append(nn.Identity())
        self.blocks = nn.ModuleList(blocks)
        self.latest_losses = {}

    def _collect_losses(self, block, loss_field, loss_weight, loss_count):
        latest = getattr(block, "latest_losses", {})
        if latest:
            loss_field = latest["loss_field"] if loss_field is None else loss_field + latest["loss_field"]
            loss_weight = latest["loss_weight"] if loss_weight is None else loss_weight + latest["loss_weight"]
            loss_count += 1
        return loss_field, loss_weight, loss_count

    def _finalize_losses(self, loss_field, loss_weight, loss_count):
        self.latest_losses = {}
        if loss_field is not None:
            divisor = max(loss_count, 1)
            self.latest_losses["loss_field"] = loss_field / divisor
            self.latest_losses["loss_weight"] = loss_weight / divisor

    def forward(self, ir_feats, rgb_feats, targets=None):
        assert len(ir_feats) == len(rgb_feats)

        out = [None for _ in ir_feats]
        loss_field = None
        loss_weight = None
        loss_count = 0
        guide_offset = None
        guide_support = None

        for idx, (block, ir_f, rgb_f, mode) in enumerate(zip(self.blocks, ir_feats, rgb_feats, self.level_modes)):
            if mode == "warp":
                out[idx] = block(ir_f, rgb_f, targets=targets)
                guide_offset = getattr(block, "latest_values", {}).get("offset", None)
                loss_field, loss_weight, loss_count = self._collect_losses(block, loss_field, loss_weight, loss_count)

        for idx, (block, ir_f, rgb_f, mode) in enumerate(zip(self.blocks, ir_feats, rgb_feats, self.level_modes)):
            if mode == "detail":
                if guide_offset is None:
                    guide_offset = ir_f.new_zeros((ir_f.shape[0], 2, ir_f.shape[-2], ir_f.shape[-1]))
                out[idx] = block(ir_f, rgb_f, guide_offset, guide_support=guide_support, targets=targets)
                loss_field, loss_weight, loss_count = self._collect_losses(block, loss_field, loss_weight, loss_count)
            elif mode == "zero":
                out[idx] = ir_f.new_zeros(ir_f.shape)

        for idx, value in enumerate(out):
            if value is None:
                out[idx] = ir_feats[idx].new_zeros(ir_feats[idx].shape)

        self._finalize_losses(loss_field, loss_weight, loss_count)
        return out
