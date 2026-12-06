"""
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

COCO dataset which returns image_id for evaluation.
Mostly copy-paste from https://github.com/pytorch/vision/blob/13b35ff/references/detection/coco_utils.py
"""

import torch
import torch.utils.data

import torchvision
torchvision.disable_beta_transforms_warning()

from torchvision import datapoints
from PIL import Image

import os.path


from pycocotools import mask as coco_mask

from src.core import register


__all__ = ['CocoXDetection']


@register
class CocoXDetection(torchvision.datasets.VisionDataset):
    __inject__ = ['transforms']
    __share__ = ['remap_mscoco_category']

    def __init__(
        self,
        img_folder,
        ann_file,
        transforms,
        return_masks,
        remap_mscoco_category=False,
    ):
        super().__init__(img_folder, transforms)
        from pycocotools.coco import COCO
        self.coco = COCO(ann_file)
        self.ids = list(sorted(self.coco.imgs.keys()))

        self._transforms = transforms
        self.prepare = ConvertCocoPolysToMask(return_masks, remap_mscoco_category)
        self.img_folder = img_folder
        self.ann_file = ann_file
        self.return_masks = return_masks
        self.remap_mscoco_category = remap_mscoco_category

    def _get_img_info(self, id: int):
        return self.coco.loadImgs(id)[0]

    def _load_image(self, id: int) -> Image.Image:
        info = self._get_img_info(id)
        path = info.get("file_name_vis", info.get("file_name_rgb", info["file_name"]))
        return Image.open(os.path.join(self.root, path)).convert("RGB")

    def _load_image_X(self, id: int):
        info = self._get_img_info(id)

        vis_path = info.get(
            "file_name_rgb_ori",
            info.get("file_name_vis", info.get("file_name_rgb", info["file_name"]))
        )
        ir_path = info.get("file_name_ir", None)

        image_0 = Image.open(os.path.join(self.root, vis_path)).convert("RGB")

        if ir_path is None:
            path_1 = vis_path.replace('data_ir', 'data_rgb')
            path_1 = path_1.replace('jpeg', 'jpg')
            path_1 = path_1.replace('PreviewData', 'RGB')
            image_1 = Image.open(os.path.join(self.root, path_1)).convert("RGB")
        else:
            image_1 = Image.open(os.path.join(self.root, ir_path)).convert("RGB")

            # Important for AUBD/MBUDet:
            # RGB_ORI is sensed modality; IR is reference modality.
            # Resize RGB_ORI to IR size, not IR to RGB size.
            if image_0.size != image_1.size:
                image_0 = image_0.resize(image_1.size, Image.BILINEAR)

        return image_0, image_1


    def _load_target(self, id: int):
        return self.coco.loadAnns(self.coco.getAnnIds(id))



    def getitem_X(self, index: int):
        id = self.ids[index]
        image_0, image_1 = self._load_image_X(id)
        target = self._load_target(id)
        return image_0, image_1, target

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img0, img1, target = self.getitem_X(idx)
        image_id = self.ids[idx]
        target = {'image_id': image_id, 'annotations': target}

        img0, target = self.prepare(img0, target)

        # 保存原始尺寸。此时 img0 已经是 resize 到 IR 尺寸后的 RGB_ORI
        orig_w, orig_h = img0.size

        # 先把 rgb_boxes 暂存起来，不让 torchvision v2 transforms 看到第二套 BoundingBox
        rgb_boxes_xyxy = target.pop("rgb_boxes", None)
        rgb_boxes_valid = target.pop("rgb_boxes_valid", None)

        if 'boxes' in target:
            target['boxes'] = datapoints.BoundingBox(
                target['boxes'],
                format=datapoints.BoundingBoxFormat.XYXY,
                spatial_size=img0.size[::-1]
            )

        if 'masks' in target:
            target['masks'] = datapoints.Mask(target['masks'])

        if self._transforms is not None:
            img0, img1, target = self._transforms(img0, img1, target)

        # Restore normalized RGB boxes for the RAZB-OC offset loss.
        if rgb_boxes_xyxy is not None:
            rb = rgb_boxes_xyxy.float()
            rv = rgb_boxes_valid.bool() if rgb_boxes_valid is not None else torch.ones((rb.shape[0],), dtype=torch.bool)

            if rb.numel() == 0:
                target["rgb_boxes"] = rb.reshape(-1, 4)
                target["rgb_boxes_valid"] = rv
            else:
                x1, y1, x2, y2 = rb.unbind(-1)

                cx = (x1 + x2) / 2.0 / float(orig_w)
                cy = (y1 + y2) / 2.0 / float(orig_h)
                bw = (x2 - x1) / float(orig_w)
                bh = (y2 - y1) / float(orig_h)

                target["rgb_boxes"] = torch.stack([cx, cy, bw, bh], dim=-1).clamp(0, 1)
                target["rgb_boxes_valid"] = rv

        return img0, img1, target


def convert_coco_poly_to_mask(segmentations, height, width):
    masks = []
    for polygons in segmentations:
        rles = coco_mask.frPyObjects(polygons, height, width)
        mask = coco_mask.decode(rles)
        if len(mask.shape) < 3:
            mask = mask[..., None]
        mask = torch.as_tensor(mask, dtype=torch.uint8)
        mask = mask.any(dim=2)
        masks.append(mask)
    if masks:
        masks = torch.stack(masks, dim=0)
    else:
        masks = torch.zeros((0, height, width), dtype=torch.uint8)
    return masks


def _parse_bool_flag(value):
    if isinstance(value, str):
        return value.strip().lower() not in {"", "0", "false", "none", "no"}
    return bool(value)


def _get_rgb_box_valid(obj):
    for key in ("rgb_boxes_valid", "bbox_rgb_valid", "has_rgb"):
        if key in obj:
            return _parse_bool_flag(obj[key])
    return obj.get("bbox_rgb") is not None


class ConvertCocoPolysToMask(object):
    def __init__(self, return_masks=False, remap_mscoco_category=False):
        self.return_masks = return_masks
        self.remap_mscoco_category = remap_mscoco_category

    def __call__(self, image, target):
        w, h = image.size

        image_id = target["image_id"]
        image_id = torch.tensor([image_id])

        anno = target["annotations"]

        anno = [obj for obj in anno if 'iscrowd' not in obj or obj['iscrowd'] == 0]

        boxes = [obj["bbox"] for obj in anno]
        # guard against no boxes via resizing
        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        boxes[:, 0::2].clamp_(min=0, max=w)
        boxes[:, 1::2].clamp_(min=0, max=h)
        rgb_valid_list = [_get_rgb_box_valid(obj) for obj in anno]
        rgb_boxes = [
            obj["bbox_rgb"] if valid and obj.get("bbox_rgb") is not None else [0, 0, 0, 0]
            for obj, valid in zip(anno, rgb_valid_list)
        ]
        rgb_boxes_valid = torch.tensor(rgb_valid_list, dtype=torch.bool)
        rgb_boxes = torch.as_tensor(rgb_boxes, dtype=torch.float32).reshape(-1, 4)
        rgb_boxes[:, 2:] += rgb_boxes[:, :2]
        rgb_boxes[:, 0::2].clamp_(min=0, max=w)
        rgb_boxes[:, 1::2].clamp_(min=0, max=h)

        if self.remap_mscoco_category:
            classes = [mscoco_category2label[obj["category_id"]] for obj in anno]
        else:
            classes = [obj["category_id"] for obj in anno]
            
        classes = torch.tensor(classes, dtype=torch.int64)

        if self.return_masks:
            segmentations = [obj["segmentation"] for obj in anno]
            masks = convert_coco_poly_to_mask(segmentations, h, w)

        keypoints = None
        if anno and "keypoints" in anno[0]:
            keypoints = [obj["keypoints"] for obj in anno]
            keypoints = torch.as_tensor(keypoints, dtype=torch.float32)
            num_keypoints = keypoints.shape[0]
            if num_keypoints:
                keypoints = keypoints.view(num_keypoints, -1, 3)

        keep = (boxes[:, 3] > boxes[:, 1]) & (boxes[:, 2] > boxes[:, 0])
        boxes = boxes[keep]
        rgb_boxes = rgb_boxes[keep]
        rgb_boxes_valid = rgb_boxes_valid[keep]
        classes = classes[keep]
        if self.return_masks:
            masks = masks[keep]
        if keypoints is not None:
            keypoints = keypoints[keep]

        target = {}
        target["boxes"] = boxes
        target["rgb_boxes"] = rgb_boxes
        target["rgb_boxes_valid"] = rgb_boxes_valid
        target["labels"] = classes
        if self.return_masks:
            target["masks"] = masks
        target["image_id"] = image_id
        if keypoints is not None:
            target["keypoints"] = keypoints

        # for conversion to coco api
        area = torch.tensor([obj["area"] for obj in anno])
        iscrowd = torch.tensor([obj["iscrowd"] if "iscrowd" in obj else 0 for obj in anno])
        target["area"] = area[keep]
        target["iscrowd"] = iscrowd[keep]

        target["orig_size"] = torch.as_tensor([int(w), int(h)])
        target["size"] = torch.as_tensor([int(w), int(h)])
    
        return image, target


mscoco_category2name = {
    1: 'person',
    2: 'bicycle',
    3: 'car',
    4: 'motorcycle',
    5: 'airplane',
    6: 'bus',
    7: 'train',
    8: 'truck',
    9: 'boat',
    10: 'traffic light',
    11: 'fire hydrant',
    13: 'stop sign',
    14: 'parking meter',
    15: 'bench',
    16: 'bird',
    17: 'cat',
    18: 'dog',
    19: 'horse',
    20: 'sheep',
    21: 'cow',
    22: 'elephant',
    23: 'bear',
    24: 'zebra',
    25: 'giraffe',
    27: 'backpack',
    28: 'umbrella',
    31: 'handbag',
    32: 'tie',
    33: 'suitcase',
    34: 'frisbee',
    35: 'skis',
    36: 'snowboard',
    37: 'sports ball',
    38: 'kite',
    39: 'baseball bat',
    40: 'baseball glove',
    41: 'skateboard',
    42: 'surfboard',
    43: 'tennis racket',
    44: 'bottle',
    46: 'wine glass',
    47: 'cup',
    48: 'fork',
    49: 'knife',
    50: 'spoon',
    51: 'bowl',
    52: 'banana',
    53: 'apple',
    54: 'sandwich',
    55: 'orange',
    56: 'broccoli',
    57: 'carrot',
    58: 'hot dog',
    59: 'pizza',
    60: 'donut',
    61: 'cake',
    62: 'chair',
    63: 'couch',
    64: 'potted plant',
    65: 'bed',
    67: 'dining table',
    70: 'toilet',
    72: 'tv',
    73: 'laptop',
    74: 'mouse',
    75: 'remote',
    76: 'keyboard',
    77: 'cell phone',
    78: 'microwave',
    79: 'oven',
    80: 'toaster',
    81: 'sink',
    82: 'refrigerator',
    84: 'book',
    85: 'clock',
    86: 'vase',
    87: 'scissors',
    88: 'teddy bear',
    89: 'hair drier',
    90: 'toothbrush'
}

mscoco_category2label = {k: i for i, k in enumerate(mscoco_category2name.keys())}
mscoco_label2category = {v: k for k, v in mscoco_category2label.items()}
