# Copyright (c) 2018-2026, Texas Instruments
# All Rights Reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""
Post-processing transforms for instance segmentation.

Every instance segmentation postprocess chain ends with the same prediction format per frame,
which is what the instance segmentation dataloaders' evaluate() consumes:

    {
      'boxes': np.ndarray (N, 6) float32 - x1, y1, x2, y2, label, score in original image pixels
      'masks': list of N COCO RLE dicts  - {'size': [h, w], 'counts': str}
    }

Masks are RLE-encoded inside the postprocess because the pipeline keeps the output of every frame
in memory until evaluation; dense full-resolution masks would not fit for a full COCO run.

Supported model output styles:
  * YOLO prototype style (Ultralytics YOLOv8-seg / YOLO11-seg raw ONNX export):
      output0: (1, 4 + num_classes + num_mask_coeffs, num_anchors)   box (cx, cy, w, h) | class scores | mask coeffs
      output1: (1, num_mask_coeffs, Hp, Wp)                           mask prototypes
    -> YoloSegDecode -> InstanceSegNMS -> InstanceSegProtoMasks
"""

import os
import copy

import numpy as np
import cv2
from pycocotools import mask as coco_mask

from .transforms import sigmoid, apply_label_offset, get_font_cv2, DetectionResizePad


def _squeeze_leading(tensor, ndim):
    tensor = np.asarray(tensor)
    while tensor.ndim > ndim and tensor.shape[0] == 1:
        tensor = tensor[0]
    #
    assert tensor.ndim == ndim, f'expected a tensor with {ndim} dims after squeezing, got shape {tensor.shape}'
    return tensor


def _empty_prediction():
    return dict(boxes=np.zeros((0, 6), dtype=np.float32), masks=[])


def nms_class_aware(boxes, scores, labels, iou_threshold, class_agnostic=False, max_wh=7680.0):
    """Greedy IoU NMS, vectorized per kept box. Classes are separated by offsetting boxes per label.
    Returns the indices of the kept boxes, in descending score order."""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int64)
    #
    offsets = 0.0 if class_agnostic else (labels.astype(np.float32) * max_wh)[:, None]
    b = boxes.astype(np.float32) + offsets
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = np.argsort(-scores, kind='stable')
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        inter_w = (np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest])).clip(0)
        inter_h = (np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest])).clip(0)
        inter = inter_w * inter_h
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_threshold]
    #
    return np.array(keep, dtype=np.int64)


class YoloSegDecode():
    """Decode the raw Ultralytics YOLO-seg detection tensor.

    Output: dict(dets=(N, 6) [x1, y1, x2, y2, label, score] in network-input pixels,
                 coeffs=(N, num_mask_coeffs), protos=(num_mask_coeffs, Hp, Wp))
    """
    def __init__(self, det_index=0, proto_index=1, num_classes=None, has_objectness=False, box_format='cxcywh',
                 score_fn=None, det_layout='auto', detection_threshold=0.001, pre_nms_top_k=30000, multi_label=False):
        assert box_format in ('cxcywh', 'xyxy'), f'unsupported box_format: {box_format}'
        assert det_layout in ('auto', 'channels_first', 'channels_last'), f'unsupported det_layout: {det_layout}'
        self.det_index = det_index
        self.proto_index = proto_index
        self.num_classes = num_classes
        self.has_objectness = has_objectness
        self.box_format = box_format
        self.score_fn = sigmoid if score_fn == 'sigmoid' else None
        self.det_layout = det_layout
        self.detection_threshold = detection_threshold if detection_threshold is not None else 0.0
        self.pre_nms_top_k = pre_nms_top_k
        self.multi_label = multi_label

    def __call__(self, tensor_list, info_dict):
        protos = _squeeze_leading(tensor_list[self.proto_index], 3).astype(np.float32)   # (nm, Hp, Wp)
        num_mask_coeffs = protos.shape[0]
        det = _squeeze_leading(tensor_list[self.det_index], 2).astype(np.float32)
        if self.det_layout == 'channels_first' or (self.det_layout == 'auto' and det.shape[0] < det.shape[1]):
            det = det.T                                                                 # (num_anchors, C)
        #
        num_extra = 4 + (1 if self.has_objectness else 0)
        num_classes = self.num_classes or (det.shape[1] - num_extra - num_mask_coeffs)
        assert det.shape[1] == num_extra + num_classes + num_mask_coeffs, \
            f'detection tensor width {det.shape[1]} does not match 4 box + {num_classes} classes + ' \
            f'{num_mask_coeffs} mask coeffs (objectness={self.has_objectness})'

        boxes = det[:, :4]
        scores = det[:, num_extra:num_extra + num_classes]
        coeffs = det[:, num_extra + num_classes:]
        scores = self.score_fn(scores) if self.score_fn else scores
        if self.has_objectness:
            objectness = det[:, 4:5]
            objectness = self.score_fn(objectness) if self.score_fn else objectness
            scores = scores * objectness
        #

        if self.multi_label:
            anchor_idx, labels = np.nonzero(scores > self.detection_threshold)
            conf = scores[anchor_idx, labels]
        else:
            labels = np.argmax(scores, axis=1)
            conf = scores[np.arange(len(scores)), labels]
            anchor_idx = np.nonzero(conf > self.detection_threshold)[0]
            labels, conf = labels[anchor_idx], conf[anchor_idx]
        #
        if self.pre_nms_top_k and len(conf) > self.pre_nms_top_k:
            top = np.argsort(-conf, kind='stable')[:self.pre_nms_top_k]
            anchor_idx, labels, conf = anchor_idx[top], labels[top], conf[top]
        #

        boxes = boxes[anchor_idx]
        if self.box_format == 'cxcywh':
            cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
            boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
        #
        dets = np.concatenate([boxes, labels[:, None].astype(np.float32), conf[:, None]], axis=1).astype(np.float32)
        return dict(dets=dets, coeffs=coeffs[anchor_idx], protos=protos), info_dict


class InstanceSegNMS():
    """Class-aware NMS on dets, applying the same selection to the per-instance mask data."""
    def __init__(self, nms_threshold=0.7, keep_top_k=300, class_agnostic=False):
        self.nms_threshold = nms_threshold
        self.keep_top_k = keep_top_k
        self.class_agnostic = class_agnostic

    def __call__(self, pred, info_dict):
        dets = pred['dets']
        if self.nms_threshold is not None and len(dets) > 0:
            keep = nms_class_aware(dets[:, :4], dets[:, 5], dets[:, 4], self.nms_threshold, self.class_agnostic)
        else:
            keep = np.argsort(-dets[:, 5], kind='stable')
        #
        if self.keep_top_k:
            keep = keep[:self.keep_top_k]
        #
        pred = dict(pred)
        pred['dets'] = dets[keep]
        pred['coeffs'] = pred['coeffs'][keep]
        return pred, info_dict


class InstanceSegProtoMasks():
    """Assemble masks from prototypes + coefficients, map boxes and masks to the original image and RLE-encode.

    Follows Ultralytics process_mask_native: mask logits = coeffs @ protos, drop the letterbox padding at
    prototype resolution, upsample directly to the original image size, threshold, crop to the box.
    """
    def __init__(self, resize_with_pad=False, mask_threshold=0.5, crop_to_box=True):
        self.resize_with_pad = resize_with_pad
        self.mask_threshold = mask_threshold
        self.crop_to_box = crop_to_box
        self.box_resize = DetectionResizePad(resize_with_pad=resize_with_pad, normalized_detections=False)

    def __call__(self, pred, info_dict):
        dets, coeffs, protos = pred['dets'], pred['coeffs'], pred['protos']
        if len(dets) == 0:
            return _empty_prediction(), info_dict
        #
        num_mask_coeffs, proto_h, proto_w = protos.shape
        in_h, in_w = info_dict['resize_shape'][:2]
        data_h, data_w = info_dict['data_shape'][:2]
        scale_x, scale_y = proto_w / in_w, proto_h / in_h

        # work on logits: upsampling logits and thresholding at logit(mask_threshold) matches
        # Ultralytics process_mask_native; upsampling sigmoid probabilities gives slightly thinner masks
        masks = (coeffs @ protos.reshape(num_mask_coeffs, -1)).reshape(-1, proto_h, proto_w)
        logit_threshold = float(np.log(self.mask_threshold / (1.0 - self.mask_threshold)))
        if self.resize_with_pad:
            left, top, right, bottom = info_dict['resize_border']
            t, b = int(round(top * scale_y)), proto_h - int(round(bottom * scale_y))
            l, r = int(round(left * scale_x)), proto_w - int(round(right * scale_x))
            masks = masks[:, t:b, l:r]
        #

        boxes, info_dict = self.box_resize(dets[:, :6].copy(), info_dict)
        rles = []
        for mask, box in zip(masks, boxes):
            mask = cv2.resize(mask, (data_w, data_h), interpolation=cv2.INTER_LINEAR) > logit_threshold
            if self.crop_to_box:
                # crop at full resolution (as in Ultralytics process_mask_native); cropping at prototype
                # resolution before upsampling blurs the box edges and costs mask AP
                x1, y1 = int(np.floor(box[0])), int(np.floor(box[1]))
                x2, y2 = int(np.ceil(box[2])), int(np.ceil(box[3]))
                cropped = np.zeros_like(mask)
                cropped[y1:y2, x1:x2] = mask[y1:y2, x1:x2]
                mask = cropped
            #
            rle = coco_mask.encode(np.asfortranarray(mask.astype(np.uint8)))
            rle['counts'] = rle['counts'].decode('utf-8')
            rles.append(rle)
        #
        return dict(boxes=boxes.astype(np.float32), masks=rles), info_dict


class InstanceSegImageSave():
    """Save overlays (masks + boxes + class names) for the first save_output_frames frames."""
    def __init__(self, save_output=False, save_output_frames=50, show_output=False, visualization_threshold=0.3,
                 alpha=0.5):
        self.save_output = save_output
        self.save_output_frames = save_output_frames or 0
        self.show_output = show_output
        self.visualization_threshold = visualization_threshold
        self.alpha = alpha
        self.output_frame_idx = 0
        self.color_map = None
        self.categories_map = None
        self.label_offset_pred = None

    def __call__(self, pred, info_dict):
        if self.output_frame_idx >= self.save_output_frames or not (self.save_output or self.show_output):
            self.output_frame_idx += 1
            return pred, info_dict
        #
        dataset_info = info_dict.get('dataset_info', None) or {}
        if self.color_map is None:
            self.color_map = dataset_info.get('color_map', None) or [(0, 255, 0)]
        #
        if self.categories_map is None:
            self.categories_map = {entry['id']: entry['name'] for entry in dataset_info.get('categories', [])}
        #
        if self.label_offset_pred is None:
            self.label_offset_pred = info_dict.get('label_offset_pred', None)
        #

        img_data = info_dict['data']
        img_data = copy.deepcopy(np.array(img_data) if not isinstance(img_data, np.ndarray) else img_data)
        boxes, masks = pred['boxes'], pred['masks']
        for box, rle in zip(boxes, masks):
            if box[5] < self.visualization_threshold:
                continue
            #
            label = int(box[4])
            color = np.array(self.color_map[label % len(self.color_map)], dtype=np.float32)
            mask = coco_mask.decode(rle).astype(bool)
            img_data[mask] = (img_data[mask] * (1.0 - self.alpha) + color * self.alpha).astype(img_data.dtype)
            pt1, pt2 = (int(box[0]), int(box[1])), (int(box[2]), int(box[3]))
            cv2.rectangle(img_data, pt1, pt2, color.tolist(), 2)
            category_id = apply_label_offset(label, self.label_offset_pred)
            name = self.categories_map.get(category_id, f'UNKNOWN_{category_id}')
            cv2.putText(img_data, f'{name} {box[5]:.2f}', (pt1[0], max(pt1[1] - 5, 10)), get_font_cv2(), 0.5,
                        color.tolist(), 1)
        #
        if self.save_output:
            save_dir = os.path.join(info_dict['run_dir'], 'outputs')
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, os.path.split(info_dict['data_path'])[-1])
            cv2.imwrite(save_path, img_data[:, :, ::-1])
        #
        if self.show_output:
            cv2.imshow('Instance Segmentation Result', img_data[:, :, ::-1])
            cv2.waitKey(5000)
        #
        self.output_frame_idx += 1
        return pred, info_dict
