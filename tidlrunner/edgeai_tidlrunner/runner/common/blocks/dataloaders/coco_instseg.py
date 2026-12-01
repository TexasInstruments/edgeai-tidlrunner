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

import os

from pycocotools.cocoeval import COCOeval

from .coco_det import ObjectDetectionDataLoader
from ...settings.settings_help import register_help


class InstanceSegmentationDataLoader(ObjectDetectionDataLoader):
    """COCO-format instance segmentation: image loading and label mapping are shared with object detection;
    evaluate() reports COCO mask AP (iouType='segm') and box AP (iouType='bbox').

    Expects one prediction per frame in the instance segmentation postprocess format:
        {'boxes': (N, 6) [x1, y1, x2, y2, label, score] in image pixels, 'masks': N COCO RLE dicts}
    """
    def evaluate(self, run_data, **kwargs):
        label_offset_pred = kwargs.get('label_offset_pred', 0)
        num_frames = min(len(run_data), len(self.img_ids))
        bbox_results, segm_results = [], []
        for frame_idx in range(num_frames):
            pred = run_data[frame_idx]['output']
            image_id = self.img_ids[frame_idx]
            for box, rle in zip(pred['boxes'], pred['masks']):
                category_id = self._detection_label_to_catid(float(box[4]), label_offset_pred)
                if category_id < 1:  # coco categories start from 1
                    continue
                #
                common = dict(image_id=image_id, category_id=int(category_id), score=float(box[5]))
                bbox_results.append(dict(bbox=self._to_list(self._xyxy2xywh(box[:4])), **common))
                segm_results.append(dict(segmentation=rle, **common))
            #
        #
        accuracy = {}
        for iou_type, results, prefix in (('segm', segm_results, 'accuracy_mask_'), ('bbox', bbox_results, 'accuracy_')):
            ap, ap50 = 0.0, 0.0
            if len(results) > 0:
                coco_eval = COCOeval(self.coco_dataset, self.coco_dataset.loadRes(results), iouType=iou_type)
                coco_eval.params.imgIds = self.img_ids[:num_frames]
                coco_eval.evaluate()
                coco_eval.accumulate()
                coco_eval.summarize()
                ap, ap50 = coco_eval.stats[0], coco_eval.stats[1]
            #
            accuracy[f'{prefix}ap[.5:.95]%'] = ap * 100.0
            accuracy[f'{prefix}ap50%'] = ap50 * 100.0
        #
        return accuracy


class COCOInstanceSegmentationDataLoader(InstanceSegmentationDataLoader):
    pass


@register_help(
    section='dataloader',
    name='coco_instance_segmentation_dataloader',
    task_type='instance_segmentation'
)
def coco_instance_segmentation_dataloader(settings, name, path, label_path=None, **kwargs):
    if 'val' in os.path.split(path)[-1]:
        data_path = path
    else:
        data_path = os.path.join(path, 'val2017')
        label_path = label_path or os.path.join(path, 'annotations', 'instances_val2017.json')
    #
    return COCOInstanceSegmentationDataLoader(data_path, label_path, **kwargs)
