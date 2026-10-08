# Generic Datasets

## ModelMaker / ModelComposer dataset formats

The Custom/Generic dataset format is inspired by the [COCO dataset](https://cocodataset.org/) format. Images are placed in the images folder, and annotations are in the JSON file.

This is also the same dataset format used by [Edge AI ModelComposer](https://dev.ti.com/modelcomposer/) and [edgeai-modelmaker](https://github.com/TexasInstruments/edgeai-tensorlab).

##### ModelMaker / ModelComposer Image Classification dataset format
* modelmaker_classification_dataloader: This is the data_name (a.k.a. dataloader.name) for the image classification dataset format used in ModelMaker / ModelComposer.

The format is as follows:
 * images
   * images are in this folder
 * annotations
   * instances.json

A field called category_id in each of the entries in the 'images' entry of the JSON file indicates the ground-truth category for each image.

An example for this dataset is here: http://software-dl.ti.com/jacinto7/esd/modelzoo/11_00_00/datasets/vision/animal_classification.zip

##### ModelMaker / ModelComposer Object Detection dataset format
* modelmaker_detection_dataloader: This is the data_name (a.k.a. dataloader.name) for the object detection dataset format used in ModelMaker / ModelComposer.

The format is as follows:
 * images
   * images are in this folder
 * annotations
   * instances.json

The 'bbox' fields in the JSON file indicate the bounding boxes for object detection ground truth.

An example for this dataset is here: http://software-dl.ti.com/jacinto7/esd/modelzoo/11_00_00/datasets/vision/tiscapes2017_driving.zip

##### ModelMaker / ModelComposer Semantic Segmentation dataset format
* modelmaker_segmentation_dataloader: This is the data_name (a.k.a. dataloader.name) for the semantic/instance segmentation dataset format used in ModelMaker / ModelComposer.

The format is as follows:
 * images
   * images are in this folder
 * annotations
   * instances.json

The 'segmentation' fields in the JSON file indicate the segmentation polygons for semantic segmentation or instance segmentation ground truth.

An example for this dataset is here: http://software-dl.ti.com/jacinto7/esd/modelzoo/11_00_00/datasets/vision/tiscapes2017_driving.zip

<hr>
