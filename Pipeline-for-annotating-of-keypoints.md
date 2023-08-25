# First, trim a short video clips using ffmpeg

Example
```python
ffmpeg -ss 00:00:00 -to 00:01:00 -i "G:/My Drive/Project/[1] Lateral septum AD agression/behavioral test/videos_clips/WIN_20230508_15_11_18_Pro.mp4" -c copy "G:/My Drive/Project/[1] Lateral septum AD agression/behavioral test/videos_clips/WIN_20230508_15_11_18_Pro_1min.mp4"
```

# Predict the keypoint using pretrained model

Example
```python
python demo/inferencer_demo.py "G:/My Drive/Project/[1] Lateral septum AD agression/behavioral test/videos_clips/WIN_20230508_15_11_18_Pro_1min.mp4" --pose2d configs/animal_2d_keypoint/topdown_heatmap/animalpose/my_hrnet_v7.py --pose2d-weights work_dirs/my_hrnet_v7/best_coco_AP_epoch_18_Alpha.pth --det-model C:/Users/guangwei/mmdetection/configs/faster_rcnn/faster-rcnn_r50-caffe_fpn_ms-1x_coco-mouse.py --det-weights C:/Users/guangwei/mmdetection/work_dirs/faster-rcnn_r50-caffe_fpn_ms-1x_coco-mouse/epoch_100.pth --draw-bbox --vis-out-dir "G:/My Drive/Project/[1] Lateral septum AD agression/behavioral test/videos_clips/WIN_20230508_15_11_18_Pro_1min" --show --pred-out-dir "G:/My Drive/Project/[1] Lateral septum AD agression/behavioral test/videos_clips/WIN_20230508_15_11_18_Pro_1min
```

Covert the prediction (Coco format) to labelme Format
```python
import os
import cv2
import json


# Define the body parts in the order they appear
body_parts = ["nose_tip", "right_ear", "left_ear", "neck", "right_side", "left_side", "tail_base"]

def extract_frames_from_video(video_path, output_folder):
    # Ensure the output folder exists
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Open the video file
    cap = cv2.VideoCapture(video_path)
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_filename = os.path.join(output_folder, f"frame{frame_count}.jpg")
        cv2.imwrite(frame_filename, frame)
        frame_count += 1

    cap.release()
    

def transform_predictions(predictions, output_folder):
    for prediction in predictions:
        frame_id = prediction["frame_id"]
        instances = prediction["instances"]

        # Assuming there's only one instance per frame as in your example
        instance = instances[0]
        keypoints = instance["keypoints"]

        point_annotations = []
        for i, point in enumerate(keypoints):
            annotation = {
                "label": body_parts[i],
                "points": [point],
                "group_id": None,
                "description": "",
                "shape_type": "point",
                "flags": {}
            }
            point_annotations.append(annotation)

        # Extracting bounding box
        bbox = instance["bbox"][0]
        top_left = [bbox[0], bbox[1]]
        bottom_right = [bbox[2], bbox[3]]
        rectangle_annotation = {
            "label": "bbox",
            "points": [top_left, bottom_right],
            "group_id": None,
            "description": "",
            "shape_type": "rectangle",
            "flags": {}
        }

        # Create the transformed data structure
        transformed_data = {
            "version": "4.5.6",  # or any other version you want
            "flags": {},
            "shapes": [rectangle_annotation] + point_annotations,
            "imageData": None,  # We're not adding image data in base64 format for now
            "imageHeight": 720,  # Assuming a default height; you may want to change this
            "imageWidth": 1280,  # Assuming a default width; you may want to change this
            "imagePath": f"frame{frame_id}.jpg"
        }

        # Save the transformed data
        with open(os.path.join(output_folder, f"frame{frame_id}.json"), 'w') as file:
            json.dump(transformed_data, file)

def process_video_json_pair(video_path, json_path, base_output_folder):
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_subfolder = os.path.join(base_output_folder, video_name)

    extract_frames_from_video(video_path, output_subfolder)

    with open(json_path, 'r') as file:
        predictions_data = json.load(file)
    
    transform_predictions(predictions_data, output_subfolder)

if __name__ == "__main__":
    input_folder = r"G:\Shared drives\Shared with Guangwei\PM05_PRNc_vglut2_Lc_Smaze"
    
    # Loop through all .avi files in the directory
    for filename in os.listdir(input_folder):
        if filename.endswith(".avi"):
            video_path = os.path.join(input_folder, filename)
            json_filename = filename.replace('.avi', '.json')
            json_path = os.path.join(input_folder, json_filename)
            
            if os.path.exists(json_path):  # Check if corresponding JSON file exists
                process_video_json_pair(video_path, json_path, input_folder)

```


# Correct the annotation in labelme

# convert the labelme corrected annotation back to coco
```python
import json
import os

def convert_to_target_format(source_data, image_id, annotation_id):
    # Extracting image details
    imagePath = source_data["imagePath"] # Add this line to extract imagePath from the source_data
    images = [{
        "id": image_id,
        "file_name": imagePath,
        "width": 1920, # You might want to change this to "width": source_data["imageWidth"]
        "height": 1080 # And this to "height": source_data["imageHeight"]
    }]
    

    
    # Parsing annotations
    annotations = []
    keypoints = []
    bbox = None
    num_keypoints = 0
    for shape in source_data["shapes"]:
        label = shape["label"]
        points = shape["points"]
        if label == "bbox":
            bbox = [points[0][0], points[0][1], points[1][0] - points[0][0], points[1][1] - points[0][1]]
        else:
            keypoints.extend([points[0][0], points[0][1], 2])
            num_keypoints += 1

    area = bbox[2] * bbox[3]
    annotations.append({
        "id": annotation_id,
        "image_id": image_id,
        "category_id": 1,
        "iscrowd": 0,
        "segmentation": [],
        "bbox": bbox,
        "area": area,
        "keypoints": keypoints,
        "num_keypoints": num_keypoints
    })
    
    return images, annotations

def combine_json_files_in_directory(directory):
    combined_data = {
        "info": {
            "description": "Converted Dataset",
            "version": "5.3.0",
            "year": 2023
        },
        "licenses": ["Unknown License"],
        "images": [],
        "annotations": [],
        "categories": [{
            "id": 1,
            "name": "mouse",
            "supercategory": "mouse",
            "keypoints": ['nose_tip', 'right_ear', 'left_ear', 'neck', 'right_side', 'left_side', 'tail_base'],
            "skeleton": [[1, 2], [1, 3], [2, 4], [3, 4], [4, 5], [4, 6], [5, 7], [6, 7]]
        }]
    }

    image_id = 1
    annotation_id = 1
    for filename in os.listdir(directory):
        if filename.endswith(".json"):
            with open(os.path.join(directory, filename), 'r') as f:
                data = json.load(f)
                images, annotations = convert_to_target_format(data, image_id, annotation_id)
                combined_data["images"].extend(images)
                combined_data["annotations"].extend(annotations)
                image_id += 1
                annotation_id += 1

    with open(r"G:\My Drive\Project\[1] Lateral septum AD agression\behavioral test\videos_clips\WIN_20230508_15_11_18_Pro_1min/train_annotations.json", "w") as outfile:
        json.dump(combined_data, outfile, indent=4)

# Specify the directory containing your .json files
directory = r"G:\My Drive\Project\[1] Lateral septum AD agression\behavioral test\videos_clips\WIN_20230508_15_11_18_Pro_1min\Charmi_corrected_annotation_train"
combine_json_files_in_directory(directory)
```


# retrain the model
```
python tools/train.py configs/animal_2d_keypoint/topdown_heatmap/animalpose/my_hrnet_v7.py
```
# Example configuration file
```
_base_ = ['../../../_base_/default_runtime.py',
          '../../../_base_/datasets/custom.py']

# runtime
train_cfg = dict(max_epochs=450, val_interval=5)

# optimizer
optim_wrapper = dict(optimizer=dict(
    type='Adam',
    lr=5e-4,
))

visualizer = dict(vis_backends=[
    dict(type='LocalVisBackend'),
    dict(type='TensorboardVisBackend'),
])

# learning policy
param_scheduler = [
    dict(
        type='LinearLR', begin=0, end=500, start_factor=0.001,
        by_epoch=False),  # warm-up
    dict(
        type='MultiStepLR',
        begin=0,
        end=210,
        milestones=[170, 200],
        gamma=0.1,
        by_epoch=True)
]

# automatically scaling LR based on the actual training batch size
auto_scale_lr = dict(base_batch_size=512)

# hooks
default_hooks = dict(checkpoint=dict(save_best='coco/AP', rule='greater'))

# codec settings
codec = dict(
    type='MSRAHeatmap', input_size=(256, 256), heatmap_size=(64, 64), sigma=2)

# model settings
model = dict(
    type='TopdownPoseEstimator',
    data_preprocessor=dict(
        type='PoseDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True),
    backbone=dict(
        type='HRNet',
        in_channels=3,
        extra=dict(
            stage1=dict(
                num_modules=1,
                num_branches=1,
                block='BOTTLENECK',
                num_blocks=(4, ),
                num_channels=(64, )),
            stage2=dict(
                num_modules=1,
                num_branches=2,
                block='BASIC',
                num_blocks=(4, 4),
                num_channels=(32, 64)),
            stage3=dict(
                num_modules=4,
                num_branches=3,
                block='BASIC',
                num_blocks=(4, 4, 4),
                num_channels=(32, 64, 128)),
            stage4=dict(
                num_modules=3,
                num_branches=4,
                block='BASIC',
                num_blocks=(4, 4, 4, 4),
                num_channels=(32, 64, 128, 256))),
        init_cfg=dict(
            type='Pretrained',
            #checkpoint='https://download.openmmlab.com/mmpose/'
            #'pretrain_models/hrnet_w32-36af842e.pth'),
            checkpoint='C:/Users/guangwei/mmpose/work_dirs/my_hrnet_v7/epoch_250.pth'),
    ),
    head=dict(
        type='HeatmapHead',
        in_channels=32,
        out_channels=7,
        deconv_out_channels=None,
        loss=dict(type='KeypointMSELoss', use_target_weight=True),
        decoder=codec),
    test_cfg=dict(
        flip_test=True,
        flip_mode='heatmap',
        shift_heatmap=True,
    ))

# base dataset settings
dataset_type = 'MyCustomDataset'
data_mode = 'topdown'
data_root = 'data/Charmi_v1/'

# pipelines
train_pipeline = [
    dict(type='LoadImage'),
    dict(type='GetBBoxCenterScale'),
    dict(type='RandomFlip', direction='horizontal'),
    dict(type='RandomHalfBody'),
    dict(type='RandomBBoxTransform'),
    dict(type='TopdownAffine', input_size=codec['input_size']),
    dict(type='GenerateTarget', encoder=codec),
    dict(type='PackPoseInputs')
]
val_pipeline = [
    dict(type='LoadImage'),
    dict(type='GetBBoxCenterScale'),
    dict(type='TopdownAffine', input_size=codec['input_size']),
    dict(type='PackPoseInputs')
]

# data loaders
train_dataloader = dict(
    batch_size=32,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_mode=data_mode,
        ann_file='annotation/train_annotations.json',
        data_prefix=dict(img='train/'),
        metainfo=dict(from_file='configs/_base_/datasets/custom.py'),
        pipeline=train_pipeline,
    ))
val_dataloader = dict(
    batch_size=32,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False, round_up=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_mode=data_mode,
        ann_file='annotation/val_annotations.json',
        data_prefix=dict(img='val/'),
        metainfo=dict(from_file='configs/_base_/datasets/custom.py'),
        test_mode=True,
        pipeline=val_pipeline,
    ))
test_dataloader = val_dataloader

# evaluators
val_evaluator = dict(
    type='CocoMetric', ann_file=data_root + 'annotation/val_annotations.json')
test_evaluator = val_evaluator

resume = True # resume checkpoints from a given path, the training will be resumed from the epoch when the checkpoint's is saved
load_from = 'C:/Users/guangwei/mmpose/work_dirs/my_hrnet_v7/epoch_400.pth' # load models as a pre-trained model from a given path
```




