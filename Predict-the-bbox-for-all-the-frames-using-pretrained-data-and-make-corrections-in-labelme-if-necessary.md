I run this one in terminal(using pycharm with virtual environment) which would correctly show the processing of processing
```python
import cv2
import mmcv
import json
import base64
import numpy as np
import PIL.Image
import io
import os
import glob
from mmdet.apis import init_detector, inference_detector


def img_b64_to_arr(img_b64):
    f = io.BytesIO()
    f.write(base64.b64decode(img_b64))
    img_arr = np.array(PIL.Image.open(f))
    return img_arr


def img_arr_to_b64(img_arr):
    img_pil = PIL.Image.fromarray(img_arr)
    f = io.BytesIO()
    img_pil.save(f, format='PNG')
    img_bin = f.getvalue()
    if hasattr(base64, 'encodebytes'):
        img_b64 = base64.encodebytes(img_bin)
    else:
        img_b64 = base64.encodestring(img_bin)
    return img_b64


config_file = 'C:/Users/guangwei/mmdetection/configs/faster_rcnn/faster-rcnn_r50-caffe_fpn_ms-1x_coco-mouse.py'
checkpoint_file = 'C:/Users/guangwei/mmdetection/work_dirs/faster-rcnn_r50-caffe_fpn_ms-1x_coco-mouse/epoch_306.pth'

model = init_detector(config_file, checkpoint_file, device='cuda:1')


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.float32):
            return float(obj)
        return json.JSONEncoder.default(self, obj)


# Define directory containing images
dir_path = r'F:\Frames_2nd'

# Get all PNG files in the directory
img_files = glob.glob(os.path.join(dir_path, '*.png'))

# Progress bar initialization
total_imgs = len(img_files)
progress_bar_length = 50  # adjust based on your preference

print(f"Processing {total_imgs} images...")
for idx, img in enumerate(img_files):
    # Construct the output filename based on the image filename
    output_path = os.path.join(dir_path, os.path.basename(img).replace('.png', '.json'))

    # Check if JSON file already exists, if so, skip to the next image
    if os.path.exists(output_path):
        print(f"\rJSON file for {os.path.basename(img)} already exists. Skipping...")
        continue

    result = inference_detector(model, img)
    img_cv2 = cv2.imread(img)
    img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
    img_arr = np.array(img_rgb)
    img_b64 = img_arr_to_b64(img_arr).decode('utf-8')

    bboxes = result.pred_instances.bboxes.cpu().numpy()
    labels = result.pred_instances.labels.cpu().numpy()
    scores = result.pred_instances.scores.cpu().numpy()

    shapes = []
    for bbox, label, score in zip(bboxes, labels, scores):
        if label == 0:
            shape = {
                "label": "mouse",
                "points": [[float(bbox[0]), float(bbox[1])], [float(bbox[2]), float(bbox[3])]],
                "group_id": None,
                "description": "",
                "shape_type": "rectangle",
                "flags": {}
            }
            shapes.append(shape)

    output_data = {
        "version": "5.3.0",
        "flags": {},
        "shapes": shapes,
        "imagePath": os.path.basename(img),
        "imageData": img_b64,
        "imageHeight": img_arr.shape[0],
        "imageWidth": img_arr.shape[1]
    }

    with open(output_path, 'w') as f:
        json.dump(output_data, f, cls=NumpyEncoder)

    # Display the progress
    percent_done = (idx + 1) / total_imgs
    progress_chars = '>' * int(round(percent_done * progress_bar_length))
    spaces = ' ' * (progress_bar_length - len(progress_chars))
    print(f"\r[{progress_chars}{spaces}] {idx + 1}/{total_imgs} ({percent_done:.2%})", end="")

print("\nProcessing completed!")
```