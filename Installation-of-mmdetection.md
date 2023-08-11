`conda create --name mmdetection python=3.8 -y`

`conda activate mmdetection`

`pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu117`

```
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.0"
```

```
git clone https://github.com/open-mmlab/mmdetection.git
cd mmdetection
pip install -v -e .
```

```
mim install mmdet
```
Verification of installation
`mim download mmdet --config rtmdet_tiny_8xb32-300e_coco --dest .`

`python demo/image_demo.py demo/demo.jpg rtmdet_tiny_8xb32-300e_coco.py --weights rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth --device cpu`

