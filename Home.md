Welcome to the Mouse_keypoint_detection wiki!

#Installation of mmpose

`conda create --name openmmlab python=3.8 -y`

`conda activate openmmlab`

Then install pytorch using
`pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu117`


`pip install -U openmim`
`mim install mmengine`
`mim install "mmcv>=2.0.1"`

`git clone https://github.com/open-mmlab/mmpose.git`
`cd mmpose`
`pip install -r requirements.txt`
`pip install -v -e .`

-v means verbose, or more output
-e means installing a project in editable mode,
thus any local modifications made to the code will take effect without reinstallation.


`mim install "mmpose>=1.1.0"`

test installation
`mim download mmpose --config td-hm_hrnet-w48_8xb32-210e_coco-256x192  --dest .`

`python demo/image_demo.py tests/data/coco/000000000785.jpg td-hm_hrnet-w48_8xb32-210e_coco-256x192.py td-hm_hrnet-w48_8xb32-210e_coco-256x192-0e67c616_20220913.pth --out-file vis_results.jpg --draw-heatmap`

