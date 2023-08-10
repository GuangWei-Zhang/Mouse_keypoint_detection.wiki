Here's a revised version of the GitHub wiki for `Mouse_keypoint_detection`:

---

# Welcome to the Mouse_keypoint_detection Wiki!

## Installation of mmpose

1. **Setting up the environment**: 

```bash
conda create --name openmmlab python=3.8 -y
conda activate openmmlab
```

2. **Install PyTorch**:

```bash
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu117
```

3. **Install OpenMIM and MMCV dependencies**:

```bash
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.1"
```

4. **Clone the mmpose repository and install its requirements**:

```bash
git clone https://github.com/open-mmlab/mmpose.git
cd mmpose
pip install -r requirements.txt
```

5. **Install mmpose in editable mode**:

This means that any local changes made to the code will be reflected without needing to reinstall the package.

```bash
pip install -v -e .
```

Note: 
- `-v` denotes verbose mode, providing detailed output.
- `-e` stands for "editable mode".

6. **Install the desired version of mmpose**:

```bash
mim install "mmpose>=1.1.0"
```

7. **Test your installation**:

```bash
mim download mmpose --config td-hm_hrnet-w48_8xb32-210e_coco-256x192  --dest .
python demo/image_demo.py tests/data/coco/000000000785.jpg td-hm_hrnet-w48_8xb32-210e_coco-256x192.py td-hm_hrnet-w48_8xb32-210e_coco-256x192-0e67c616_20220913.pth --out-file vis_results.jpg --draw-heatmap
```

## Training Procedure

1. **Install additional dependencies**:

```bash
pip install future tensorboard
```

2. **Initiate the training process**:

```bash
python tools/train.py configs/animal_2d_keypoint/topdown_heatmap/animalpose/my_hrnet.py --show
```

---
following is a typical training process
```
08/10 12:28:18 - mmengine - INFO - Epoch(train)  [1][ 50/375]  lr: 4.954910e-05  eta: 2:43:27  time: 0.656012  data_time: 0.165224  memory: 6625  loss: 0.002696  loss_kpt: 0.002696  acc_pose: 0.162686
08/10 12:28:40 - mmengine - INFO - Epoch(train)  [1][100/375]  lr: 9.959920e-05  eta: 2:16:56  time: 0.446850  data_time: 0.010678  memory: 6625  loss: 0.002215  loss_kpt: 0.002215  acc_pose: 0.566765
08/10 12:29:03 - mmengine - INFO - Epoch(train)  [1][150/375]  lr: 1.496493e-04  eta: 2:07:50  time: 0.446730  data_time: 0.010678  memory: 6625  loss: 0.001631  loss_kpt: 0.001631  acc_pose: 0.78974708/10 12:29:25 - mmengine - INFO - Epoch(train)  [1][200/375]  lr: 1.996994e-04  eta: 2:03:07  time: 0.447109  data_time: 0.010899  memory: 6625  loss: 0.001441  loss_kpt: 0.001441  acc_pose: 0.690917
08/10 12:29:47 - mmengine - INFO - Epoch(train)  [1][250/375]  lr: 2.497495e-04  eta: 2:00:09  time: 0.447281  data_time: 0.010751  memory: 6625  loss: 0.001412  loss_kpt: 0.001412  acc_pose: 0.654413
08/10 12:30:50 - mmengine - INFO - Epoch(train)  [1][300/375]  lr: 2.997996e-04  eta: 2:31:23  time: 1.263509  data_time: 0.821032  memory: 6625  loss: 0.001392  loss_kpt: 0.001392  acc_pose: 0.750274
08/10 12:31:13 - mmengine - INFO - Epoch(train)  [1][350/375]  lr: 3.498497e-04  eta: 2:25:01  time: 0.450123  data_time: 0.013262  memory: 6625  loss: 0.001351  loss_kpt: 0.001351  acc_pose: 0.628002
```