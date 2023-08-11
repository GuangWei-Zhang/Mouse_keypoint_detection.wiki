

---

### **Installation**

#### **1. Create a Conda Environment**
```bash
conda create --name mmdetection python=3.8 -y
```
This command uses Conda, a popular package, and environment management system, to create a new environment named "mmdetection" with Python version 3.8. The `-y` flag allows the creation without prompting the user for confirmation.

#### **2. Activate the Conda Environment**
```bash
conda activate mmdetection
```
This command activates the "mmdetection" environment you just created. Once activated, any Python libraries or packages you install will be isolated to this environment, ensuring no conflicts with other environments or the system's Python installation.

#### **3. Install PyTorch Related Libraries**
```bash
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu117
```
This command uses pip (the Python package manager) to install the PyTorch library (`torch`), its vision library (`torchvision`), and its audio library (`torchaudio`). The `--index-url` flag points pip to download the libraries compatible with CUDA 11.7, which is useful if you have a GPU that uses this CUDA version.

#### **4. Install OpenMIM and Related Libraries**
```bash
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.0"
```
- The first command installs the latest version of `openmim`, a tool to facilitate the use of various deep learning libraries.
- The next two commands use `mim` (from `openmim`) to install `mmengine` and `mmcv` (with a version greater than or equal to 2.0.0). Both are dependencies required for the subsequent steps.

#### **5. Clone the mmdetection Repository and Install It**
```bash
git clone https://github.com/open-mmlab/mmdetection.git
cd mmdetection
pip install -v -e .
```
- The first command clones the `mmdetection` repository from GitHub to your local machine.
- The second command navigates (`cd`) into the cloned repository directory.
- The third command uses pip to install `mmdetection` in "editable" mode (`-e` flag). This means any changes you make to the source code will immediately affect the installed package. The `-v` flag provides verbose output, so you see more details of the installation process.

#### **6. Install mmdetection using MIM**
```bash
mim install mmdet
```
This command uses `mim` to install `mmdet` which is a shorthand for the `mmdetection` library.

---

### **Verification of Installation**

#### **1. Download Configuration and Weights for a Model**
```bash
mim download mmdet --config rtmdet_tiny_8xb32-300e_coco --dest .
```
This command uses `mim` to download a specific configuration (`rtmdet_tiny_8xb32-300e_coco`) for the `mmdet` model. The downloaded files are saved in the current directory (`--dest .`).

#### **2. Test the Installation with a Demo Image**
```bash
python demo/image_demo.py demo/demo.jpg rtmdet_tiny_8xb32-300e_coco.py --weights rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth --device cpu
```
This command runs a demonstration on an image (`demo/demo.jpg`) using the `rtmdet_tiny_8xb32-300e_coco` configuration and the specified weights (`--weights`). The `--device cpu` flag ensures that the demo runs on the CPU, but this can be changed to `gpu` if you have a compatible GPU and want to utilize it.

---