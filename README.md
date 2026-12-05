
# ZRDNet: A Zero-Reference Retinex Decomposition Method for Low-Light Image Enhancement

Official implementation of **ZRDNet: A Zero-Reference Retinex Decomposition Method for Low-Light Image Enhancement**.

## Environment Setup

1. Create and activate a Conda environment with Python 3.7:

```bash
conda create -n zrdnet python=3.7 -y
conda activate zrdnet

# Example for CUDA 11.7
pip install torch==1.13.1 torchvision==0.14.1 --index-url [https://download.pytorch.org/whl/cu117](https://download.pytorch.org/whl/cu117)

# Or CPU-only
# pip install torch==1.13.1 torchvision==0.14.1

bash
pip install lpips opencv-python image-quality

bash
python train.py
