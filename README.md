
# ZRDNet: A Zero-Reference Retinex Decomposition Method for Low-Light Image Enhancement

Official implementation of **ZRDNet: A Zero-Reference Retinex Decomposition Method for Low-Light Image Enhancement**.

## Introduction
In this project, we use Python 3.7, Pytorch 1.13.1 and one NVIDIA RTX 4090 GPU. 

## Datasets and results
Training dataset are available here [LOLv2-real](https://pan.baidu.com/s/1pk0rlc1o8WEO5kmV-nbbtg?pwd=0397)

Testing dataset are available here [DICM](https://pan.baidu.com/s/10kSOxjr-GwcjgKL2PSLAlA?pwd=0211), [LIME](https://pan.baidu.com/s/1D3azJtIT3wDp10DULD5gOw?pwd=0212), [MEF](https://pan.baidu.com/s/1cAQTH8hvxtTVnkLCaUtUMQ?pwd=0213), [NPE](https://pan.baidu.com/s/17pzF3OTXvZ_bR69Hb8GZGA?pwd=0214), [VV](https://pan.baidu.com/s/1NiF89vSqKsTlm7hyU3M-rQ?pwd=0215)

## Requirements
Before training or testing, you need to prepare packages.you can run:
```
pip install requirements.txt
```

## Training

To train the model, you need to prepare our training dataset and put it into `./dataset`.

Check the dataset path in option.py, and then run:
```
python train.py
```

## Testing

The pretrained model is in the ./weights.

Check the model and image pathes in eval.py, and then run:

```
python test.py
```

The default dataset for testing is DICM. If you want to modify the training dataset, you can change the `--dataset_name` setting in `eval.py`.
