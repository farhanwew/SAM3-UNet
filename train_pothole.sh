#!/bin/bash
# Training script for Pothole Segmentation using SAM3-UNet
# Make sure you have downloaded the SAM3 pretrained weights (sam3.pt)

CUDA_VISIBLE_DEVICES=0 \
python train_pothole.py \
    --sam3_path "path/to/sam3.pt" \
    --data_root "./dataset" \
    --save_path "./checkpoints/pothole" \
    --epoch 30 \
    --lr 0.0002 \
    --batch_size 4 \
    --val_split 0.2 \
    --seed 42 \
    --num_workers 4 \
    --img_size 336
