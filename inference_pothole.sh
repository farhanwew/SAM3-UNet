#!/bin/bash
# Inference script for Competition Test Set
# Generates submission.csv with RLE encoded masks

CUDA_VISIBLE_DEVICES=0 \
python inference_pothole.py \
    --checkpoint "./checkpoints/pothole/best_model.pth" \
    --data_root "./dataset" \
    --output_path "./submission" \
    --img_size 336 \
    --threshold 0.5 \
    --save_masks
