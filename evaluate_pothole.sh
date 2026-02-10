#!/bin/bash
# Evaluation script for Pothole Segmentation
# Evaluates on the training set with per-image Dice scores

CUDA_VISIBLE_DEVICES=0 \
python evaluate_pothole.py \
    --checkpoint "./checkpoints/pothole/best_model.pth" \
    --data_root "./dataset" \
    --output_path "./eval_results" \
    --img_size 336 \
    --threshold 0.5 \
    --save_predictions
