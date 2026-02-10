@echo off
REM Training script for Pothole Segmentation using SAM3-UNet
REM Features: Dice Loss, Mixed Precision, LR Warmup, Early Stopping
REM 
REM IMPORTANT: Update the path to sam3.pt before running!

set CUDA_VISIBLE_DEVICES=0

python train_pothole.py ^
    --sam3_path "path/to/sam3.pt" ^
    --data_root "./dataset" ^
    --save_path "./checkpoints/pothole" ^
    --epoch 50 ^
    --lr 0.0002 ^
    --batch_size 8 ^
    --val_split 0.15 ^
    --seed 42 ^
    --num_workers 4 ^
    --img_size 512 ^
    --warmup_epochs 3 ^
    --early_stopping_patience 15 ^
    --use_amp ^
    --threshold 0.5

echo.
echo Training completed!
echo Check ./checkpoints/pothole/ for saved models
pause
