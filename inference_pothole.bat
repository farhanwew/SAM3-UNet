@echo off
REM Inference script for Competition Test Set
REM Features: Test Time Augmentation, Mixed Precision
REM Generates submission.csv with RLE encoded masks

set CUDA_VISIBLE_DEVICES=0

python inference_pothole.py ^
    --checkpoint "./checkpoints/pothole/best_model.pth" ^
    --data_root "./dataset" ^
    --output_path "./submission" ^
    --img_size 512 ^
    --threshold 0.5 ^
    --save_masks ^
    --use_tta ^
    --use_amp

echo.
echo Inference completed!
echo Submit ./submission/submission.csv to the competition
pause
