@echo off
REM Evaluation script for Pothole Segmentation
REM Evaluates on the training set with per-image Dice scores

set CUDA_VISIBLE_DEVICES=0

python evaluate_pothole.py ^
    --checkpoint "./checkpoints/pothole/best_model.pth" ^
    --data_root "./dataset" ^
    --output_path "./eval_results" ^
    --img_size 512 ^
    --threshold 0.5 ^
    --save_predictions ^
    --use_tta ^
    --use_amp

echo.
echo Evaluation completed!
echo Check ./eval_results/ for per-image scores
pause
