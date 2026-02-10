@echo off
REM Visualize Best/Worst Predictions from Training Data
REM Shows top 5 best and worst predictions based on Dice score

REM FAST MODE (no TTA, ~2 minutes)
python visualize_results.py ^
    --checkpoint "./checkpoints/pothole/best_model.pth" ^
    --data_root "./dataset" ^
    --output_dir "./visualizations" ^
    --img_size 512 ^
    --top_k 5 ^
    --threshold 0.5 ^
    --no_tta

REM SLOW MODE with TTA (uncomment below, comment above)
REM python visualize_results.py ^
REM     --checkpoint "./checkpoints/pothole/best_model.pth" ^
REM     --data_root "./dataset" ^
REM     --output_dir "./visualizations" ^
REM     --img_size 512 ^
REM     --top_k 5 ^
REM     --threshold 0.5 ^
REM     --use_tta

REM QUICK TEST (only 50 samples)
REM python visualize_results.py ^
REM     --checkpoint "./checkpoints/pothole/best_model.pth" ^
REM     --data_root "./dataset" ^
REM     --output_dir "./visualizations" ^
REM     --img_size 512 ^
REM     --top_k 5 ^
REM     --max_samples 50 ^
REM     --no_tta

pause
