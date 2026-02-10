@echo off
REM Run inference on new images
REM Usage: Edit the --input path to your image or folder

python visualize_inference.py ^
    --checkpoint "./checkpoints/pothole/best_model.pth" ^
    --input "./test_images" ^
    --output_dir "./inference_output" ^
    --img_size 512 ^
    --threshold 0.5 ^
    --use_tta ^
    --save_mask ^
    --save_overlay ^
    --save_comparison ^
    --overlay_color red ^
    --overlay_alpha 0.5

pause
