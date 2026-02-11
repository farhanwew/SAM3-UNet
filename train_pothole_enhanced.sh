python train_pothole_enhanced.py 
    --sam3_path ./pretrained/sam3.pt 
    --data_root ./data/pothole 
    --save_path ./checkpoints/enhanced 
    --epoch 50 
    --batch_size 8 
    --lr 0.0002 
    --img_size 512 
    --use_amp
