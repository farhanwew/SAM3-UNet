python train_pothole_upa.py 
    --sam3_path ./pretrained/sam3.pt 
    --data_root ./data/pothole 
    --save_path ./checkpoints/upa_decoder 
    --epoch 50 
    --batch_size 8 
    --lr 0.0002 
    --img_size 512 
    --loss_type combined_focal 
    --use_amp
