import os
import argparse
from ultralytics import YOLO
import torch

def train_traffic_light(
    data_yaml,
    epochs=50,
    batch_size=16,
    img_size=640,
    device=None,
    project_dir='runs/train',
    name='traffic_light_model',
    pretrained='yolov8n.pt'
):
    """
    Train YOLOv8 model for traffic light detection
    
    Args:
        data_yaml: Path to dataset configuration YAML
        epochs: Number of training epochs
        batch_size: Batch size (adjust based on GPU memory, RTX2060 can use 16-32)
        img_size: Input image size
        device: Device to use ('cuda' for GPU, 'cpu' for CPU)
        project_dir: Directory to save training results
        name: Name of the training run
        pretrained: Pretrained model to start from
    """
    
    # Auto-detect device
    if device is None:
        if torch.cuda.is_available():
            device = 'cuda'
            print(f"CUDA available: {torch.cuda.get_device_name(0)}")
            print(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            device = 'cpu'
            print("CUDA not available, using CPU")
    
    # Load pretrained model
    print(f"\nLoading pretrained model: {pretrained}")
    model = YOLO(pretrained)
    
    # Start training
    print(f"\nStarting training for {epochs} epochs...")
    print(f"Batch size: {batch_size}")
    print(f"Image size: {img_size}")
    print(f"Device: {device}")
    
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        device=device,
        project=project_dir,
        name=name,
        exist_ok=True,
        
        # Training hyperparameters
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        pose=12.0,
        kobj=1.0,
        
        # Augmentation
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
        
        # Logging
        save_period=-1,
        cache=False,
        workers=4,
        cos_lr=True,
        close_mosaic=10,
        amp=True,
        fraction=1.0,
        patience=20,
        profile=False,
        freeze=None,
        multi_scale=False,
    )
    
    print(f"\nTraining completed!")
    print(f"Results saved to: {os.path.join(project_dir, name)}")
    
    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train YOLOv8 for traffic light detection')
    parser.add_argument('--data', type=str, 
                        default='D:/xm/新建文件夹/honglvdeng/config/traffic_light.yaml',
                        help='Path to dataset YAML file')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch', type=int, default=16, help='Batch size (16-32 for RTX2060)')
    parser.add_argument('--imgsz', type=int, default=640, help='Image size')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda/cpu)')
    parser.add_argument('--project', type=str, default='D:/xm/新建文件夹/honglvdeng/runs/train',
                        help='Project directory')
    parser.add_argument('--name', type=str, default='traffic_light_v1',
                        help='Experiment name')
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                        help='Pretrained model (yolov8n.pt, yolov8s.pt, yolov8m.pt)')
    
    args = parser.parse_args()
    
    train_traffic_light(
        data_yaml=args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        img_size=args.imgsz,
        device=args.device,
        project_dir=args.project,
        name=args.name,
        pretrained=args.model
    )
