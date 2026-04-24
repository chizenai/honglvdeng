import os
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import torch

class TrafficLightDetector:
    """红绿灯检测器类"""
    
    # 类别名称映射
    CLASS_NAMES = {
        0: 'red_light',
        1: 'green_light',
        2: 'yellow_light',
        3: 'red_arrow',
        4: 'green_arrow',
        5: 'yellow_arrow',
    }
    
    # 颜色映射（用于可视化）
    COLORS = {
        0: (255, 0, 0),      # 红灯 - 红色
        1: (0, 255, 0),      # 绿灯 - 绿色
        2: (255, 255, 0),    # 黄灯 - 黄色
        3: (255, 0, 0),      # 红箭头 - 红色
        4: (0, 255, 0),      # 绿箭头 - 绿色
        5: (255, 255, 0),    # 黄箭头 - 黄色
    }
    
    def __init__(self, model_path=None, device=None):
        """
        初始化检测器
        
        Args:
            model_path: 模型路径，如果为None则使用默认训练好的模型
            device: 计算设备 ('cuda' 或 'cpu')
        """
        if device is None:
            if torch.cuda.is_available():
                self.device = 'cuda'
                print(f"Using GPU: {torch.cuda.get_device_name(0)}")
            else:
                self.device = 'cpu'
                print("Using CPU")
        else:
            self.device = device
        
        # 加载模型
        if model_path is None:
            # 尝试查找最新的训练模型
            default_paths = [
                'runs/train/traffic_light_v1/weights/best.pt',
                'runs/train/traffic_light_v1/weights/last.pt',
                'yolov8n.pt',
            ]
            for path in default_paths:
                full_path = os.path.join(os.path.dirname(__file__), '..', path)
                if os.path.exists(full_path):
                    model_path = full_path
                    break
            
            if model_path is None:
                print("Warning: No trained model found, using default yolov8n.pt")
                model_path = 'yolov8n.pt'
        
        print(f"Loading model from: {model_path}")
        self.model = YOLO(model_path)
        self.model.to(self.device)
        print("Model loaded successfully!")
    
    def detect(self, image_source, conf_threshold=0.25, iou_threshold=0.45):
        """
        检测红绿灯
        
        Args:
            image_source: 图片路径、PIL Image或numpy数组
            conf_threshold: 置信度阈值
            iou_threshold: NMS的IOU阈值
        
        Returns:
            dict: 包含检测结果的字典
        """
        # 处理输入
        if isinstance(image_source, str):
            # 从文件路径加载
            image = cv2.imread(image_source)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif isinstance(image_source, Image.Image):
            # PIL Image转numpy
            image = np.array(image_source)
        elif isinstance(image_source, np.ndarray):
            # 已经是numpy数组
            image = image_source.copy()
        else:
            raise ValueError("Unsupported image source type")
        
        img_h, img_w = image.shape[:2]
        
        # 运行推理
        results = self.model(
            image,
            conf=conf_threshold,
            iou=iou_threshold,
            device=self.device,
            verbose=False
        )
        
        # 解析结果
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # 获取边界框坐标 (xyxy格式)
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    
                    # 获取置信度
                    confidence = float(box.conf[0].cpu().numpy())
                    
                    # 获取类别
                    class_id = int(box.cls[0].cpu().numpy())
                    class_name = self.CLASS_NAMES.get(class_id, f'unknown_{class_id}')
                    
                    detections.append({
                        'class_id': class_id,
                        'class_name': class_name,
                        'confidence': round(confidence, 4),
                        'bbox': {
                            'x1': float(x1),
                            'y1': float(y1),
                            'x2': float(x2),
                            'y2': float(y2),
                            'width': float(x2 - x1),
                            'height': float(y2 - y1)
                        },
                        'color': self.COLORS.get(class_id, (255, 255, 255))
                    })
        
        return {
            'image_size': {'width': img_w, 'height': img_h},
            'detections': detections,
            'count': len(detections)
        }
    
    def visualize(self, image_source, detections, draw_labels=True, draw_confidence=True):
        """
        在图片上绘制检测结果
        
        Args:
            image_source: 原始图片
            detections: 检测结果字典
            draw_labels: 是否绘制标签
            draw_confidence: 是否绘制置信度
        
        Returns:
            PIL Image: 绘制了检测框的图片
        """
        # 处理输入
        if isinstance(image_source, str):
            image = cv2.imread(image_source)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif isinstance(image_source, Image.Image):
            image = np.array(image_source)
        elif isinstance(image_source, np.ndarray):
            image = image_source.copy()
        else:
            raise ValueError("Unsupported image source type")
        
        # 绘制每个检测框
        for det in detections['detections']:
            bbox = det['bbox']
            x1, y1 = int(bbox['x1']), int(bbox['y1'])
            x2, y2 = int(bbox['x2']), int(bbox['y2'])
            
            color = det['color']
            
            # 绘制边界框
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            
            # 绘制标签
            if draw_labels:
                label = det['class_name']
                if draw_confidence:
                    label = f"{label} {det['confidence']:.2f}"
                
                # 计算文本大小
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.6
                thickness = 2
                text_size, _ = cv2.getTextSize(label, font, font_scale, thickness)
                
                # 绘制背景矩形
                cv2.rectangle(
                    image,
                    (x1, y1 - text_size[1] - 10),
                    (x1 + text_size[0], y1),
                    color,
                    -1
                )
                
                # 绘制文本（白色文字）
                cv2.putText(
                    image,
                    label,
                    (x1, y1 - 5),
                    font,
                    font_scale,
                    (255, 255, 255),
                    thickness
                )
        
        return Image.fromarray(image)


def demo():
    """演示函数"""
    # 创建检测器
    detector = TrafficLightDetector()
    
    # 创建一个测试图片（模拟红绿灯）
    from PIL import Image, ImageDraw
    
    # 创建一个简单的测试图
    test_img = Image.new('RGB', (640, 480), (135, 206, 235))
    draw = ImageDraw.Draw(test_img)
    
    # 绘制一个红灯
    draw.rectangle([280, 100, 360, 340], fill=(30, 30, 30), outline=(50, 50, 50), width=2)
    draw.ellipse([300, 120, 340, 160], fill=(255, 0, 0))  # 红灯亮
    draw.ellipse([300, 180, 340, 220], fill=(80, 80, 0))  # 黄灯灭
    draw.ellipse([300, 240, 340, 280], fill=(0, 80, 0))   # 绿灯灭
    
    # 保存测试图
    test_path = 'test_traffic_light.png'
    test_img.save(test_path)
    print(f"Test image saved to: {test_path}")
    
    # 进行检测
    print("\nRunning detection...")
    results = detector.detect(test_path)
    print(f"Detection results: {results}")
    
    # 可视化
    viz_img = detector.visualize(test_path, results)
    viz_path = 'test_result.png'
    viz_img.save(viz_path)
    print(f"Visualization saved to: {viz_path}")


if __name__ == '__main__':
    demo()
