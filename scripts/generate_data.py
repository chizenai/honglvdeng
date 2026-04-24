import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import argparse

# 红绿灯颜色配置
LIGHT_COLORS = {
    'red_light': {'on': (255, 0, 0), 'off': (80, 0, 0)},
    'green_light': {'on': (0, 255, 0), 'off': (0, 80, 0)},
    'yellow_light': {'on': (255, 255, 0), 'off': (80, 80, 0)},
}

ARROW_COLORS = {
    'red_arrow': {'on': (255, 0, 0), 'off': (80, 0, 0)},
    'green_arrow': {'on': (0, 255, 0), 'off': (0, 80, 0)},
    'yellow_arrow': {'on': (255, 255, 0), 'off': (80, 80, 0)},
}

# 类别索引
CLASS_MAP = {
    'red_light': 0,
    'green_light': 1,
    'yellow_light': 2,
    'red_arrow': 3,
    'green_arrow': 4,
    'yellow_arrow': 5,
}

def generate_background(width, height):
    """生成随机背景"""
    bg_type = random.choice(['sky', 'street', 'night'])
    
    if bg_type == 'sky':
        # 天空背景
        sky_colors = [
            (135, 206, 235),  # 蓝天
            (255, 192, 203),  # 粉色天空
            (70, 130, 180),   # 钢蓝
            (255, 218, 185),  # 桃色
        ]
        bg_color = random.choice(sky_colors)
        img = Image.new('RGB', (width, height), bg_color)
        
        # 添加一些云
        for _ in range(random.randint(0, 5)):
            cloud_x = random.randint(0, width)
            cloud_y = random.randint(0, height // 2)
            cloud_size = random.randint(30, 100)
            draw = ImageDraw.Draw(img)
            draw.ellipse(
                [cloud_x, cloud_y, cloud_x + cloud_size, cloud_y + cloud_size // 2],
                fill=(255, 255, 255, random.randint(150, 200)),
                outline=None
            )
    
    elif bg_type == 'street':
        # 街道背景
        img = Image.new('RGB', (width, height), (50, 50, 50))
        draw = ImageDraw.Draw(img)
        
        # 添加一些建筑物轮廓
        for _ in range(random.randint(2, 5)):
            building_x = random.randint(0, width)
            building_w = random.randint(50, 200)
            building_h = random.randint(100, 300)
            building_color = (
                random.randint(30, 80),
                random.randint(30, 80),
                random.randint(40, 90)
            )
            draw.rectangle(
                [building_x, height - building_h, building_x + building_w, height],
                fill=building_color
            )
        
        # 添加路灯
        for _ in range(random.randint(2, 4)):
            post_x = random.randint(50, width - 50)
            draw.rectangle([post_x - 2, height - 200, post_x + 2, height], fill=(100, 100, 100))
            draw.ellipse([post_x - 15, height - 215, post_x + 15, height - 185], fill=(255, 255, 200, 100))
    
    else:  # night
        # 夜晚背景
        img = Image.new('RGB', (width, height), (10, 10, 30))
        draw = ImageDraw.Draw(img)
        
        # 添加星星
        for _ in range(random.randint(20, 50)):
            star_x = random.randint(0, width)
            star_y = random.randint(0, height // 2)
            star_size = random.randint(1, 3)
            brightness = random.randint(200, 255)
            draw.ellipse(
                [star_x, star_y, star_x + star_size, star_y + star_size],
                fill=(brightness, brightness, brightness)
            )
    
    return img

def draw_traffic_light(img, x, y, light_type, is_vertical=True, size_scale=1.0):
    """绘制红绿灯"""
    draw = ImageDraw.Draw(img)
    
    # 红绿灯尺寸
    base_size = int(80 * size_scale)
    margin = int(10 * size_scale)
    
    if is_vertical:
        # 垂直红绿灯（圆形灯）
        light_height = int(base_size * 3.5)
        light_width = int(base_size * 1.5)
        
        # 外框
        box_x1, box_y1 = x, y
        box_x2, box_y2 = x + light_width, y + light_height
        
        # 绘制深色外壳
        draw.rectangle([box_x1, box_y1, box_x2, box_y2], fill=(30, 30, 30), outline=(50, 50, 50), width=2)
        
        # 绘制灯罩（圆角效果模拟）
        lamp_radius = int((light_width - 2 * margin) / 2)
        lamp_y = y + margin
        
        # 三个灯的位置
        lamp_positions = [
            (y + margin + lamp_radius, 'red_light'),
            (y + margin + 2 * lamp_radius + margin + lamp_radius, 'yellow_light'),
            (y + margin + 4 * lamp_radius + 2 * margin + lamp_radius, 'green_light'),
        ]
        
        # 确定哪个灯亮
        active_color = None
        if 'red' in light_type:
            active_color = 'red_light'
        elif 'yellow' in light_type:
            active_color = 'yellow_light'
        elif 'green' in light_type:
            active_color = 'green_light'
        
        for lamp_y, color_name in lamp_positions:
            is_active = (color_name == active_color)
            color = LIGHT_COLORS[color_name]['on' if is_active else 'off']
            
            # 绘制灯
            lamp_x = x + light_width // 2
            draw.ellipse(
                [lamp_x - lamp_radius, lamp_y - lamp_radius, 
                 lamp_x + lamp_radius, lamp_y + lamp_radius],
                fill=color
            )
            
            # 亮灯时添加光晕
            if is_active:
                # 外发光
                for i in range(3):
                    glow_radius = lamp_radius + 5 + i * 3
                    alpha = 80 - i * 20
                    draw.ellipse(
                        [lamp_x - glow_radius, lamp_y - glow_radius, 
                         lamp_x + glow_radius, lamp_y + glow_radius],
                        fill=(color[0], color[1], color[2], alpha),
                        outline=None
                    )
        
        return (box_x1, box_y1, box_x2, box_y2)
    
    else:
        # 箭头红绿灯
        arrow_size = int(base_size * 1.2)
        arrow_height = int(arrow_size * 1.2)
        total_width = int(arrow_size * 3.5)
        
        box_x1, box_y1 = x, y
        box_x2, box_y2 = x + total_width, y + arrow_height
        
        # 外壳
        draw.rectangle([box_x1, box_y1, box_x2, box_y2], fill=(30, 30, 30), outline=(50, 50, 50), width=2)
        
        # 确定箭头方向和颜色
        arrow_direction = random.choice(['left', 'straight', 'right'])
        
        active_color_name = None
        if 'red' in light_type:
            active_color_name = 'red_arrow'
        elif 'yellow' in light_type:
            active_color_name = 'yellow_arrow'
        elif 'green' in light_type:
            active_color_name = 'green_arrow'
        
        # 绘制箭头
        arrow_x = x + total_width // 2
        arrow_y = y + arrow_height // 2
        
        is_active = True  # 箭头灯就是这个类型，所以是亮的
        color = ARROW_COLORS[active_color_name]['on'] if is_active else ARROW_COLORS[active_color_name]['off']
        
        # 绘制箭头形状
        arrow_size_small = int(arrow_size * 0.8)
        
        if arrow_direction == 'left':
            # 左箭头
            points = [
                (arrow_x - arrow_size_small // 2, arrow_y),
                (arrow_x + arrow_size_small // 4, arrow_y - arrow_size_small // 2),
                (arrow_x + arrow_size_small // 4, arrow_y - arrow_size_small // 4),
                (arrow_x + arrow_size_small // 2, arrow_y - arrow_size_small // 4),
                (arrow_x + arrow_size_small // 2, arrow_y + arrow_size_small // 4),
                (arrow_x + arrow_size_small // 4, arrow_y + arrow_size_small // 4),
                (arrow_x + arrow_size_small // 4, arrow_y + arrow_size_small // 2),
            ]
        elif arrow_direction == 'right':
            # 右箭头
            points = [
                (arrow_x + arrow_size_small // 2, arrow_y),
                (arrow_x - arrow_size_small // 4, arrow_y - arrow_size_small // 2),
                (arrow_x - arrow_size_small // 4, arrow_y - arrow_size_small // 4),
                (arrow_x - arrow_size_small // 2, arrow_y - arrow_size_small // 4),
                (arrow_x - arrow_size_small // 2, arrow_y + arrow_size_small // 4),
                (arrow_x - arrow_size_small // 4, arrow_y + arrow_size_small // 4),
                (arrow_x - arrow_size_small // 4, arrow_y + arrow_size_small // 2),
            ]
        else:  # straight
            # 直行箭头
            points = [
                (arrow_x, arrow_y - arrow_size_small // 2),
                (arrow_x + arrow_size_small // 4, arrow_y),
                (arrow_x + arrow_size_small // 4, arrow_y + arrow_size_small // 2),
                (arrow_x - arrow_size_small // 4, arrow_y + arrow_size_small // 2),
                (arrow_x - arrow_size_small // 4, arrow_y),
            ]
        
        draw.polygon(points, fill=color)
        
        # 光晕效果
        if is_active:
            for i in range(3):
                glow_expand = 8 + i * 4
                alpha = 60 - i * 15
                draw.polygon(
                    [(p[0] + random.randint(-glow_expand//2, glow_expand//2), 
                      p[1] + random.randint(-glow_expand//2, glow_expand//2)) 
                     for p in points],
                    fill=(color[0], color[1], color[2], alpha)
                )
        
        return (box_x1, box_y1, box_x2, box_y2)

def add_noise(img):
    """添加噪声"""
    # 转换为numpy数组
    img_array = np.array(img)
    
    # 高斯噪声
    noise = np.random.normal(0, random.randint(5, 15), img_array.shape)
    noisy_img = np.clip(img_array + noise, 0, 255).astype(np.uint8)
    
    return Image.fromarray(noisy_img)

def generate_single_image(img_id, output_dir, img_size=(640, 640)):
    """生成单张图片和标注"""
    width, height = img_size
    
    # 生成背景
    img = generate_background(width, height)
    
    # 随机决定红绿灯数量 (1-3个)
    num_lights = random.randint(1, 3)
    
    annotations = []
    
    for i in range(num_lights):
        # 随机选择红绿灯类型
        light_types = list(CLASS_MAP.keys())
        light_type = random.choice(light_types)
        
        # 决定是圆形灯还是箭头灯
        is_vertical = 'arrow' not in light_type
        
        # 大小比例
        size_scale = random.uniform(0.5, 1.5)
        
        # 位置（确保不会超出边界太多）
        max_light_size = int(150 * size_scale)
        x = random.randint(50, width - max_light_size - 50)
        y = random.randint(50, height - max_light_size - 50)
        
        # 绘制红绿灯
        box_x1, box_y1, box_x2, box_y2 = draw_traffic_light(
            img, x, y, light_type, is_vertical=is_vertical, size_scale=size_scale
        )
        
        # YOLO格式: class_id x_center y_center width height (归一化)
        x_center = ((box_x1 + box_x2) / 2) / width
        y_center = ((box_y1 + box_y2) / 2) / height
        bbox_width = (box_x2 - box_x1) / width
        bbox_height = (box_y2 - box_y1) / height
        
        class_id = CLASS_MAP[light_type]
        annotations.append(f"{class_id} {x_center:.6f} {y_center:.6f} {bbox_width:.6f} {bbox_height:.6f}")
    
    # 添加一些噪声
    if random.random() > 0.5:
        img = add_noise(img)
    
    # 随机模糊
    if random.random() > 0.7:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))
    
    # 保存图片
    img_path = os.path.join(output_dir, 'images', f'{img_id}.jpg')
    img.save(img_path, quality=95)
    
    # 保存标注
    label_path = os.path.join(output_dir, 'labels', f'{img_id}.txt')
    with open(label_path, 'w') as f:
        for ann in annotations:
            f.write(ann + '\n')
    
    return img_path, label_path

def generate_dataset(num_train, num_val, output_dir, img_size=(640, 640)):
    """生成完整数据集"""
    # 创建目录结构
    os.makedirs(output_dir, exist_ok=True)
    
    # 训练集
    train_img_dir = os.path.join(output_dir, 'images', 'train')
    train_label_dir = os.path.join(output_dir, 'labels', 'train')
    os.makedirs(train_img_dir, exist_ok=True)
    os.makedirs(train_label_dir, exist_ok=True)
    
    # 验证集
    val_img_dir = os.path.join(output_dir, 'images', 'val')
    val_label_dir = os.path.join(output_dir, 'labels', 'val')
    os.makedirs(val_img_dir, exist_ok=True)
    os.makedirs(val_label_dir, exist_ok=True)
    
    print(f"Generating {num_train} training images...")
    for i in range(num_train):
        generate_single_image(f'train_{i:05d}', output_dir, img_size)
        if (i + 1) % 100 == 0:
            print(f"  Generated {i + 1}/{num_train} images")
    
    print(f"\nGenerating {num_val} validation images...")
    for i in range(num_val):
        generate_single_image(f'val_{i:05d}', output_dir, img_size)
        if (i + 1) % 50 == 0:
            print(f"  Generated {i + 1}/{num_val} images")
    
    print(f"\nDataset generated successfully!")
    print(f"Training images: {num_train}")
    print(f"Validation images: {num_val}")
    print(f"Output directory: {output_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate synthetic traffic light dataset')
    parser.add_argument('--train', type=int, default=1000, help='Number of training images')
    parser.add_argument('--val', type=int, default=200, help='Number of validation images')
    parser.add_argument('--output', type=str, default='D:/xm/新建文件夹/honglvdeng/data/generated', help='Output directory')
    parser.add_argument('--size', type=int, default=640, help='Image size (square)')
    
    args = parser.parse_args()
    
    generate_dataset(
        num_train=args.train,
        num_val=args.val,
        output_dir=args.output,
        img_size=(args.size, args.size)
    )
