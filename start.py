#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
红绿灯智能识别系统 - 启动脚本
提供菜单式操作界面
"""

import os
import sys
import subprocess
import platform

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

def print_header():
    """打印标题"""
    os.system('cls' if platform.system() == 'Windows' else 'clear')
    print("=" * 60)
    print("🚦 红绿灯智能识别系统")
    print("   基于 YOLOv8 | RTX2060 GPU 加速")
    print("=" * 60)
    print()

def print_menu():
    """打印主菜单"""
    print("请选择操作:")
    print()
    print("  [1] 📊 生成模拟训练数据")
    print("  [2] 🎯 开始训练模型")
    print("  [3] 🌐 启动测试网页服务")
    print("  [4] 📋 查看环境信息")
    print("  [0] ❌ 退出")
    print()

def check_python_env():
    """检查Python环境"""
    print("正在检查Python环境...")
    print(f"Python版本: {sys.version}")
    print(f"Python路径: {sys.executable}")
    print()
    
    # 检查必要的包
    required_packages = ['torch', 'ultralytics', 'flask', 'PIL', 'numpy']
    missing = []
    
    for pkg in required_packages:
        try:
            if pkg == 'PIL':
                __import__('PIL')
            else:
                __import__(pkg)
            print(f"✓ {pkg} 已安装")
        except ImportError:
            print(f"✗ {pkg} 未安装")
            missing.append(pkg)
    
    print()
    
    if missing:
        print(f"警告: 缺少以下包: {', '.join(missing)}")
        print("请运行: pip install -r requirements.txt")
        return False
    
    # 检查CUDA
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✓ CUDA 可用: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA版本: {torch.version.cuda}")
            print(f"  显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            print("⚠ CUDA 不可用，将使用CPU运行")
    except ImportError:
        print("⚠ 无法检测CUDA状态")
    
    return True

def generate_data():
    """生成模拟数据"""
    print_header()
    print("📊 生成模拟训练数据")
    print("-" * 60)
    print()
    
    # 默认参数
    default_train = 1000
    default_val = 200
    default_size = 640
    
    print(f"默认配置:")
    print(f"  - 训练集图片数量: {default_train}")
    print(f"  - 验证集图片数量: {default_val}")
    print(f"  - 图片尺寸: {default_size}x{default_size}")
    print()
    
    use_default = input("使用默认配置? (y/n): ").strip().lower()
    
    if use_default == 'n':
        try:
            train_count = int(input(f"训练集数量 ({default_train}): ") or default_train)
            val_count = int(input(f"验证集数量 ({default_val}): ") or default_val)
            img_size = int(input(f"图片尺寸 ({default_size}): ") or default_size)
        except ValueError:
            print("使用默认值...")
            train_count, val_count, img_size = default_train, default_val, default_size
    else:
        train_count, val_count, img_size = default_train, default_val, default_size
    
    print()
    print(f"开始生成数据:")
    print(f"  训练集: {train_count} 张")
    print(f"  验证集: {val_count} 张")
    print(f"  图片尺寸: {img_size}x{img_size}")
    print()
    
    # 构建命令
    script_path = os.path.join(PROJECT_ROOT, 'scripts', 'generate_data.py')
    cmd = [
        sys.executable, script_path,
        '--train', str(train_count),
        '--val', str(val_count),
        '--size', str(img_size)
    ]
    
    print(f"执行命令: {' '.join(cmd)}")
    print()
    print("-" * 60)
    
    # 运行
    subprocess.run(cmd, cwd=PROJECT_ROOT)
    
    print()
    print("-" * 60)
    print("数据生成完成!")
    input("\n按回车键返回菜单...")

def train_model():
    """训练模型"""
    print_header()
    print("🎯 训练红绿灯检测模型")
    print("-" * 60)
    print()
    
    # 检查数据是否存在
    data_yaml = os.path.join(PROJECT_ROOT, 'config', 'traffic_light.yaml')
    data_dir = os.path.join(PROJECT_ROOT, 'data', 'generated')
    
    if not os.path.exists(data_dir):
        print("⚠ 警告: 未找到生成的数据目录")
        print(f"  期望位置: {data_dir}")
        print("请先选择选项 [1] 生成模拟数据")
        input("\n按回车键返回菜单...")
        return
    
    # 默认训练参数
    default_epochs = 50
    default_batch = 16
    default_model = 'yolov8n.pt'
    
    print(f"默认训练配置:")
    print(f"  - 训练轮数 (epochs): {default_epochs}")
    print(f"  - 批次大小 (batch): {default_batch} (RTX2060 推荐 16-32)")
    print(f"  - 基础模型: {default_model}")
    print()
    print("模型选择说明:")
    print("  yolov8n.pt - 最小最快，适合实时检测")
    print("  yolov8s.pt - 小模型，平衡速度和精度")
    print("  yolov8m.pt - 中等模型，精度更高")
    print()
    
    use_default = input("使用默认配置? (y/n): ").strip().lower()
    
    if use_default == 'n':
        try:
            epochs = int(input(f"训练轮数 ({default_epochs}): ") or default_epochs)
            batch = int(input(f"批次大小 ({default_batch}): ") or default_batch)
            model = input(f"基础模型 ({default_model}): ").strip() or default_model
        except ValueError:
            print("使用默认值...")
            epochs, batch, model = default_epochs, default_batch, default_model
    else:
        epochs, batch, model = default_epochs, default_batch, default_model
    
    print()
    print(f"训练配置:")
    print(f"  训练轮数: {epochs}")
    print(f"  批次大小: {batch}")
    print(f"  基础模型: {model}")
    print()
    
    # 构建命令
    script_path = os.path.join(PROJECT_ROOT, 'scripts', 'train.py')
    cmd = [
        sys.executable, script_path,
        '--data', data_yaml,
        '--epochs', str(epochs),
        '--batch', str(batch),
        '--model', model,
        '--name', 'traffic_light_v1'
    ]
    
    print(f"执行命令: {' '.join(cmd)}")
    print()
    print("-" * 60)
    print("开始训练 (这可能需要较长时间)...")
    print("-" * 60)
    print()
    
    # 运行
    subprocess.run(cmd, cwd=PROJECT_ROOT)
    
    print()
    print("-" * 60)
    print("训练完成!")
    print(f"模型保存在: runs/train/traffic_light_v1/weights/")
    input("\n按回车键返回菜单...")

def start_web_server():
    """启动网页服务"""
    print_header()
    print("🌐 启动测试网页服务")
    print("-" * 60)
    print()
    
    # 检查是否有训练好的模型
    model_paths = [
        os.path.join(PROJECT_ROOT, 'runs', 'train', 'traffic_light_v1', 'weights', 'best.pt'),
        os.path.join(PROJECT_ROOT, 'runs', 'train', 'traffic_light_v1', 'weights', 'last.pt'),
    ]
    
    model_found = False
    for p in model_paths:
        if os.path.exists(p):
            model_found = True
            print(f"✓ 找到训练模型: {p}")
            break
    
    if not model_found:
        print("⚠ 未找到训练好的模型，将使用默认 yolov8n.pt 进行演示")
        print("  (默认模型可能无法准确识别红绿灯，建议先训练)")
    
    print()
    print("服务将在以下地址启动:")
    print("  本地访问: http://localhost:5000")
    print("  局域网访问: http://<你的IP>:5000")
    print()
    print("提示:")
    print("  - 可以点击页面上的按钮生成测试图片")
    print("  - 也可以上传自己的图片进行测试")
    print("  - 按 Ctrl+C 可以停止服务")
    print()
    
    input("按回车键启动服务...")
    
    # 构建命令
    script_path = os.path.join(PROJECT_ROOT, 'web', 'app.py')
    cmd = [sys.executable, script_path]
    
    print()
    print("=" * 60)
    print("服务已启动，请在浏览器中访问: http://localhost:5000")
    print("=" * 60)
    print()
    
    # 运行
    subprocess.run(cmd, cwd=PROJECT_ROOT)

def main():
    """主函数"""
    while True:
        print_header()
        print_menu()
        
        choice = input("请输入选项编号: ").strip()
        
        if choice == '1':
            generate_data()
        elif choice == '2':
            train_model()
        elif choice == '3':
            start_web_server()
        elif choice == '4':
            print_header()
            print("📋 环境信息")
            print("-" * 60)
            print()
            check_python_env()
            print()
            print("项目结构:")
            print(f"  项目根目录: {PROJECT_ROOT}")
            print(f"  配置文件: config/")
            print(f"  脚本文件: scripts/")
            print(f"  网页服务: web/")
            print(f"  数据目录: data/")
            print(f"  训练输出: runs/")
            print()
            input("按回车键返回菜单...")
        elif choice == '0':
            print()
            print("再见! 👋")
            sys.exit(0)
        else:
            print("\n无效选项，请重新选择。")
            input("按回车键继续...")

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n用户中断，退出程序。")
        sys.exit(0)
