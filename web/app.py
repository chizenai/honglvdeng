import os
import sys
import io
import base64
from flask import Flask, request, jsonify, send_from_directory, render_template_string
from flask_cors import CORS
from PIL import Image
import numpy as np

# 添加父目录到路径以便导入inference模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.inference import TrafficLightDetector

app = Flask(__name__)
CORS(app)  # 允许跨域请求

# 全局检测器实例
detector = None

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>红绿灯智能识别系统 - YOLO</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
        }
        
        .header {
            text-align: center;
            color: white;
            margin-bottom: 30px;
        }
        
        .header h1 {
            font-size: 2.5rem;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        
        .header p {
            font-size: 1.1rem;
            opacity: 0.9;
        }
        
        .main-content {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }
        
        @media (max-width: 900px) {
            .main-content {
                grid-template-columns: 1fr;
            }
        }
        
        .card {
            background: white;
            border-radius: 16px;
            padding: 24px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.2);
        }
        
        .card h2 {
            color: #333;
            margin-bottom: 20px;
            font-size: 1.3rem;
            border-bottom: 2px solid #667eea;
            padding-bottom: 10px;
        }
        
        .upload-area {
            border: 3px dashed #667eea;
            border-radius: 12px;
            padding: 40px 20px;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s ease;
            background: #f8f9ff;
        }
        
        .upload-area:hover {
            border-color: #764ba2;
            background: #f0f1ff;
        }
        
        .upload-area.dragover {
            border-color: #764ba2;
            background: #e8eaff;
        }
        
        .upload-icon {
            font-size: 3rem;
            margin-bottom: 15px;
        }
        
        .upload-text {
            color: #666;
            font-size: 1rem;
        }
        
        #fileInput {
            display: none;
        }
        
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 12px 30px;
            border-radius: 8px;
            font-size: 1rem;
            cursor: pointer;
            transition: all 0.3s ease;
            margin: 5px;
        }
        
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
        }
        
        .btn:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }
        
        .btn-secondary {
            background: linear-gradient(135deg, #28a745 0%, #20c997 100%);
        }
        
        .image-container {
            width: 100%;
            min-height: 300px;
            border: 2px solid #e0e0e0;
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
            margin-bottom: 15px;
        }
        
        .image-container img {
            max-width: 100%;
            max-height: 400px;
            object-fit: contain;
        }
        
        .placeholder-text {
            color: #999;
            font-size: 0.9rem;
        }
        
        .controls {
            margin-top: 15px;
        }
        
        .slider-group {
            margin-bottom: 15px;
        }
        
        .slider-group label {
            display: block;
            color: #555;
            margin-bottom: 5px;
            font-size: 0.9rem;
        }
        
        .slider-group input[type="range"] {
            width: 100%;
            height: 6px;
            border-radius: 3px;
            background: #ddd;
            outline: none;
            -webkit-appearance: none;
        }
        
        .slider-group input[type="range"]::-webkit-slider-thumb {
            -webkit-appearance: none;
            width: 18px;
            height: 18px;
            border-radius: 50%;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            cursor: pointer;
        }
        
        .results-panel {
            margin-top: 15px;
        }
        
        .result-item {
            background: #f8f9ff;
            border-radius: 8px;
            padding: 12px;
            margin-bottom: 10px;
            border-left: 4px solid #667eea;
        }
        
        .result-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
        }
        
        .class-name {
            font-weight: bold;
            font-size: 1rem;
        }
        
        .confidence {
            font-size: 0.9rem;
            padding: 3px 10px;
            border-radius: 12px;
            font-weight: 600;
        }
        
        .confidence-high {
            background: #d4edda;
            color: #155724;
        }
        
        .confidence-medium {
            background: #fff3cd;
            color: #856404;
        }
        
        .confidence-low {
            background: #f8d7da;
            color: #721c24;
        }
        
        .bbox-info {
            font-size: 0.85rem;
            color: #666;
            font-family: monospace;
        }
        
        .status-bar {
            background: #333;
            color: #0f0;
            padding: 10px 15px;
            border-radius: 8px;
            font-family: monospace;
            font-size: 0.85rem;
            margin-top: 15px;
            max-height: 150px;
            overflow-y: auto;
        }
        
        .stats {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 10px;
            margin-bottom: 15px;
        }
        
        .stat-item {
            text-align: center;
            padding: 10px;
            background: #f8f9ff;
            border-radius: 8px;
        }
        
        .stat-value {
            font-size: 1.5rem;
            font-weight: bold;
            color: #667eea;
        }
        
        .stat-label {
            font-size: 0.8rem;
            color: #666;
            margin-top: 5px;
        }
        
        .color-indicator {
            display: inline-block;
            width: 12px;
            height: 12px;
            border-radius: 50%;
            margin-right: 8px;
            vertical-align: middle;
        }
        
        .red { background: #ff0000; box-shadow: 0 0 8px #ff0000; }
        .green { background: #00ff00; box-shadow: 0 0 8px #00ff00; }
        .yellow { background: #ffff00; box-shadow: 0 0 8px #ffff00; }
        
        .loading {
            display: none;
            text-align: center;
            padding: 20px;
        }
        
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #667eea;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto 10px;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .sample-buttons {
            margin-bottom: 15px;
        }
        
        .sample-btn {
            background: linear-gradient(135deg, #17a2b8 0%, #138496 100%);
            color: white;
            border: none;
            padding: 8px 15px;
            border-radius: 6px;
            font-size: 0.85rem;
            cursor: pointer;
            margin: 3px;
            transition: all 0.3s ease;
        }
        
        .sample-btn:hover {
            opacity: 0.9;
            transform: translateY(-1px);
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🚦 红绿灯智能识别系统</h1>
            <p>基于YOLOv8的实时红绿灯检测 | RTX2060加速</p>
        </div>
        
        <div class="main-content">
            <!-- 输入面板 -->
            <div class="card">
                <h2>📷 图片输入</h2>
                
                <div class="sample-buttons">
                    <button class="sample-btn" onclick="generateSample('red')">🔴 生成红灯</button>
                    <button class="sample-btn" onclick="generateSample('green')">🟢 生成绿灯</button>
                    <button class="sample-btn" onclick="generateSample('yellow')">🟡 生成黄灯</button>
                    <button class="sample-btn" onclick="generateSample('mixed')">🔄 混合场景</button>
                </div>
                
                <div class="upload-area" id="uploadArea" onclick="document.getElementById('fileInput').click()">
                    <div class="upload-icon">📁</div>
                    <div class="upload-text">点击或拖拽图片到此处上传</div>
                    <div class="upload-text" style="font-size: 0.85rem; margin-top: 10px;">支持 JPG, PNG, BMP 格式</div>
                </div>
                <input type="file" id="fileInput" accept="image/*">
                
                <div class="image-container" id="inputContainer">
                    <span class="placeholder-text">请上传图片或使用上方按钮生成测试图片</span>
                </div>
                
                <div class="controls">
                    <div class="slider-group">
                        <label>置信度阈值: <span id="confValue">0.25</span></label>
                        <input type="range" id="confThreshold" min="0.1" max="0.9" step="0.05" value="0.25">
                    </div>
                    <div class="slider-group">
                        <label>IOU阈值: <span id="iouValue">0.45</span></label>
                        <input type="range" id="iouThreshold" min="0.1" max="0.9" step="0.05" value="0.45">
                    </div>
                    <button class="btn" id="detectBtn" onclick="runDetection()" disabled>🔍 开始检测</button>
                </div>
            </div>
            
            <!-- 结果面板 -->
            <div class="card">
                <h2>📊 检测结果</h2>
                
                <div class="stats">
                    <div class="stat-item">
                        <div class="stat-value" id="detectCount">0</div>
                        <div class="stat-label">检测数量</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value" id="inferenceTime">-</div>
                        <div class="stat-label">推理时间 (ms)</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-value" id="imageSize">-</div>
                        <div class="stat-label">图片尺寸</div>
                    </div>
                </div>
                
                <div class="image-container" id="outputContainer">
                    <span class="placeholder-text">检测结果将显示在这里</span>
                </div>
                
                <div class="loading" id="loading">
                    <div class="spinner"></div>
                    <div>正在检测...</div>
                </div>
                
                <div class="results-panel" id="resultsPanel">
                    <h3 style="margin-bottom: 10px; color: #555;">检测详情</h3>
                    <div id="detectionList">
                        <span class="placeholder-text">暂无检测结果</span>
                    </div>
                </div>
                
                <div class="status-bar" id="statusBar">
                    [系统] 红绿灯智能识别系统已就绪<br>
                    [系统] 等待上传图片...
                </div>
            </div>
        </div>
    </div>
    
    <script>
        let currentImageBase64 = null;
        let currentImageName = null;
        
        // 更新滑块显示
        document.getElementById('confThreshold').addEventListener('input', function(e) {
            document.getElementById('confValue').textContent = e.target.value;
        });
        
        document.getElementById('iouThreshold').addEventListener('input', function(e) {
            document.getElementById('iouValue').textContent = e.target.value;
        });
        
        // 文件上传处理
        document.getElementById('fileInput').addEventListener('change', function(e) {
            const file = e.target.files[0];
            if (file) {
                handleFile(file);
            }
        });
        
        // 拖拽上传
        const uploadArea = document.getElementById('uploadArea');
        
        uploadArea.addEventListener('dragover', function(e) {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });
        
        uploadArea.addEventListener('dragleave', function(e) {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
        });
        
        uploadArea.addEventListener('drop', function(e) {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            const file = e.dataTransfer.files[0];
            if (file && file.type.startsWith('image/')) {
                handleFile(file);
            }
        });
        
        function handleFile(file) {
            const reader = new FileReader();
            reader.onload = function(e) {
                currentImageBase64 = e.target.result;
                currentImageName = file.name;
                displayInputImage(currentImageBase64);
                document.getElementById('detectBtn').disabled = false;
                addStatus(`[信息] 已加载图片: ${file.name}`);
            };
            reader.readAsDataURL(file);
        }
        
        function displayInputImage(base64) {
            const container = document.getElementById('inputContainer');
            container.innerHTML = `<img src="${base64}" alt="Input Image">`;
        }
        
        function displayOutputImage(base64) {
            const container = document.getElementById('outputContainer');
            container.innerHTML = `<img src="${base64}" alt="Output Image">`;
        }
        
        function addStatus(message) {
            const statusBar = document.getElementById('statusBar');
            const time = new Date().toLocaleTimeString();
            statusBar.innerHTML += `[${time}] ${message}<br>`;
            statusBar.scrollTop = statusBar.scrollHeight;
        }
        
        // 生成测试图片
        async function generateSample(type) {
            addStatus(`[操作] 正在生成${getTypeName(type)}测试图片...`);
            
            try {
                const response = await fetch('/api/generate_sample', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({ type: type })
                });
                
                const result = await response.json();
                
                if (result.success) {
                    currentImageBase64 = 'data:image/png;base64,' + result.image;
                    currentImageName = `sample_${type}.png`;
                    displayInputImage(currentImageBase64);
                    document.getElementById('detectBtn').disabled = false;
                    addStatus(`[成功] ${getTypeName(type)}测试图片已生成`);
                } else {
                    addStatus(`[错误] ${result.error}`);
                }
            } catch (error) {
                addStatus(`[错误] 生成图片失败: ${error.message}`);
            }
        }
        
        function getTypeName(type) {
            const names = {
                'red': '红灯',
                'green': '绿灯',
                'yellow': '黄灯',
                'mixed': '混合场景'
            };
            return names[type] || type;
        }
        
        // 运行检测
        async function runDetection() {
            if (!currentImageBase64) {
                addStatus('[警告] 请先上传或生成图片');
                return;
            }
            
            const loading = document.getElementById('loading');
            const outputContainer = document.getElementById('outputContainer');
            
            loading.style.display = 'block';
            outputContainer.innerHTML = '';
            document.getElementById('detectBtn').disabled = true;
            
            const confThreshold = parseFloat(document.getElementById('confThreshold').value);
            const iouThreshold = parseFloat(document.getElementById('iouThreshold').value);
            
            addStatus('[操作] 开始检测...');
            addStatus(`[配置] 置信度阈值: ${confThreshold}, IOU阈值: ${iouThreshold}`);
            
            try {
                const startTime = performance.now();
                
                const response = await fetch('/api/detect', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({
                        image: currentImageBase64.split(',')[1],
                        conf_threshold: confThreshold,
                        iou_threshold: iouThreshold
                    })
                });
                
                const result = await response.json();
                const inferenceTime = performance.now() - startTime;
                
                if (result.success) {
                    // 显示结果图片
                    displayOutputImage('data:image/png;base64,' + result.visualization);
                    
                    // 更新统计信息
                    document.getElementById('detectCount').textContent = result.results.count;
                    document.getElementById('inferenceTime').textContent = inferenceTime.toFixed(1);
                    document.getElementById('imageSize').textContent = `${result.results.image_size.width}x${result.results.image_size.height}`;
                    
                    // 显示检测详情
                    updateDetectionList(result.results.detections);
                    
                    addStatus(`[成功] 检测完成，发现 ${result.results.count} 个目标`);
                    
                    // 分类统计
                    const classCounts = {};
                    result.results.detections.forEach(det => {
                        classCounts[det.class_name] = (classCounts[det.class_name] || 0) + 1;
                    });
                    
                    for (const [cls, count] of Object.entries(classCounts)) {
                        addStatus(`[统计] ${cls}: ${count} 个`);
                    }
                } else {
                    addStatus(`[错误] 检测失败: ${result.error}`);
                }
            } catch (error) {
                addStatus(`[错误] 请求失败: ${error.message}`);
            } finally {
                loading.style.display = 'none';
                document.getElementById('detectBtn').disabled = false;
            }
        }
        
        function updateDetectionList(detections) {
            const list = document.getElementById('detectionList');
            
            if (detections.length === 0) {
                list.innerHTML = '<span class="placeholder-text">未检测到红绿灯</span>';
                return;
            }
            
            let html = '';
            detections.forEach((det, index) => {
                const confidence = det.confidence;
                let confidenceClass = 'confidence-low';
                if (confidence >= 0.7) confidenceClass = 'confidence-high';
                else if (confidence >= 0.4) confidenceClass = 'confidence-medium';
                
                // 确定颜色指示器
                let colorClass = '';
                if (det.class_name.includes('red')) colorClass = 'red';
                else if (det.class_name.includes('green')) colorClass = 'green';
                else if (det.class_name.includes('yellow')) colorClass = 'yellow';
                
                html += `
                    <div class="result-item">
                        <div class="result-header">
                            <span class="class-name">
                                <span class="color-indicator ${colorClass}"></span>
                                ${index + 1}. ${det.class_name}
                            </span>
                            <span class="confidence ${confidenceClass}">${(confidence * 100).toFixed(1)}%</span>
                        </div>
                        <div class="bbox-info">
                            位置: (${Math.round(det.bbox.x1)}, ${Math.round(det.bbox.y1)}) - 
                            (${Math.round(det.bbox.x2)}, ${Math.round(det.bbox.y2)}) | 
                            大小: ${Math.round(det.bbox.width)}x${Math.round(det.bbox.height)}
                        </div>
                    </div>
                `;
            });
            
            list.innerHTML = html;
        }
    </script>
</body>
</html>
"""

def get_detector():
    """获取或创建检测器实例"""
    global detector
    if detector is None:
        try:
            detector = TrafficLightDetector()
        except Exception as e:
            print(f"Warning: Could not load trained model: {e}")
            print("Using default yolov8n.pt for demonstration")
            detector = TrafficLightDetector('yolov8n.pt')
    return detector

@app.route('/')
def index():
    """主页"""
    return render_template_string(HTML_TEMPLATE)

@app.route('/api/detect', methods=['POST'])
def detect():
    """检测API"""
    try:
        data = request.json
        image_base64 = data.get('image')
        conf_threshold = data.get('conf_threshold', 0.25)
        iou_threshold = data.get('iou_threshold', 0.45)
        
        if not image_base64:
            return jsonify({'success': False, 'error': 'No image provided'})
        
        # 解码图片
        image_bytes = base64.b64decode(image_base64)
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # 获取检测器
        det = get_detector()
        
        # 运行检测
        results = det.detect(
            image,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold
        )
        
        # 可视化
        viz_image = det.visualize(image, results)
        
        # 将可视化结果转为base64
        buffer = io.BytesIO()
        viz_image.save(buffer, format='PNG')
        viz_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        return jsonify({
            'success': True,
            'results': results,
            'visualization': viz_base64
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/generate_sample', methods=['POST'])
def generate_sample():
    """生成测试样本图片"""
    try:
        data = request.json
        sample_type = data.get('type', 'red')
        
        # 导入数据生成器
        from PIL import Image, ImageDraw
        import random
        
        # 创建图片
        width, height = 640, 480
        
        # 背景
        bg_colors = {
            'red': (135, 206, 235),
            'green': (135, 206, 235),
            'yellow': (255, 192, 203),
            'mixed': (10, 10, 30)
        }
        
        img = Image.new('RGB', (width, height), bg_colors.get(sample_type, (135, 206, 235)))
        draw = ImageDraw.Draw(img)
        
        def draw_light(x, y, active_color, size_scale=1.0):
            """绘制单个红绿灯"""
            base_size = int(80 * size_scale)
            margin = int(10 * size_scale)
            
            light_height = int(base_size * 3.5)
            light_width = int(base_size * 1.5)
            
            # 外壳
            draw.rectangle([x, y, x + light_width, y + light_height], 
                         fill=(30, 30, 30), outline=(50, 50, 50), width=2)
            
            lamp_radius = int((light_width - 2 * margin) / 2)
            center_x = x + light_width // 2
            
            # 灯的位置和颜色
            lamps = [
                (y + margin + lamp_radius, 'red', (255, 0, 0), (80, 0, 0)),
                (y + margin + 2 * lamp_radius + margin + lamp_radius, 'yellow', (255, 255, 0), (80, 80, 0)),
                (y + margin + 4 * lamp_radius + 2 * margin + lamp_radius, 'green', (0, 255, 0), (0, 80, 0)),
            ]
            
            for lamp_y, color_name, on_color, off_color in lamps:
                is_active = (color_name == active_color)
                color = on_color if is_active else off_color
                
                # 绘制灯
                draw.ellipse(
                    [center_x - lamp_radius, lamp_y - lamp_radius,
                     center_x + lamp_radius, lamp_y + lamp_radius],
                    fill=color
                )
                
                # 亮灯时添加光晕
                if is_active:
                    for i in range(3):
                        glow_radius = lamp_radius + 5 + i * 3
                        draw.ellipse(
                            [center_x - glow_radius, lamp_y - glow_radius,
                             center_x + glow_radius, lamp_y + glow_radius],
                            fill=(color[0], color[1], color[2], 80 - i * 20)
                        )
        
        if sample_type == 'red':
            draw_light(280, 100, 'red', 1.0)
        elif sample_type == 'green':
            draw_light(280, 100, 'green', 1.0)
        elif sample_type == 'yellow':
            draw_light(280, 100, 'yellow', 1.0)
        elif sample_type == 'mixed':
            # 夜晚场景，多个红绿灯
            draw_light(100, 80, 'red', 0.8)
            draw_light(280, 120, 'green', 1.0)
            draw_light(480, 60, 'yellow', 0.7)
        
        # 转为base64
        buffer = io.BytesIO()
        img.save(buffer, format='PNG')
        img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        return jsonify({
            'success': True,
            'image': img_base64
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)})

@app.route('/static/<path:filename>')
def static_files(filename):
    """提供静态文件"""
    static_dir = os.path.join(os.path.dirname(__file__), 'static')
    return send_from_directory(static_dir, filename)

if __name__ == '__main__':
    print("=" * 50)
    print("红绿灯智能识别系统 - Web服务")
    print("=" * 50)
    print(f"CUDA 可用: {'是' if get_detector().device == 'cuda' else '否'}")
    print(f"使用设备: {get_detector().device}")
    print("\n服务启动后，请在浏览器中访问:")
    print("  http://localhost:5000")
    print("\n提示:")
    print("  - 可以点击按钮生成测试图片")
    print("  - 也可以上传自己的图片")
    print("  - 调整置信度阈值可以过滤低置信度检测")
    print("=" * 50)
    
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
