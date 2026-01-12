# SAM3 Interactive Video Annotator

基于 SAM3 的交互式视频标注工具，支持逐帧标注、实时修正和 COCO 格式导出。

## 🎯 功能特点

- **交互式标注**：支持文本提示和点击标注
- **逐帧修正**：播放视频时发现问题可随时修正
- **实时传播**：标注结果可自动传播到其他帧
- **COCO 导出**：支持按采样率导出 COCO 格式数据集

## 📁 项目结构

```
sam3-annotator/
├── backend/                 # 后端服务 (FastAPI)
│   ├── app/
│   │   ├── main.py         # 入口文件
│   │   ├── config.py       # 配置文件
│   │   ├── routers/        # API 路由
│   │   ├── services/       # 业务逻辑
│   │   └── models/         # 数据模型
│   ├── requirements.txt
│   └── run.sh
│
├── frontend/                # 前端应用 (React + TypeScript)
│   ├── src/
│   │   ├── components/     # React 组件
│   │   ├── services/       # API 服务
│   │   ├── stores/         # 状态管理
│   │   └── types/          # TypeScript 类型
│   └── package.json
│
└── README.md
```

## 🚀 快速开始

### 后端部署 (A100 服务器)

1. **安装依赖**

```bash
cd backend
pip install -r requirements.txt
```

2. **配置**

编辑 `app/config.py`：
```python
# 视频目录
VIDEO_DIRS = [
    "/workspace/sam3/assets/videos/202601",
    # 添加更多视频目录...
]

# SAM3 模型路径
SAM3_CHECKPOINT = "/path/to/sam3.pt"

# 输出目录
OUTPUT_DIR = "/workspace/sam3/data/output_dataset"
```

3. **启动服务**

```bash
chmod +x run.sh
./run.sh
```

或者直接：
```bash
cd backend
PYTHONPATH=/workspace/sam3:$PYTHONPATH python -m uvicorn app.main:app --host 0.0.0.0 --port 8888
```

服务将在 `http://0.0.0.0:8888` 启动。

### 前端部署 (Mac 本地)

1. **安装依赖**

```bash
cd frontend
npm install
```

2. **配置 API 地址**

创建 `.env` 文件：
```bash
cp .env.example .env
```

编辑 `.env`，设置服务器地址：
```
VITE_API_URL=http://YOUR_SERVER_PUBLIC_IP:8888
```

如果使用 SSH 隧道：
```bash
ssh -L 8888:localhost:8888 user@server
```
然后设置：
```
VITE_API_URL=http://localhost:8888
```

3. **启动开发服务器**

```bash
npm run dev
```

访问 `http://localhost:3000` 即可使用。

## 📖 使用说明

### 基本工作流程

1. **选择视频**：从视频列表中选择要标注的视频
2. **初始标注**：
   - 使用文本提示（如 "curb"）自动检测目标
   - 或使用正样本点击添加新目标
3. **传播标注**：点击 "All" 按钮将标注传播到所有帧
4. **逐帧检查**：播放视频检查每帧的标注结果
5. **修正问题**：
   - **漏检**：切换到正样本模式，点击漏检区域
   - **误检**：切换到负样本模式，点击误检区域
   - **多余目标**：在目标列表中删除
6. **重新传播**：修正后从当前帧重新传播
7. **导出数据**：设置采样率，导出 COCO 格式数据集

### 快捷键

| 快捷键 | 功能 |
|--------|------|
| `Space` | 播放/暂停 |
| `←` / `A` | 上一帧 |
| `→` / `D` | 下一帧 |
| `Home` | 跳到第一帧 |
| `End` | 跳到最后一帧 |

### 鼠标操作

| 操作 | 效果 |
|------|------|
| 左键点击（正样本模式） | 添加正样本点 |
| 左键点击（负样本模式） | 添加负样本点 |
| 点击目标列表 | 选择/切换编辑对象 |

## 📤 导出格式

导出的 COCO 数据集结构：

```
output_dataset/
├── images/
│   ├── video_name_000000.jpg
│   ├── video_name_000030.jpg
│   └── ...
└── annotations/
    └── annotations.json
```

`annotations.json` 格式：
```json
{
  "info": {...},
  "images": [
    {"id": 1, "file_name": "...", "width": 1280, "height": 768}
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [x, y, w, h],
      "segmentation": {"size": [H, W], "counts": "RLE..."},
      "area": 12345,
      "score": 0.95
    }
  ],
  "categories": [
    {"id": 1, "name": "curb"},
    {"id": 2, "name": "road"},
    {"id": 3, "name": "sidewalk"}
  ]
}
```

## 🔧 API 接口

### 视频管理
- `GET /api/videos` - 获取视频列表
- `GET /api/videos/{name}/info` - 获取视频信息
- `GET /api/videos/{name}/frame/{idx}` - 获取指定帧图片

### 会话管理
- `POST /api/session/start` - 创建会话
- `DELETE /api/session/{id}` - 关闭会话
- `POST /api/session/{id}/reset` - 重置会话

### 标注操作
- `POST /api/session/{id}/prompt/text` - 文本提示
- `POST /api/session/{id}/prompt/click` - 点击提示
- `DELETE /api/session/{id}/object/{obj_id}` - 删除目标
- `POST /api/session/{id}/propagate` - 传播标注

### 导出
- `POST /api/export/{session_id}` - 开始导出
- `GET /api/export/{task_id}/status` - 查询导出状态

## ⚠️ 注意事项

1. **显存占用**：SAM3 模型约占用 15-20GB 显存，建议使用 A100 或更高配置
2. **视频长度**：长视频建议分段处理，或启用 CPU offload
3. **网络延迟**：跨网络访问时建议使用 SSH 隧道以获得更好的体验

## 📝 License

参考 SAM3 项目许可证
