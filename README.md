# SkyMask

天文图像（DESI g 波段 FITS）语义分割的 Web 交互纠偏与微调平台。基于 UNet，支持推理、人工改 mask、异步训练，以及多模型对比与不确定度可视化。

## 功能概览

- 浏览训练数据（FITS）
- UNet 推理（支持指定 checkpoint）
- MC Dropout 不确定度估计
- 画笔 / 橡皮人工纠偏，保存到 `Corrections/`
- 一键异步训练 / 微调
- 两个模型结果对比

## 目录结构

```text
SkyMask/
├── app.py                 # FastAPI 入口
├── model.py               # UNet 定义
├── utils.py               # FITS 等工具
├── utils_training.py      # 训练 / 推理 / 可视化
├── prepare_desi_data.py   # DESI 数据下载与自动标注切 patch
├── templates/
│   └── index.html         # 前端页面
├── training_data_path/
│   ├── Images/            # 训练图像
│   ├── Annotations/       # 初始 mask
│   └── Corrections/       # 人工纠偏 mask（优先使用）
├── model_path_new/        # 训练产出的权重与曲线
└── requirements.txt
```

## 环境依赖

建议 Python 3.10+：

```bash
pip install -r requirements.txt
```

## 启动

在项目根目录执行：

```bash
cd SkyMask
uvicorn app:app --host 0.0.0.0 --port 8000
```

开发热重载：

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

浏览器访问：`http://localhost:8000/`

### API Token

默认 Token 为 `change-me`（前端已写死）。可通过环境变量覆盖：

```bash
export API_TOKEN=change-me
```

请求需带请求头：`X-Token: <your-token>`。

## 使用流程

1. 准备数据：将 FITS 放入 `training_data_path/Images`，mask 放入 `Annotations`（或运行 `prepare_desi_data.py`）
2. 打开页面，自动加载图片列表
3. 点击图片进行推理，查看 mask / 概率图 / 不确定度
4. 用画笔或橡皮修正 mask，点击「保存人工纠偏数据」
5. 顶部点击「一键启动训练」
6. 在右侧选择两个模型做对比

## 主要 API

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/` | 前端页面 |
| GET | `/models` | 列出可用 `unet_model_*.pth` |
| GET | `/roots` | 允许访问的根目录 |
| GET | `/files` | 列文件（需 Token） |
| POST | `/files/select` | 相对路径转绝对路径 |
| POST | `/infer_by_path` | 按路径推理 |
| POST | `/save_correction` | 保存纠偏 mask |
| POST | `/train/start` | 启动训练任务 |
| GET | `/jobs/{job_id}` | 查询任务状态 |

## 训练说明

- 输入：灰度图，resize 到 `256×256`
- 损失：`CrossEntropyLoss`
- 优化器：Adam（默认 `lr=1e-5`）
- 默认 epoch：50
- mask 优先级：`Corrections/` > `Annotations/`
- 权重保存到 `model_path_new/unet_model_YYYYMMDD_HHMMSS.pth`

有 CUDA 时自动使用 GPU，否则使用 CPU。

## 数据准备（可选）

```bash
python prepare_desi_data.py
```

脚本会下载 DESI g 波段数据、自动检源生成 mask，并切成 patch 写入 `training_data_path/`。

## License

MIT
