环境准备
1. 安装依赖库
pip install torch torchvision transformers pillow pandas tqdm openpyxl
如需 GPU 加速，请安装对应 CUDA 版本的 PyTorch。

2. 首次运行
程序会自动从 Hugging Face 下载 10 个模型（共约 3.5GB），请保持网络畅通。
部分模型下载失败会自动跳过，不影响其余模型运行。

集成模型列表（v4.0 - 10 模型）

| # | 模型简称         | 架构      | 准确率  | 说明 |
|---|-----------------|-----------|---------|------|
| 1 | NYUAD_ViT       | ViT       | 97.36%  | 纽约大学通用AIGC检测 |
| 2 | DIMA_ViT        | ViT       | 99.27%  | 深度伪造/人脸敏感 |
| 3 | Organika_Swin   | Swin      | 98.13%  | SDXL/新模型优化 |
| 4 | UmmMaybe_ViT    | ViT       | 94.20%  | AI艺术图像检测 |
| 5 | Ateeqq_SigLIP   | SigLIP    | 99.23%  | SigLIP架构高精度 |
| 6 | Smogy_Swin      | Swin      | 98.18%  | Swin微调跨域评估 |
| 7 | Haywood_SwinV2  | SwinV2    | 98.15%  | 2亿参数大模型 |
| 8 | MikeData_ViT    | ViT       | 99.53%  | 最高准确率ViT |
| 9 | Wvolf_ViT       | ViT       | 98.70%  | 学术论文Deepfake检测 |
|10 | Prithiv_ViT     | ViT       | 95.00%  | 开源深度伪造检测 |

架构覆盖：ViT ×5, Swin ×2, SwinV2, SigLIP — 多架构互补，消除单一架构盲区

改进说明（v4.0）
- 10 模型集成：从 3 个扩展到 10 个高准确率模型
- 架构多样性：ViT、Swin、SwinV2、SigLIP 四种架构覆盖
- 等权投票：所有模型等权平均，简单有效
- 模型一致性：model_agreement 字段显示 X/N 模型同意 AI 判定
- 多次扰动推理：每个模型检测 num_runs 次，取平均值
- 容错机制：部分模型加载失败自动跳过，不影响整体

使用说明
参数	作用	默认值
-i / --input	必填。图片路径、图片目录 或 CSV 文件路径	-
-o / --output	必填。输出报告路径，支持 .csv / .xlsx	-
--csv_col	若输入为 CSV，指定存放图片路径的列名	自动取第一列
--device	GPU 设备号，-1 为 CPU	-1
--threshold	AI 判定阈值（ai_score ≥ 该值视为 AI 生成）	0.5
--batch_size	批处理数量（模型多时建议 1~4）	4
--num_runs	每个模型的重复推理次数	3

典型用法
# 默认：10 模型 × 3 轮 = 30 次推理/图（CPU 约需 20~40 分钟/13 张）
python run.py -i ./files -o ./ai_report.xlsx

# GPU 加速
python run.py -i ./files -o report.xlsx --device 0

# 快速模式：每模型 1 轮 = 10 次推理/图
python run.py -i ./files -o quick.csv --num_runs 1 --device 0

输出报告字段
字段	说明
image_path	图片绝对/相对路径
ai_score	10 模型等权平均 AI 概率（0~1）
ai_score_std	模型间标准差，越小模型共识越强
model_agreement	AI 判定投票数（如 8/10 表示 8 个模型认为是 AI）
model_votes	各模型独立判分详情
label	判定标签（ai/human/error）
is_ai_generated	根据阈值判定（Yes/No/Error）
ai_probability	百分比 AI 概率
confidence_level	置信度：High(<0.05) / Medium(<0.1) / Low(>=0.1)

注意事项
- CPU 上 10 模型 × 3 轮 = 30 次推理/图，速度较慢，建议用 GPU
- 首次运行需下载约 3.5GB 模型，存放于 ~/.cache/huggingface/hub/
- 显存不足时可减小 --batch_size 到 1
- 网络受限可手动下载模型后修改 ENSEMBLE_MODELS 中的路径
