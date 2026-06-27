# 环境准备
## 1. 安装依赖库
pip install torch torchvision transformers pillow pandas tqdm openpyxl
如需 GPU 加速，请安装对应 CUDA 版本的 PyTorch。

## 2. 首次运行
程序会自动从 Hugging Face 下载 Nahrawy/AIorNot 模型（约 350MB），请保持网络畅通。
模型存放于 ~/.cache/huggingface/hub/，后续无需重新下载。

# 使用说明
参数	作用	默认值
-i / --input	必填。图片路径、图片目录 或 CSV 文件路径	-
-o / --output	必填。输出报告路径，支持 .csv / .xlsx	-
--csv_col	若输入为 CSV，指定存放图片路径的列名	自动取第一列
--model	Hugging Face 模型 ID	Nahrawy/AIorNot
--device	GPU 设备号，-1 为 CPU	-1
--threshold	AI 判定阈值（ai_score ≥ 该值视为 AI 生成）	0.5
--batch_size	批处理数量（显存不足时可调小）	8

# 典型用法
## 检测文件夹内所有图片，输出 Excel 报告
python aigc_detector.py -i ./test_images -o ./ai_report.xlsx

## 从 CSV 文件读取路径（列名 filepath），GPU 加速，阈值 0.8
python aigc_detector.py -i list.csv --csv_col filepath -o result.csv --device 0 --threshold 0.8

# 输出报告字段
字段	说明
image_path	图片绝对/相对路径
ai_score	AI 生成概率（0~1），-1 表示读图失败
label	原始模型标签（ai/human）
is_ai_generated	根据阈值判定结果（Yes/No/Error）
ai_probability	百分比形式 AI 概率
## 注意事项
支持的图片格式：.jpg, .jpeg, .png, .webp, .bmp, .tiff
模型准确率有限（约 85%~90%），对高质量新模型生成图可能漏检

批处理越大，显存占用越高；若遇到 OOM，请减小 --batch_size

如果网络受限，可提前下载模型并指定本地路径（修改代码中 model_name 为本地文件夹）
