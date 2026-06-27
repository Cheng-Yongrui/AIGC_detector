#!/usr/bin/env python3
"""
AIGC 图片检测工具 —— 批量导入图片，检测 AI 生成概率，导出报告
模型：Nahrawy/AIorNot (ViT)
"""

import os
import sys
import argparse
from pathlib import Path
from typing import List, Dict

import torch
import torch.nn.functional as F
import pandas as pd
from PIL import Image
from tqdm import tqdm
from transformers import ViTImageProcessor, ViTForImageClassification

# 支持的图片后缀
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff', '.tif'}


def gather_images(input_path: str, csv_col: str = None) -> List[str]:
    """收集所有待检测图片路径"""
    input_path = Path(input_path)
    if input_path.is_dir():
        image_files = []
        for ext in IMAGE_EXTENSIONS:
            image_files.extend(input_path.rglob(f'*{ext}'))
            image_files.extend(input_path.rglob(f'*{ext.upper()}'))
        image_files = sorted(set(str(p) for p in image_files))
        if not image_files:
            raise FileNotFoundError(f"在目录 {input_path} 中未找到任何支持格式的图片")
        return image_files
    elif input_path.suffix.lower() == '.csv':
        df = pd.read_csv(input_path)
        if csv_col and csv_col in df.columns:
            return df[csv_col].astype(str).tolist()
        else:
            first_col = df.columns[0]
            if csv_col:
                print(f"警告：未找到列 '{csv_col}'，将使用第一列 '{first_col}'")
            return df[first_col].astype(str).tolist()
    else:
        return [str(input_path)]


def load_model(device: int = -1, model_name: str = "Nahrawy/AIorNot"):
    """加载处理器和模型（手动方式，兼容性最佳）"""
    if device >= 0 and torch.cuda.is_available():
        device_str = f"cuda:{device}"
    else:
        device_str = "cpu"

    print(f"正在加载模型 {model_name} ...")
    processor = ViTImageProcessor.from_pretrained(model_name)
    model = ViTForImageClassification.from_pretrained(model_name)
    model.to(device_str)
    model.eval()
    return (processor, model, device_str, model.config.id2label)


def detect_images(pipe_tuple, image_paths: List[str], batch_size: int = 8) -> List[Dict]:
    """批量检测图片，返回每个图片的 AI 概率"""
    processor, model, device, id2label = pipe_tuple
    # 找到代表 AI 的标签索引
    label2id = {v.lower(): k for k, v in id2label.items()}
    if 'ai' in label2id:
        ai_index = label2id['ai']
    elif 'fake' in label2id:
        ai_index = label2id['fake']
    else:
        # 默认索引 1 为 AI（常见情况）
        ai_index = 1
        print(f"警告：未找到明确 AI 标签，将索引 {ai_index} 视为 AI 概率")

    results = []

    for i in tqdm(range(0, len(image_paths), batch_size), desc="检测进度"):
        batch_paths = image_paths[i:i+batch_size]
        batch_images = []
        valid_paths = []
        for p in batch_paths:
            try:
                img = Image.open(p).convert("RGB")
                batch_images.append(img)
                valid_paths.append(p)
            except Exception as e:
                print(f"警告：无法读取图片 {p}，跳过。原因：{e}")
                results.append({
                    "image_path": p,
                    "ai_score": -1.0,
                    "label": "error"
                })

        if not batch_images:
            continue

        try:
            inputs = processor(images=batch_images, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
                probs = F.softmax(outputs.logits, dim=-1)
            ai_scores = probs[:, ai_index].cpu().tolist()
        except Exception as e:
            print(f"推理出错，该批次图片将标记为失败: {e}")
            for p in valid_paths:
                results.append({
                    "image_path": p,
                    "ai_score": -1.0,
                    "label": "error"
                })
            continue

        for path, score in zip(valid_paths, ai_scores):
            label = "ai" if score >= 0.5 else "human"
            results.append({
                "image_path": path,
                "ai_score": round(score, 4),
                "label": label
            })

    return results


def export_report(results: List[Dict], output_path: str, threshold: float = 0.5):
    """导出报告到 CSV 或 Excel"""
    df = pd.DataFrame(results)
    df['is_ai_generated'] = df['ai_score'].apply(
        lambda x: 'Yes' if isinstance(x, (int, float)) and x >= threshold
        else ('No' if x >= 0 else 'Error')
    )
    df['ai_probability'] = df['ai_score'].apply(
        lambda x: f"{x*100:.2f}%" if isinstance(x, (int, float)) and x >= 0 else "N/A"
    )

    out_path = Path(output_path)
    if out_path.suffix.lower() == '.xlsx':
        df.to_excel(output_path, index=False, engine='openpyxl')
    else:
        if out_path.suffix.lower() != '.csv':
            output_path = str(out_path.with_suffix('.csv'))
        df.to_csv(output_path, index=False, encoding='utf-8-sig')

    print(f"报告已保存至: {output_path}")
    valid = df[df['ai_score'] >= 0]
    if len(valid) > 0:
        ai_count = (valid['ai_score'] >= threshold).sum()
        total = len(valid)
        print(f"有效检测 {total} 张，判定为 AI 生成: {ai_count} 张 (阈值 {threshold})")


def main():
    parser = argparse.ArgumentParser(
        description="AIGC 图片检测工具 - 使用 Nahrawy/AIorNot 模型",
        epilog="示例: python run.py -i ./images -o report.xlsx"
    )
    parser.add_argument('-i', '--input', required=True, help='输入：图片路径、文件夹或 CSV 文件')
    parser.add_argument('-o', '--output', required=True, help='输出报告（.csv 或 .xlsx）')
    parser.add_argument('--csv_col', default=None, help='若输入为 CSV，指定图片路径列名')
    parser.add_argument('--model', default='Nahrawy/AIorNot', help='HuggingFace 模型名称（无需修改）')
    parser.add_argument('--device', type=int, default=-1, help='GPU 设备 ID (-1 表示 CPU)')
    parser.add_argument('--threshold', type=float, default=0.5, help='AI 判定阈值 (默认 0.5)')
    parser.add_argument('--batch_size', type=int, default=8, help='批处理大小 (默认 8)')
    args = parser.parse_args()

    # 收集图片
    try:
        image_paths = gather_images(args.input, args.csv_col)
    except Exception as e:
        print(f"错误：{e}")
        sys.exit(1)

    if not image_paths:
        print("错误：没有找到任何图片。")
        sys.exit(1)

    print(f"共找到 {len(image_paths)} 张图片待检测")

    # 加载模型
    try:
        pipe_tuple = load_model(device=args.device, model_name=args.model)
    except Exception as e:
        print(f"模型加载失败：{e}")
        print("请检查网络或模型名称，若首次运行需下载约 350 MB 模型。")
        sys.exit(1)

    # 执行检测
    results = detect_images(pipe_tuple, image_paths, batch_size=args.batch_size)

    # 导出
    export_report(results, args.output, threshold=args.threshold)


if __name__ == "__main__":
    main()
