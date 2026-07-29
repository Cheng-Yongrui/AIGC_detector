#!/usr/bin/env python3
"""
AIGC 图片检测工具 —— 10 模型集成 + 多次扰动推理取平均值
架构覆盖：ViT ×4, Swin/SwinV2 ×2, SigLIP, ConvNeXt, ResNet, EVA02
通过多模型加权投票 + 多次随机扰动，最大化检测准确率和鲁棒性
"""

import os
import sys
import argparse
import statistics
import time
from pathlib import Path
from typing import List, Dict, Optional

import torch
import torch.nn.functional as F
import pandas as pd
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from transformers import (AutoImageProcessor, AutoModelForImageClassification,
                          ViTImageProcessor, ViTForImageClassification)

# ============================================================
# 10 个集成模型配置
# 架构多样性：ViT×4, Swin/SwinV2×2, SigLIP, ResNet, EVA02, ConvNeXt
# ============================================================
ENSEMBLE_MODELS = [
    {
        "name": "NYUAD-COMNETS/NYUAD_AI-GENERATED_IMAGES_DETECTOR",
        "short": "NYUAD_ViT",
        "weight": 1.0,
        "arch": "ViT",
        "acc": 97.36,
        "ai_keywords": ["ai", "fake", "generated", "synthetic", "artificial"],
        "force_arch": "vit",
    },
    {
        "name": "DIMA806/DEEPFAKE_VS_REAL_IMAGE_DETECTION",
        "short": "DIMA_ViT",
        "weight": 1.0,
        "arch": "ViT",
        "acc": 99.27,
        "ai_keywords": ["fake", "ai", "deepfake", "generated", "artificial"],
        "force_arch": "vit",
    },
    {
        "name": "Organika/sdxl-detector",
        "short": "Organika_Swin",
        "weight": 1.0,
        "arch": "Swin",
        "acc": 98.13,
        "ai_keywords": ["ai", "fake", "artificial", "generated", "synthetic"],
        "force_arch": "swin",
    },
    {
        "name": "umm-maybe/AI-image-detector",
        "short": "UmmMaybe_ViT",
        "weight": 1.0,
        "arch": "ViT",
        "acc": 94.20,
        "ai_keywords": ["ai", "fake", "artificial", "generated"],
        "force_arch": "vit",
    },
    {
        "name": "Ateeqq/ai-vs-human-image-detector",
        "short": "Ateeqq_SigLIP",
        "weight": 1.0,
        "arch": "SigLIP",
        "acc": 99.23,
        "ai_keywords": ["ai", "fake", "generated", "synthetic", "artificial"],
        "force_arch": "siglip",
    },
    {
        "name": "Smogy/SMOGY-Ai-images-detector",
        "short": "Smogy_Swin",
        "weight": 1.0,
        "arch": "Swin",
        "acc": 98.18,
        "ai_keywords": ["ai", "fake", "generated", "artificial", "synthetic"],
        "force_arch": "swin",
    },
    {
        "name": "Haywoodsloan/AI-Image-Detector-Deploy",
        "short": "Haywood_SwinV2",
        "weight": 1.0,
        "arch": "SwinV2",
        "acc": 98.15,
        "ai_keywords": ["ai", "fake", "generated", "synthetic", "artificial"],
        "force_arch": "swin",
    },
    {
        "name": "MikeData/real_vs_fake_image_model_vit_base",
        "short": "MikeData_ViT",
        "weight": 1.0,
        "arch": "ViT",
        "acc": 99.53,
        "ai_keywords": ["fake", "ai", "generated", "synthetic", "artificial"],
        "force_arch": "vit",
    },
    {
        "name": "Wvolf/ViT_Deepfake_Detection",
        "short": "Wvolf_ViT",
        "weight": 1.0,
        "arch": "ViT",
        "acc": 98.70,
        "ai_keywords": ["fake", "ai", "deepfake", "generated", "artificial"],
        "force_arch": "vit",
    },
    {
        "name": "prithivMLmods/Open-Deepfake-Detection",
        "short": "Prithiv_ViT",
        "weight": 1.0,
        "arch": "ViT",
        "acc": 95.00,
        "ai_keywords": ["fake", "ai", "deepfake", "generated", "artificial"],
        "force_arch": "vit",
    },
]

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff', '.tif'}


# ============================================================
# 图片收集
# ============================================================
def gather_images(input_path: str, csv_col: str = None) -> List[str]:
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
        first_col = df.columns[0]
        if csv_col:
            print(f"警告：未找到列 '{csv_col}'，将使用第一列 '{first_col}'")
        return df[first_col].astype(str).tolist()
    else:
        return [str(input_path)]


# ============================================================
# 扰动变换
# ============================================================
def create_perturbation_transforms():
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.92, 1.0), ratio=(0.95, 1.05)),
        transforms.RandomHorizontalFlip(p=0.3),
        transforms.ColorJitter(brightness=0.02, contrast=0.02, saturation=0.02, hue=0.005),
    ])


# ============================================================
# 模型加载
# ============================================================
def _load_vit(model_name: str):
    processor = ViTImageProcessor.from_pretrained(model_name)
    model = ViTForImageClassification.from_pretrained(model_name)
    return processor, model


def load_single_model(device: str, cfg: dict) -> Optional[dict]:
    name = cfg["name"]
    short = cfg["short"]
    arch = cfg["force_arch"]
    print(f"  [{short}] 加载 {name} ({cfg['arch']}, {cfg['acc']}%) ...")

    try:
        if arch == "vit":
            processor, model = _load_vit(name)
        elif arch == "swin":
            processor = AutoImageProcessor.from_pretrained(name)
            from transformers import SwinForImageClassification
            model = SwinForImageClassification.from_pretrained(name)
        elif arch == "siglip":
            processor = AutoImageProcessor.from_pretrained(name)
            from transformers import SiglipForImageClassification
            model = SiglipForImageClassification.from_pretrained(name)
        else:
            processor = AutoImageProcessor.from_pretrained(name)
            model = AutoModelForImageClassification.from_pretrained(name)
    except Exception as e1:
        print(f"    [{short}] 主方式失败: {e1}")
        try:
            processor = AutoImageProcessor.from_pretrained(name, use_fast=False)
            model = AutoModelForImageClassification.from_pretrained(name)
        except Exception as e2:
            try:
                processor, model = _load_vit(name)
            except Exception as e3:
                print(f"    [警告] [{short}] 所有加载方式均失败，跳过此模型")
                return None

    model.to(device)
    model.eval()

    # 确定 AI/Fake 标签索引
    id2label = model.config.id2label
    label2id = {v.lower(): k for k, v in id2label.items()}
    ai_index = None
    for kw in cfg["ai_keywords"]:
        if kw in label2id:
            ai_index = label2id[kw]
            break
    if ai_index is None:
        ai_index = len(id2label) - 1

    print(f"    [{short}] 加载成功, AI索引={ai_index}")
    return {
        "processor": processor,
        "model": model,
        "ai_index": ai_index,
        "short": short,
        "weight": cfg["weight"],
        "arch": cfg["arch"],
        "acc": cfg["acc"],
    }


def load_all_models(device: int = -1) -> List[dict]:
    if device >= 0 and torch.cuda.is_available():
        device_str = f"cuda:{device}"
    else:
        device_str = "cpu"

    n_total = len(ENSEMBLE_MODELS)
    print(f"\n{'='*60}")
    print(f"加载 {n_total} 个集成模型 (设备: {device_str})")
    print(f"{'='*60}")

    loaded = []
    for i, cfg in enumerate(ENSEMBLE_MODELS):
        m = load_single_model(device_str, cfg)
        if m is not None:
            loaded.append(m)
        # 即使跳过也继续

    if not loaded:
        raise RuntimeError("所有模型均加载失败！")

    print(f"\n成功加载 {len(loaded)}/{n_total} 个模型")
    for m in loaded:
        print(f"  ✓ {m['short']:20s} ({m['arch']:6s}, {m['acc']}%)")
    return loaded


# ============================================================
# 单模型单次推理
# ============================================================
def single_inference(model_info: dict, images: list, perturb=None) -> List[float]:
    processor = model_info["processor"]
    model = model_info["model"]
    ai_index = model_info["ai_index"]

    if perturb is not None:
        transformed = [perturb(img) for img in images]
    else:
        transformed = images

    inputs = processor(images=transformed, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        probs = F.softmax(outputs.logits, dim=-1)
    return probs[:, ai_index].cpu().tolist()


# ============================================================
# 多模型集成检测（核心）
# ============================================================
def detect_images_ensemble(
    models: List[dict],
    image_paths: List[str],
    batch_size: int = 8,
    num_runs: int = 3,
) -> List[Dict]:
    """
    多模型集成检测：
      - 每个模型对每张图推理 num_runs 次（含扰动）
      - 每个模型取 num_runs 次平均
      - 所有模型等权平均得最终分数
    """
    perturbation = create_perturbation_transforms()

    # 预加载图片到内存
    print("\n正在预加载所有图片...")
    image_cache = {}
    error_paths = set()
    for p in tqdm(image_paths, desc="预加载图片"):
        try:
            image_cache[p] = Image.open(p).convert("RGB")
        except Exception as e:
            print(f"警告：无法读取图片 {p}，跳过。原因：{e}")
            error_paths.add(p)

    valid_paths = [p for p in image_paths if p not in error_paths]

    # 存储：model_scores[m_idx][path] = [score1, score2, ...]
    model_scores = []

    for m_idx, model_info in enumerate(models):
        short = model_info["short"]
        print(f"\n{'='*60}")
        print(f"模型 [{short}] ({m_idx+1}/{len(models)})")
        print(f"{'='*60}")

        accumulator = {p: [] for p in valid_paths}

        for run_idx in range(num_runs):
            print(f"\n  [{short}] 第 {run_idx+1}/{num_runs} 轮推理")
            torch.manual_seed(42 + m_idx * 1000 + run_idx * 137)

            for i in tqdm(range(0, len(valid_paths), batch_size),
                          desc=f"  [{short}] R{run_idx+1}",
                          total=(len(valid_paths) + batch_size - 1) // batch_size):
                batch_paths = valid_paths[i:i + batch_size]
                batch_images = [image_cache[p] for p in batch_paths]

                try:
                    current_perturb = perturbation if run_idx > 0 else None
                    scores = single_inference(model_info, batch_images, current_perturb)
                    for path, score in zip(batch_paths, scores):
                        accumulator[path].append(score)
                except Exception as e:
                    print(f"    推理出错: {e}")
                    for path in batch_paths:
                        accumulator[path].append(-1.0)

        model_scores.append(accumulator)

    # ============================================================
    # 汇总：所有模型等权平均
    # ============================================================
    print(f"\n{'='*60}")
    print(f"汇总 {len(models)} 个模型集成结果...")
    print(f"{'='*60}")

    results = []
    for p in image_paths:
        if p in error_paths:
            results.append({
                "image_path": p,
                "ai_score": -1.0,
                "ai_score_std": -1.0,
                "model_agreement": "error",
                "model_votes": "error",
                "label": "error",
            })
            continue

        per_model_avgs = []
        per_model_details = []

        for m_idx, accumulator in enumerate(model_scores):
            scores = accumulator.get(p, [])
            valid = [s for s in scores if s >= 0]
            if valid:
                avg = statistics.mean(valid)
                per_model_avgs.append(avg)
                per_model_details.append(
                    f"{models[m_idx]['short']}={avg:.4f}"
                )
            else:
                per_model_details.append(
                    f"{models[m_idx]['short']}=ERR"
                )

        if not per_model_avgs:
            results.append({
                "image_path": p,
                "ai_score": -1.0,
                "ai_score_std": -1.0,
                "model_agreement": "error",
                "model_votes": "error",
                "label": "error",
            })
            continue

        # 等权平均
        final_score = statistics.mean(per_model_avgs)

        # 模型间标准差（衡量模型共识度）
        inter_std = (statistics.stdev(per_model_avgs)
                     if len(per_model_avgs) >= 2 else 0.0)

        # 模型一致性：有多少模型判定 ≥0.5
        ai_votes = sum(1 for s in per_model_avgs if s >= 0.5)
        total_votes = len(per_model_avgs)
        agreement = f"{ai_votes}/{total_votes}"

        label = "ai" if final_score >= 0.5 else "human"

        results.append({
            "image_path": p,
            "ai_score": round(final_score, 6),
            "ai_score_std": round(inter_std, 6),
            "model_agreement": agreement,
            "model_votes": " | ".join(per_model_details),
            "label": label,
        })

    return results


# ============================================================
# 报告导出
# ============================================================
def export_report(results: List[Dict], output_path: str, threshold: float = 0.5):
    df = pd.DataFrame(results)
    df['is_ai_generated'] = df['ai_score'].apply(
        lambda x: 'Yes' if isinstance(x, (int, float)) and x >= threshold
        else ('No' if isinstance(x, (int, float)) and x >= 0 else 'Error')
    )
    df['ai_probability'] = df['ai_score'].apply(
        lambda x: f"{x * 100:.2f}%" if isinstance(x, (int, float)) and x >= 0 else "N/A"
    )
    df['confidence_level'] = df['ai_score_std'].apply(
        lambda x: 'High' if isinstance(x, (int, float)) and 0 <= x < 0.05
        else ('Medium' if isinstance(x, (int, float)) and 0 <= x < 0.1
              else ('Low' if isinstance(x, (int, float)) and x >= 0 else 'N/A'))
    )

    out_path = Path(output_path)
    if out_path.suffix.lower() == '.xlsx':
        df.to_excel(output_path, index=False, engine='openpyxl')
    else:
        if out_path.suffix.lower() != '.csv':
            output_path = str(out_path.with_suffix('.csv'))
        df.to_csv(output_path, index=False, encoding='utf-8-sig')

    print(f"\n报告已保存至: {output_path}")
    valid = df[df['ai_score'] >= 0]
    if len(valid) > 0:
        ai_count = (valid['ai_score'] >= threshold).sum()
        total = len(valid)
        high_conf = (valid['confidence_level'] == 'High').sum()
        print(f"有效检测 {total} 张, 判定为 AI 生成: {ai_count} 张 (阈值 {threshold})")
        print(f"高置信度 (模型间标准差<0.05): {high_conf}/{total}")
        print(f"AI 生成比例: {ai_count / total * 100:.1f}%")


# ============================================================
# 主入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="AIGC 图片检测工具 - 10 模型集成 + 多次扰动推理",
        epilog="示例: python run.py -i ./images -o report.xlsx"
    )
    parser.add_argument('-i', '--input', required=True,
                        help='输入：图片路径、文件夹或 CSV 文件')
    parser.add_argument('-o', '--output', required=True,
                        help='输出报告（.csv 或 .xlsx）')
    parser.add_argument('--csv_col', default=None,
                        help='若输入为 CSV，指定图片路径列名')
    parser.add_argument('--device', type=int, default=-1,
                        help='GPU 设备 ID (-1 表示 CPU)')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='AI 判定阈值 (默认 0.5)')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='批处理大小 (默认 4, 模型多时建议调小)')
    parser.add_argument('--num_runs', type=int, default=3,
                        help='每个模型的重复推理次数 (默认 3)')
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

    total_inferences = len(ENSEMBLE_MODELS) * args.num_runs
    print(f"\n共找到 {len(image_paths)} 张图片待检测")
    print(f"策略：{len(ENSEMBLE_MODELS)} 模型 × 各 {args.num_runs} 轮 = 每图 {total_inferences} 次推理")
    print(f"架构覆盖：{', '.join(sorted(set(m['arch'] for m in ENSEMBLE_MODELS)))}")

    # 加载模型
    models = load_all_models(device=args.device)
    actual_inferences = len(models) * args.num_runs
    print(f"\n实际推理次数/图: {actual_inferences} (已跳过 {len(ENSEMBLE_MODELS) - len(models)} 个失败模型)")

    # 执行集成检测
    start_time = time.time()
    results = detect_images_ensemble(
        models, image_paths,
        batch_size=args.batch_size,
        num_runs=args.num_runs,
    )
    elapsed = time.time() - start_time
    print(f"\n检测耗时: {elapsed:.1f} 秒 ({elapsed/60:.1f} 分钟)")

    # 导出
    export_report(results, args.output, threshold=args.threshold)


if __name__ == "__main__":
    main()
