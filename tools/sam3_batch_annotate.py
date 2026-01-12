#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
"""
SAM3 批量标注脚本

使用 SAM3 模型对图片文件夹进行批量分割标注，输出 COCO 格式数据集。

用法示例：
    python sam3_batch_annotate.py \
        --input_dir /path/to/images \
        --output_dir /path/to/output \
        --prompts "dog,cat,person" \
        --confidence 0.5

输出目录结构：
    output/
    ├── images/              # 原图复制
    ├── annotations/
    │   └── annotations.json # COCO 格式标注
    └── visualizations/      # 可视化预览图
"""

import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

# 添加 sam3 到路径
SAM3_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SAM3_ROOT))

import sam3
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.train.masks_ops import rle_encode


# 支持的图片格式
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="SAM3 批量标注脚本 - 生成 COCO 格式数据集",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="输入图片文件夹路径",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="输出数据集目录路径",
    )
    parser.add_argument(
        "--prompts",
        type=str,
        required=True,
        help="文本提示，多个类别用逗号分隔（如 'dog,cat,person'）",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="置信度阈值 (默认: 0.5)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="模型权重路径（默认使用 HuggingFace 缓存）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="计算设备 (默认: cuda)",
    )
    parser.add_argument(
        "--no_visualization",
        action="store_true",
        help="不生成可视化预览图",
    )
    parser.add_argument(
        "--no_copy_images",
        action="store_true",
        help="不复制原图到输出目录",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="批处理大小 (默认: 1)",
    )
    return parser.parse_args()


def setup_output_dirs(output_dir: str) -> Tuple[Path, Path, Path]:
    """创建输出目录结构。

    Args:
        output_dir: 输出根目录路径

    Returns:
        (images_dir, annotations_dir, vis_dir) 三个目录的 Path 对象
    """
    output_path = Path(output_dir)
    images_dir = output_path / "images"
    annotations_dir = output_path / "annotations"
    vis_dir = output_path / "visualizations"

    images_dir.mkdir(parents=True, exist_ok=True)
    annotations_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    return images_dir, annotations_dir, vis_dir


def get_image_files(input_dir: str) -> List[Path]:
    """获取目录下所有支持的图片文件。

    Args:
        input_dir: 输入目录路径

    Returns:
        图片文件路径列表
    """
    input_path = Path(input_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")

    image_files = []
    for ext in SUPPORTED_EXTENSIONS:
        image_files.extend(input_path.glob(f"*{ext}"))
        image_files.extend(input_path.glob(f"*{ext.upper()}"))

    return sorted(set(image_files))


def load_model(
    checkpoint_path: Optional[str] = None,
    device: str = "cuda",
) -> Tuple[Sam3Processor, str]:
    """加载 SAM3 模型。

    Args:
        checkpoint_path: 模型权重路径
        device: 计算设备

    Returns:
        (processor, bpe_path) SAM3Processor 和 BPE 路径
    """
    # BPE 词表路径
    sam3_root = Path(sam3.__file__).parent.parent
    bpe_path = str(sam3_root / "assets" / "bpe_simple_vocab_16e6.txt.gz")

    # 默认模型路径（与 notebook 保持一致）
    if checkpoint_path is None:
        checkpoint_path = (
            "/root/.cache/huggingface/hub/models--facebook--sam3/"
            "snapshots/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt"
        )

    print(f"加载模型: {checkpoint_path}")
    print(f"设备: {device}")

    model = build_sam3_image_model(
        bpe_path=bpe_path,
        checkpoint_path=checkpoint_path,
        device=device,
    )
    processor = Sam3Processor(model, device=device)

    return processor, bpe_path


def process_single_image(
    processor: Sam3Processor,
    image_path: Path,
    prompts: List[str],
    confidence_threshold: float,
) -> Tuple[Dict, List[Dict]]:
    """处理单张图片。

    Args:
        processor: SAM3 处理器
        image_path: 图片路径
        prompts: 提示词列表
        confidence_threshold: 置信度阈值

    Returns:
        (image_info, annotations) 图片信息和标注列表
    """
    # 加载图片
    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    image_info = {
        "file_name": image_path.name,
        "width": width,
        "height": height,
    }

    # 设置图片
    state = processor.set_image(image)
    processor.confidence_threshold = confidence_threshold

    annotations = []

    # 对每个提示词进行分割
    for category_id, prompt in enumerate(prompts, start=1):
        # 重置状态（保留 backbone 特征）
        if "geometric_prompt" in state:
            del state["geometric_prompt"]
        for key in ["boxes", "masks", "masks_logits", "scores"]:
            if key in state:
                del state[key]

        # 执行分割
        try:
            state = processor.set_text_prompt(prompt.strip(), state)
        except Exception as e:
            print(f"  警告: 处理 '{prompt}' 时出错: {e}")
            continue

        # 提取结果
        if "masks" not in state or len(state["masks"]) == 0:
            continue

        masks = state["masks"]  # (N, 1, H, W)
        boxes = state["boxes"]  # (N, 4) [x0, y0, x1, y1]
        scores = state["scores"]  # (N,)

        # 转换为 RLE 格式
        masks_bool = masks.squeeze(1).bool()  # (N, H, W)
        rle_masks = rle_encode(masks_bool)

        # 生成标注
        for i in range(len(masks)):
            # 转换为 float32 以兼容 numpy
            x0, y0, x1, y1 = boxes[i].float().cpu().numpy()
            bbox = [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]
            area = int(masks_bool[i].sum().item())
            score = float(scores[i].float().cpu().numpy())

            ann = {
                "category_id": category_id,
                "category_name": prompt.strip(),
                "bbox": bbox,
                "segmentation": rle_masks[i],
                "area": area,
                "score": score,
                "iscrowd": 0,
            }
            annotations.append(ann)

    return image_info, annotations


def create_visualization(
    image_path: Path,
    annotations: List[Dict],
    output_path: Path,
    categories: List[str],
) -> None:
    """创建可视化预览图。

    Args:
        image_path: 原图路径
        annotations: 标注列表
        output_path: 输出路径
        categories: 类别列表
    """
    from pycocotools import mask as mask_util

    image = np.array(Image.open(image_path).convert("RGB"))
    height, width = image.shape[:2]

    fig, ax = plt.subplots(1, 1, figsize=(width / 100, height / 100), dpi=100)
    ax.imshow(image)
    ax.axis("off")

    # 颜色映射
    colors = plt.cm.tab10.colors

    # 绘制掩码和边界框
    mask_overlay = np.zeros((height, width, 4))

    for i, ann in enumerate(annotations):
        # 解码 RLE 掩码
        rle = ann["segmentation"]
        mask = mask_util.decode(rle)

        # 选择颜色
        cat_id = ann["category_id"]
        color = colors[(cat_id - 1) % len(colors)]

        # 叠加掩码
        mask_overlay[mask > 0] = (*color[:3], 0.5)

        # 绘制边界框
        x, y, w, h = ann["bbox"]
        rect = plt.Rectangle(
            (x, y), w, h,
            fill=False,
            edgecolor=color,
            linewidth=2,
        )
        ax.add_patch(rect)

        # 添加标签
        label = f"{ann['category_name']}: {ann['score']:.2f}"
        ax.text(
            x, y - 5,
            label,
            color="white",
            fontsize=8,
            bbox=dict(facecolor=color, alpha=0.7, edgecolor="none", pad=1),
        )

    ax.imshow(mask_overlay)

    plt.tight_layout(pad=0)
    plt.savefig(output_path, bbox_inches="tight", pad_inches=0, dpi=100)
    plt.close(fig)


def save_coco_annotations(
    images: List[Dict],
    annotations: List[Dict],
    categories: List[str],
    output_path: Path,
) -> None:
    """保存 COCO 格式标注文件。

    Args:
        images: 图片信息列表
        annotations: 标注列表
        categories: 类别列表
        output_path: 输出文件路径
    """
    # 构建类别信息
    category_list = [
        {"id": i + 1, "name": cat.strip()}
        for i, cat in enumerate(categories)
    ]

    coco_format = {
        "info": {
            "description": "SAM3 Auto-Annotation Dataset",
            "version": "1.0",
            "year": datetime.now().year,
            "date_created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "contributor": "SAM3 Batch Annotator",
        },
        "licenses": [
            {"id": 1, "name": "Unknown", "url": ""}
        ],
        "images": images,
        "annotations": annotations,
        "categories": category_list,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(coco_format, f, ensure_ascii=False, indent=2)

    print(f"标注文件已保存: {output_path}")


def main():
    """主函数。"""
    args = parse_args()

    # 设置 GPU
    if args.device == "cuda" and torch.cuda.is_available():
        # 启用 TF32 加速
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # 解析提示词
    prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]
    if not prompts:
        print("错误: 请提供至少一个有效的提示词")
        sys.exit(1)

    print(f"类别: {prompts}")
    print(f"置信度阈值: {args.confidence}")

    # 创建输出目录
    images_dir, annotations_dir, vis_dir = setup_output_dirs(args.output_dir)

    # 获取图片列表
    image_files = get_image_files(args.input_dir)
    if not image_files:
        print(f"错误: 在 {args.input_dir} 中未找到图片文件")
        sys.exit(1)

    print(f"找到 {len(image_files)} 张图片")

    # 加载模型
    print("\n正在加载 SAM3 模型...")
    processor, _ = load_model(args.checkpoint, args.device)
    print("模型加载完成\n")

    # 使用推理模式和自动混合精度
    with torch.inference_mode(), torch.autocast(args.device, dtype=torch.bfloat16):
        all_images = []
        all_annotations = []
        annotation_id = 1

        # 处理每张图片
        for idx, image_path in enumerate(tqdm(image_files, desc="处理进度")):
            # 处理图片
            image_info, annotations = process_single_image(
                processor,
                image_path,
                prompts,
                args.confidence,
            )

            # 添加图片 ID
            image_info["id"] = idx + 1
            all_images.append(image_info)

            # 添加标注 ID 和图片 ID
            for ann in annotations:
                ann["id"] = annotation_id
                ann["image_id"] = idx + 1
                annotation_id += 1
                all_annotations.append(ann)

            # 复制原图
            if not args.no_copy_images:
                dst_path = images_dir / image_path.name
                if not dst_path.exists():
                    shutil.copy2(image_path, dst_path)

            # 生成可视化
            if not args.no_visualization and annotations:
                vis_path = vis_dir / f"{image_path.stem}_vis.jpg"
                create_visualization(image_path, annotations, vis_path, prompts)

    # 保存标注文件
    annotations_path = annotations_dir / "annotations.json"
    save_coco_annotations(all_images, all_annotations, prompts, annotations_path)

    # 打印统计信息
    print("\n" + "=" * 50)
    print("标注完成!")
    print("=" * 50)
    print(f"图片总数: {len(all_images)}")
    print(f"标注总数: {len(all_annotations)}")
    for i, prompt in enumerate(prompts, start=1):
        count = sum(1 for ann in all_annotations if ann["category_id"] == i)
        print(f"  - {prompt}: {count} 个")
    print(f"\n输出目录: {args.output_dir}")
    print(f"  - 图片: {images_dir}")
    print(f"  - 标注: {annotations_path}")
    if not args.no_visualization:
        print(f"  - 可视化: {vis_dir}")


if __name__ == "__main__":
    main()


