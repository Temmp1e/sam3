#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
"""
从 COCO 标注文件中提取特定类别的可视化图片。

用法示例：
    python extract_category_visualization.py \
        --annotations /path/to/annotations.json \
        --images_dir /path/to/images \
        --output_dir /path/to/curb_visualization \
        --category curb

    # 使用默认参数（curb 类别）
    python extract_category_visualization.py \
        --annotations /path/to/annotations.json \
        --images_dir /path/to/images

    python tools/extract_category_visualization.py \
    --annotations /workspace/sam3/data/detection_datasets/annotations/annotations.json \
    --images_dir /workspace/sam3/data/detection_datasets/images \
    --category curb \
    --output_dir /workspace/sam3/data/detection_datasets/curb_visualizations
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="从 COCO 标注中提取特定类别的可视化",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--annotations",
        type=str,
        required=True,
        help="COCO 格式标注文件路径 (annotations.json)",
    )
    parser.add_argument(
        "--images_dir",
        type=str,
        required=True,
        help="原始图片目录路径",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="输出可视化目录 (默认: {images_dir}/../{category}_visualization)",
    )
    parser.add_argument(
        "--category",
        type=str,
        default="curb",
        help="要提取的类别名称 (默认: curb)",
    )
    parser.add_argument(
        "--color",
        type=str,
        default="lime",
        help="边界框颜色 (默认: lime)",
    )
    parser.add_argument(
        "--linewidth",
        type=float,
        default=2.0,
        help="边界框线宽 (默认: 2.0)",
    )
    parser.add_argument(
        "--fontsize",
        type=int,
        default=10,
        help="标签字体大小 (默认: 10)",
    )
    parser.add_argument(
        "--min_score",
        type=float,
        default=0.0,
        help="最小置信度阈值 (默认: 0.0，显示所有)",
    )
    parser.add_argument(
        "--mask_alpha",
        type=float,
        default=0.5,
        help="掩码透明度 (默认: 0.5)",
    )
    return parser.parse_args()


def load_annotations(annotations_path: str) -> Dict:
    """加载 COCO 标注文件。

    Args:
        annotations_path: 标注文件路径

    Returns:
        COCO 格式的标注字典
    """
    print(f"加载标注文件: {annotations_path}")
    with open(annotations_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"  - 图片数量: {len(data['images'])}")
    print(f"  - 标注数量: {len(data['annotations'])}")
    print(f"  - 类别: {[c['name'] for c in data['categories']]}")
    return data


def filter_annotations_by_category(
    coco_data: Dict,
    category_name: str,
    min_score: float = 0.0,
) -> Dict[int, List[Dict]]:
    """按类别筛选标注。

    Args:
        coco_data: COCO 标注数据
        category_name: 目标类别名称
        min_score: 最小置信度阈值

    Returns:
        {image_id: [annotations]} 的字典
    """
    # 查找类别 ID
    category_id = None
    for cat in coco_data["categories"]:
        if cat["name"].lower() == category_name.lower():
            category_id = cat["id"]
            break

    if category_id is None:
        # 尝试通过 category_name 字段匹配
        print(f"警告: 在 categories 中未找到 '{category_name}'，尝试通过 category_name 字段匹配")

    # 筛选标注
    filtered = {}
    count = 0
    for ann in coco_data["annotations"]:
        # 检查类别匹配
        match = False
        if category_id is not None and ann.get("category_id") == category_id:
            match = True
        elif ann.get("category_name", "").lower() == category_name.lower():
            match = True

        if match and ann.get("score", 1.0) >= min_score:
            image_id = ann["image_id"]
            if image_id not in filtered:
                filtered[image_id] = []
            filtered[image_id].append(ann)
            count += 1

    print(f"找到 {count} 个 '{category_name}' 标注，涉及 {len(filtered)} 张图片")
    return filtered


def create_visualization(
    image_path: Path,
    annotations: List[Dict],
    output_path: Path,
    color: str = "lime",
    linewidth: float = 2.0,
    fontsize: int = 10,
    mask_alpha: float = 0.5,
) -> None:
    """创建单张图片的可视化。

    Args:
        image_path: 原图路径
        annotations: 该图片的标注列表
        output_path: 输出路径
        color: 边界框颜色
        linewidth: 线宽
        fontsize: 字体大小
        mask_alpha: 掩码透明度
    """
    from pycocotools import mask as mask_util
    import matplotlib.colors as mcolors

    # 读取图片
    image = np.array(Image.open(image_path).convert("RGB"))
    height, width = image.shape[:2]

    # 创建图形
    dpi = 100
    fig, ax = plt.subplots(
        1, 1,
        figsize=(width / dpi, height / dpi),
        dpi=dpi,
    )
    ax.imshow(image)
    ax.axis("off")

    # 将颜色名称转换为 RGB
    try:
        rgb_color = mcolors.to_rgb(color)
    except ValueError:
        rgb_color = (0.0, 1.0, 0.0)  # 默认绿色

    # 创建掩码叠加层
    mask_overlay = np.zeros((height, width, 4), dtype=np.float32)

    # 绘制每个标注
    for ann in annotations:
        bbox = ann["bbox"]  # [x, y, width, height]
        score = ann.get("score", 1.0)
        category_name = ann.get("category_name", "unknown")
        segmentation = ann.get("segmentation")

        x, y, w, h = bbox

        # 绘制分割掩码
        if segmentation is not None:
            try:
                # 解码 RLE 掩码
                if isinstance(segmentation, dict) and "counts" in segmentation:
                    mask = mask_util.decode(segmentation)
                    # 叠加掩码颜色
                    mask_overlay[mask > 0] = (*rgb_color, mask_alpha)
            except Exception as e:
                print(f"警告: 解码掩码失败: {e}")

        # 绘制边界框
        rect = patches.Rectangle(
            (x, y), w, h,
            linewidth=linewidth,
            edgecolor=color,
            facecolor="none",
        )
        ax.add_patch(rect)

        # 绘制标签
        label = f"{category_name}: {score:.2f}"
        ax.text(
            x, y - 5,
            label,
            color="white",
            fontsize=fontsize,
            fontweight="bold",
            bbox=dict(
                facecolor=color,
                alpha=0.8,
                edgecolor="none",
                pad=2,
            ),
        )

    # 叠加掩码层
    ax.imshow(mask_overlay)

    # 保存
    plt.tight_layout(pad=0)
    plt.savefig(output_path, bbox_inches="tight", pad_inches=0, dpi=dpi)
    plt.close(fig)


def main():
    """主函数。"""
    args = parse_args()

    # 加载标注
    coco_data = load_annotations(args.annotations)

    # 构建 image_id -> image_info 映射
    image_id_to_info = {img["id"]: img for img in coco_data["images"]}

    # 筛选指定类别的标注
    filtered_annotations = filter_annotations_by_category(
        coco_data,
        args.category,
        args.min_score,
    )

    if not filtered_annotations:
        print(f"错误: 未找到类别 '{args.category}' 的标注")
        sys.exit(1)

    # 设置输出目录
    images_dir = Path(args.images_dir)
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = images_dir.parent / f"{args.category}_visualization"

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {output_dir}")

    # 处理每张图片
    print(f"\n开始生成 '{args.category}' 类别的可视化...")
    for image_id, annotations in tqdm(filtered_annotations.items(), desc="生成可视化"):
        # 获取图片信息
        image_info = image_id_to_info.get(image_id)
        if image_info is None:
            print(f"警告: 找不到 image_id={image_id} 的图片信息")
            continue

        file_name = image_info["file_name"]
        image_path = images_dir / file_name

        if not image_path.exists():
            print(f"警告: 图片不存在: {image_path}")
            continue

        # 生成输出文件名
        stem = image_path.stem
        output_path = output_dir / f"{stem}_{args.category}_vis.jpg"

        # 创建可视化
        create_visualization(
            image_path,
            annotations,
            output_path,
            color=args.color,
            linewidth=args.linewidth,
            fontsize=args.fontsize,
            mask_alpha=args.mask_alpha,
        )

    print(f"\n完成! 可视化已保存到: {output_dir}")
    print(f"共生成 {len(filtered_annotations)} 张图片")


if __name__ == "__main__":
    main()

