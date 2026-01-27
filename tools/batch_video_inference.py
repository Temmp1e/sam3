#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
"""
批量视频推理脚本 - 使用 SAM3 对视频进行 curb 检测并生成 COCO 数据集。

功能:
    - 支持 mp4 视频文件或 jpg 图片序列文件夹
    - 按指定时间间隔采样（默认 1 秒）
    - 输出 COCO 格式的标注文件
    - 生成可视化结果

用法示例:
    # 单卡推理
    python tools/batch_video_inference.py \
        --video_dir /path/to/videos \
        --output_dir /path/to/output \
        --prompt "curb" \
        --sample_interval 1.0

    # 多卡推理
    python tools/batch_video_inference.py \
        --video_dir /path/to/videos \
        --output_dir /path/to/output \
        --prompt "curb" \
        --gpus 0,1,2,3

    # 指定检查点路径
    python tools/batch_video_inference.py \
        --video_dir /path/to/videos \
        --output_dir /path/to/output \
        --checkpoint /path/to/sam3.pt
"""

import argparse
import datetime
import glob
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="SAM3 批量视频推理 - 生成 COCO 数据集",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--video_dir",
        type=str,
        required=True,
        help="视频目录路径（包含 .mp4 文件或 jpg 图片序列子目录）",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="输出目录路径",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="SAM3 模型检查点路径（默认使用 HuggingFace 缓存）",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="curb",
        help="检测的文本提示（默认: curb）",
    )
    parser.add_argument(
        "--sample_interval",
        type=float,
        default=1.0,
        help="采样间隔，单位秒（默认: 1.0）",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="0",
        help="使用的 GPU 编号，逗号分隔（默认: 0）",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="是否生成可视化结果",
    )
    parser.add_argument(
        "--vis_color",
        type=str,
        default="lime",
        help="可视化边界框颜色（默认: lime）",
    )
    parser.add_argument(
        "--vis_alpha",
        type=float,
        default=0.5,
        help="可视化掩码透明度（默认: 0.5）",
    )
    parser.add_argument(
        "--min_score",
        type=float,
        default=0.3,
        help="最小置信度阈值（默认: 0.3）",
    )
    parser.add_argument(
        "--video_extensions",
        type=str,
        default=".mp4,.avi,.mov,.mkv",
        help="支持的视频扩展名，逗号分隔（默认: .mp4,.avi,.mov,.mkv）",
    )
    return parser.parse_args()


def find_videos(video_dir: str, extensions: List[str]) -> List[Path]:
    """查找目录下的所有视频文件。

    Args:
        video_dir: 视频目录
        extensions: 支持的扩展名列表

    Returns:
        视频文件路径列表
    """
    video_dir = Path(video_dir)
    videos = []

    # 查找视频文件
    for ext in extensions:
        videos.extend(video_dir.glob(f"*{ext}"))
        videos.extend(video_dir.glob(f"*{ext.upper()}"))

    # 查找 jpg 序列目录（如果目录包含 jpg 文件则视为视频）
    for subdir in video_dir.iterdir():
        if subdir.is_dir():
            jpg_files = list(subdir.glob("*.jpg")) + list(subdir.glob("*.JPG"))
            if len(jpg_files) > 0:
                videos.append(subdir)

    return sorted(videos)


def get_video_info(video_path: Path) -> Tuple[int, float, int, int]:
    """获取视频信息。

    Args:
        video_path: 视频路径

    Returns:
        (总帧数, fps, 宽度, 高度)
    """
    if video_path.is_file() and video_path.suffix.lower() in [
        ".mp4", ".avi", ".mov", ".mkv"
    ]:
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        return total_frames, fps, width, height
    elif video_path.is_dir():
        # jpg 序列目录
        jpg_files = sorted(
            glob.glob(os.path.join(str(video_path), "*.jpg"))
            + glob.glob(os.path.join(str(video_path), "*.JPG"))
        )
        total_frames = len(jpg_files)
        fps = 30.0  # 默认 fps
        if jpg_files:
            img = Image.open(jpg_files[0])
            width, height = img.size
        else:
            width, height = 0, 0
        return total_frames, fps, width, height
    else:
        raise ValueError(f"不支持的视频格式: {video_path}")


def load_video_frames(video_path: Path) -> List[np.ndarray]:
    """加载视频帧。

    Args:
        video_path: 视频路径

    Returns:
        帧列表 (RGB 格式)
    """
    frames = []

    if video_path.is_file():
        cap = cv2.VideoCapture(str(video_path))
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
    elif video_path.is_dir():
        jpg_files = sorted(
            glob.glob(os.path.join(str(video_path), "*.jpg"))
            + glob.glob(os.path.join(str(video_path), "*.JPG"))
        )
        # 尝试整数排序
        try:
            jpg_files.sort(
                key=lambda p: int(os.path.splitext(os.path.basename(p))[0])
            )
        except ValueError:
            jpg_files.sort()

        for jpg_file in jpg_files:
            img = np.array(Image.open(jpg_file).convert("RGB"))
            frames.append(img)

    return frames


def compute_sample_indices(
    total_frames: int,
    fps: float,
    sample_interval: float,
) -> List[int]:
    """计算采样帧索引。

    Args:
        total_frames: 总帧数
        fps: 帧率
        sample_interval: 采样间隔（秒）

    Returns:
        采样帧索引列表
    """
    frame_interval = int(fps * sample_interval)
    if frame_interval < 1:
        frame_interval = 1

    indices = list(range(0, total_frames, frame_interval))
    return indices


def mask_to_rle(mask: np.ndarray) -> Dict[str, Any]:
    """将二值掩码转换为 RLE 格式。

    Args:
        mask: 二值掩码 (H, W)

    Returns:
        RLE 编码字典
    """
    from pycocotools import mask as mask_util

    # 确保是 Fortran 顺序的 uint8 数组
    mask = np.asfortranarray(mask.astype(np.uint8))
    rle = mask_util.encode(mask)
    # counts 需要转换为字符串（如果是 bytes）
    if isinstance(rle["counts"], bytes):
        rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def mask_to_bbox(mask: np.ndarray) -> List[float]:
    """从掩码计算边界框。

    Args:
        mask: 二值掩码 (H, W)

    Returns:
        [x, y, width, height]
    """
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)

    if not np.any(rows) or not np.any(cols):
        return [0, 0, 0, 0]

    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]

    return [float(x_min), float(y_min), float(x_max - x_min + 1), float(y_max - y_min + 1)]


def create_visualization(
    image: np.ndarray,
    annotations: List[Dict],
    output_path: Path,
    color: str = "lime",
    alpha: float = 0.5,
) -> None:
    """创建单张图片的可视化。

    Args:
        image: 原图 (H, W, 3) RGB
        annotations: 标注列表
        output_path: 输出路径
        color: 边界框颜色
        alpha: 掩码透明度
    """
    import matplotlib.colors as mcolors
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    from pycocotools import mask as mask_util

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
        rgb_color = (0.0, 1.0, 0.0)

    # 创建掩码叠加层
    mask_overlay = np.zeros((height, width, 4), dtype=np.float32)

    for ann in annotations:
        bbox = ann["bbox"]
        score = ann.get("score", 1.0)
        category_name = ann.get("category_name", "unknown")
        segmentation = ann.get("segmentation")

        x, y, w, h = bbox

        # 绘制分割掩码
        if segmentation is not None:
            try:
                if isinstance(segmentation, dict) and "counts" in segmentation:
                    mask = mask_util.decode(segmentation)
                    mask_overlay[mask > 0] = (*rgb_color, alpha)
            except Exception as e:
                print(f"警告: 解码掩码失败: {e}")

        # 绘制边界框
        rect = patches.Rectangle(
            (x, y), w, h,
            linewidth=2.0,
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
            fontsize=10,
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


class BatchVideoInference:
    """批量视频推理类。"""

    def __init__(
        self,
        checkpoint: Optional[str] = None,
        gpus: List[int] = None,
        prompt: str = "curb",
        min_score: float = 0.3,
    ):
        """初始化推理器。

        Args:
            checkpoint: 模型检查点路径
            gpus: GPU 列表
            prompt: 检测提示词
            min_score: 最小置信度阈值
        """
        self.prompt = prompt
        self.min_score = min_score
        self.gpus = gpus or [0]

        # 延迟导入 SAM3 相关模块
        from sam3.model_builder import build_sam3_video_predictor

        # 查找检查点
        if checkpoint is None:
            # 尝试从 HuggingFace 缓存获取
            hf_cache = os.path.expanduser(
                "~/.cache/huggingface/hub/models--facebook--sam3"
            )
            if os.path.exists(hf_cache):
                # 查找最新的 snapshot
                snapshots_dir = os.path.join(hf_cache, "snapshots")
                if os.path.exists(snapshots_dir):
                    snapshots = os.listdir(snapshots_dir)
                    if snapshots:
                        checkpoint = os.path.join(
                            snapshots_dir, snapshots[0], "sam3.pt"
                        )

        if checkpoint is None or not os.path.exists(checkpoint):
            raise ValueError(
                f"找不到 SAM3 检查点。请指定 --checkpoint 参数或下载模型:\n"
                f"  huggingface-cli download facebook/sam3"
            )

        print(f"加载模型: {checkpoint}")
        print(f"使用 GPU: {self.gpus}")

        self.predictor = build_sam3_video_predictor(
            checkpoint_path=checkpoint,
            gpus_to_use=self.gpus,
        )

    def process_video(
        self,
        video_path: Path,
        sample_indices: List[int],
    ) -> Dict[int, Dict]:
        """处理单个视频。

        Args:
            video_path: 视频路径
            sample_indices: 采样帧索引

        Returns:
            {frame_idx: outputs} 字典
        """
        # 开始 session
        response = self.predictor.handle_request(
            request=dict(
                type="start_session",
                resource_path=str(video_path),
            )
        )
        session_id = response["session_id"]

        try:
            # 重置 session
            self.predictor.handle_request(
                request=dict(
                    type="reset_session",
                    session_id=session_id,
                )
            )

            # 添加文本提示
            response = self.predictor.handle_request(
                request=dict(
                    type="add_prompt",
                    session_id=session_id,
                    frame_index=0,
                    text=self.prompt,
                )
            )

            # 传播到整个视频
            outputs_per_frame = {}
            for response in self.predictor.handle_stream_request(
                request=dict(
                    type="propagate_in_video",
                    session_id=session_id,
                )
            ):
                frame_idx = response["frame_index"]
                # 只保留采样帧的结果
                if frame_idx in sample_indices:
                    outputs_per_frame[frame_idx] = response["outputs"]

            return outputs_per_frame

        finally:
            # 关闭 session 释放显存
            self.predictor.handle_request(
                request=dict(
                    type="close_session",
                    session_id=session_id,
                )
            )
            # 清理 GPU 缓存
            torch.cuda.empty_cache()

    def shutdown(self):
        """关闭推理器。"""
        self.predictor.shutdown()


def main():
    """主函数。"""
    args = parse_args()

    # 设置 GPU
    gpu_list = [int(g.strip()) for g in args.gpus.split(",")]
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    # 创建输出目录
    output_dir = Path(args.output_dir)
    images_dir = output_dir / "images"
    annotations_dir = output_dir / "annotations"
    vis_dir = output_dir / f"{args.prompt}_visualizations"

    images_dir.mkdir(parents=True, exist_ok=True)
    annotations_dir.mkdir(parents=True, exist_ok=True)
    if args.visualize:
        vis_dir.mkdir(parents=True, exist_ok=True)

    # 查找视频
    extensions = [ext.strip() for ext in args.video_extensions.split(",")]
    videos = find_videos(args.video_dir, extensions)
    print(f"找到 {len(videos)} 个视频")

    if not videos:
        print("错误: 未找到任何视频文件")
        sys.exit(1)

    # 初始化 COCO 数据结构
    coco_data = {
        "info": {
            "description": "SAM3 Video Batch Inference Dataset",
            "version": "1.0",
            "year": datetime.datetime.now().year,
            "date_created": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "contributor": "SAM3 Batch Video Inference",
        },
        "licenses": [{"id": 1, "name": "Unknown", "url": ""}],
        "images": [],
        "categories": [{"id": 1, "name": args.prompt, "supercategory": "object"}],
        "annotations": [],
    }

    image_id = 0
    annotation_id = 0

    # 初始化推理器
    # 注意：CUDA_VISIBLE_DEVICES 设置后，GPU 索引从 0 开始
    logical_gpus = list(range(len(gpu_list)))
    inferencer = BatchVideoInference(
        checkpoint=args.checkpoint,
        gpus=logical_gpus,
        prompt=args.prompt,
        min_score=args.min_score,
    )

    try:
        # 处理每个视频
        for video_path in tqdm(videos, desc="处理视频"):
            video_name = video_path.stem if video_path.is_file() else video_path.name
            print(f"\n处理视频: {video_name}")

            # 获取视频信息
            total_frames, fps, width, height = get_video_info(video_path)
            print(f"  帧数: {total_frames}, FPS: {fps:.2f}, 分辨率: {width}x{height}")

            # 计算采样索引
            sample_indices = compute_sample_indices(
                total_frames, fps, args.sample_interval
            )
            print(f"  采样帧数: {len(sample_indices)}")

            # 加载视频帧（用于保存采样图片）
            video_frames = load_video_frames(video_path)

            # 推理
            outputs_per_frame = inferencer.process_video(video_path, sample_indices)
            print(f"  推理完成，有效帧数: {len(outputs_per_frame)}")

            # 处理每个采样帧
            for frame_idx in sorted(outputs_per_frame.keys()):
                outputs = outputs_per_frame[frame_idx]
                frame = video_frames[frame_idx]

                # 生成文件名
                file_name = f"{video_name}_frame_{frame_idx:06d}.jpg"
                image_path = images_dir / file_name

                # 保存采样图片
                Image.fromarray(frame).save(image_path, quality=95)

                # 添加图片信息
                image_id += 1
                coco_data["images"].append({
                    "id": image_id,
                    "file_name": file_name,
                    "width": width,
                    "height": height,
                    "video_name": video_name,
                    "frame_index": frame_idx,
                })

                # 处理检测结果
                frame_annotations = []
                num_objects = len(outputs.get("out_obj_ids", []))

                for i in range(num_objects):
                    obj_id = outputs["out_obj_ids"][i]
                    score = float(outputs["out_probs"][i])
                    mask = outputs["out_binary_masks"][i]

                    # 过滤低置信度
                    if score < args.min_score:
                        continue

                    # 确保 mask 是 numpy 数组
                    if isinstance(mask, torch.Tensor):
                        mask = mask.cpu().numpy()

                    # 调整 mask 尺寸（如果需要）
                    if mask.shape != (height, width):
                        mask = cv2.resize(
                            mask.astype(np.float32),
                            (width, height),
                            interpolation=cv2.INTER_NEAREST,
                        )
                    mask = mask > 0.5

                    # 计算边界框和面积
                    bbox = mask_to_bbox(mask)
                    area = float(np.sum(mask))

                    if area < 1:
                        continue

                    # 转换为 RLE
                    rle = mask_to_rle(mask)

                    # 添加标注
                    annotation_id += 1
                    ann = {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": 1,
                        "category_name": args.prompt,
                        "bbox": bbox,
                        "segmentation": rle,
                        "area": area,
                        "score": score,
                        "iscrowd": 0,
                        "obj_id": int(obj_id),
                    }
                    coco_data["annotations"].append(ann)
                    frame_annotations.append(ann)

                # 生成可视化
                if args.visualize and frame_annotations:
                    vis_path = vis_dir / f"{video_name}_frame_{frame_idx:06d}_{args.prompt}_vis.jpg"
                    create_visualization(
                        frame,
                        frame_annotations,
                        vis_path,
                        color=args.vis_color,
                        alpha=args.vis_alpha,
                    )

            print(f"  保存了 {len([i for i in sample_indices if i in outputs_per_frame])} 张图片")

    finally:
        # 关闭推理器
        inferencer.shutdown()

    # 保存 COCO 标注文件
    annotations_path = annotations_dir / "annotations.json"
    with open(annotations_path, "w", encoding="utf-8") as f:
        json.dump(coco_data, f, indent=2, ensure_ascii=False)

    # 打印统计信息
    print("\n" + "=" * 50)
    print("处理完成!")
    print(f"  总图片数: {len(coco_data['images'])}")
    print(f"  总标注数: {len(coco_data['annotations'])}")
    print(f"  输出目录: {output_dir}")
    print(f"  标注文件: {annotations_path}")
    if args.visualize:
        print(f"  可视化目录: {vis_dir}")
    print("=" * 50)


if __name__ == "__main__":
    main()
