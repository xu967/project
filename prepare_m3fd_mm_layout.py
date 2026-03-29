# -*- coding: utf-8 -*-
"""
M3FD_Detection 原始布局为 visible / infrared / labels，
YOLO 多模态要求 RGB 路径含片段 ``/images/`` 才能映射到 ``/labels/``。
本脚本在数据集根下创建：
  images/{train,test}      -> visible/{train,test}
  images_ir/{train,test}   -> infrared/{train,test}
（仅符号链接，不复制图像）

M3FD 通常只有 train/test，无独立 val：验证集使用 test。
"""

from __future__ import annotations

import os
from pathlib import Path

STAMP = ".m3fd_yolomm_layout_v1"

LINKS = (
    ("images/train", "visible/train"),
    ("images/test", "visible/test"),
    ("images_ir/train", "infrared/train"),
    ("images_ir/test", "infrared/test"),
)


def _symlink_force(link: Path, target: Path) -> None:
    if link.is_symlink() or link.is_file():
        link.unlink()
    elif link.is_dir() and not link.is_symlink():
        raise RuntimeError(f"已存在非符号链接目录，请删除后重试: {link}")
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target, target_is_directory=True)


def ensure_m3fd_mm_layout(m3fd_root: Path) -> None:
    m3fd_root = m3fd_root.resolve()
    if not m3fd_root.is_dir():
        raise FileNotFoundError(f"M3FD 目录不存在: {m3fd_root}")
    for rel_link, rel_target in LINKS:
        src = m3fd_root / rel_target
        if not src.is_dir():
            raise FileNotFoundError(f"缺少目录: {src}")
        dst = m3fd_root / rel_link
        _symlink_force(dst, Path(os.path.relpath(src, dst.parent)))
    (m3fd_root / STAMP).write_text("ok\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse
    import sys

    p = argparse.ArgumentParser(description="为 YOLOMM 在 M3FD_Detection 下创建 images / images_ir 符号链接")
    p.add_argument("m3fd_root", nargs="?", default=None, help="M3FD_Detection 根目录（默认：脚本旁 M3FD_Detection）")
    args = p.parse_args()
    root = Path(args.m3fd_root).resolve() if args.m3fd_root else Path(__file__).resolve().parent / "M3FD_Detection"
    try:
        ensure_m3fd_mm_layout(root)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        sys.exit(1)
    print(f"完成: {root}（已写入 {STAMP}）")
