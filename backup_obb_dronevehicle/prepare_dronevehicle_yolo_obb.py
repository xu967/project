# -*- coding: utf-8 -*-
"""
DroneVehicle → YOLOMM OBB 标签（备份实验用，与 HBB 的 DroneVehicle/labels 分离）

输出目录默认: <工程根>/DroneVehicle_OBB/
  images/{train|val|test}   → 符号链接到原始 RGB
  images_ir/{train|val|test} → 符号链接到原始红外
  labels/{train|val|test}   → 每行 9 列: cls x1 y1 x2 y2 x3 y3 x4 y4（归一化 0~1）

依赖: 原始 DroneVehicle 下 train/trainlabel 等 VOC XML（与 prepare_dronevehicle_yolo_layout 相同）。
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

STAMP = ".yolomm_obb_layout_v1"

CLASS_MAP = {
    "car": 0,
    "van": 1,
    "bus": 2,
    "truck": 3,
    "truvk": 3,
    "feright": 4,
    "feright car": 4,
    "feright_car": 4,
    "freight_car": 4,
}

SPLITS = (
    ("train", "trainimg", "trainimgr", "trainlabel"),
    ("val", "valimg", "valimgr", "vallabel"),
    ("test", "testimg", "testimgr", "testlabel"),
)


def _polygon_four_points(elem: ET.Element) -> list[tuple[float, float]] | None:
    pts: list[tuple[float, float]] = []
    for child in elem:
        tag = child.tag.lower()
        if tag.startswith("x") and tag[1:].isdigit():
            yi = f"y{tag[1:]}"
            y_el = None
            for c2 in elem:
                if c2.tag.lower() == yi:
                    y_el = c2
                    break
            if y_el is not None and child.text and y_el.text:
                pts.append((float(child.text), float(y_el.text)))
    if len(pts) != 4:
        return None
    return pts


def _bndbox_to_corners(box: ET.Element) -> list[tuple[float, float]] | None:
    def num(tag: str) -> float:
        el = box.find(tag)
        if el is None or el.text is None:
            raise ValueError("missing")
        return float(el.text)

    try:
        xmin, ymin, xmax, ymax = num("xmin"), num("ymin"), num("xmax"), num("ymax")
    except Exception:
        return None
    return [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]


def _object_to_obb_line(obj: ET.Element, w: float, h: float) -> str | None:
    name_el = obj.find("name")
    if name_el is None or not (name_el.text or "").strip():
        return None
    raw = name_el.text.strip().lower()
    if raw == "*":
        return None
    cid = CLASS_MAP.get(raw)
    if cid is None:
        return None

    corners = None
    poly = obj.find("polygon")
    if poly is not None:
        corners = _polygon_four_points(poly)
    if corners is None:
        box = obj.find("bndbox")
        if box is not None:
            corners = _bndbox_to_corners(box)
    if corners is None or w <= 0 or h <= 0:
        return None

    xs = [p[0] / w for p in corners]
    ys = [p[1] / h for p in corners]
    xs = [min(max(x, 0.0), 1.0) for x in xs]
    ys = [min(max(y, 0.0), 1.0) for y in ys]
    parts = [str(cid)] + [f"{v:.6f}" for xy in zip(xs, ys) for v in xy]
    return " ".join(parts) + "\n"


def _convert_xml_to_obb_txt(xml_path: Path, txt_path: Path) -> None:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    if size is None:
        return
    w_el, h_el = size.find("width"), size.find("height")
    if w_el is None or h_el is None or not w_el.text or not h_el.text:
        return
    w, h = float(w_el.text), float(h_el.text)
    lines: list[str] = []
    for obj in root.findall("object"):
        line = _object_to_obb_line(obj, w, h)
        if line:
            lines.append(line)
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def _symlink_force(link: Path, target: Path) -> None:
    if link.is_symlink() or link.is_file():
        link.unlink()
    elif link.is_dir() and not link.is_symlink():
        raise RuntimeError(f"已存在非符号链接目录，请手动删除后重试: {link}")
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target, target_is_directory=True)


def ensure_dronevehicle_yolo_obb_layout(
    drone_src: Path,
    out_root: Path,
    *,
    force_relabel: bool = False,
) -> None:
    """
    drone_src: 原始 DroneVehicle（含 train/trainimg、trainlabel 等）
    out_root:  输出根目录（默认 DroneVehicle_OBB），与 HBB 用的 DroneVehicle 并列
    """
    drone_src = drone_src.resolve()
    out_root = out_root.resolve()
    if not drone_src.is_dir():
        raise FileNotFoundError(f"源 DroneVehicle 不存在: {drone_src}")

    stamp = out_root / STAMP
    images_dir = out_root / "images"
    images_ir_dir = out_root / "images_ir"
    labels_root = out_root / "labels"
    need_convert = force_relabel or not stamp.is_file()

    for split, rgb_sub, ir_sub, lbl_sub in SPLITS:
        src_rgb = drone_src / split / rgb_sub
        src_ir = drone_src / split / ir_sub
        src_lbl = drone_src / split / lbl_sub
        if not src_rgb.is_dir():
            raise FileNotFoundError(f"缺少 RGB 目录: {src_rgb}")

        dst_rgb = images_dir / split
        dst_ir = images_ir_dir / split
        _symlink_force(dst_rgb, Path(os.path.relpath(src_rgb, dst_rgb.parent)))
        if src_ir.is_dir():
            _symlink_force(dst_ir, Path(os.path.relpath(src_ir, dst_ir.parent)))

        if need_convert:
            labels_split = labels_root / split
            labels_split.mkdir(parents=True, exist_ok=True)
            for xml_file in src_lbl.glob("*.xml"):
                stem = xml_file.stem
                found = False
                for ext in (".jpg", ".png", ".jpeg", ".bmp"):
                    if (src_rgb / f"{stem}{ext}").exists():
                        found = True
                        break
                if not found:
                    continue
                _convert_xml_to_obb_txt(xml_file, labels_split / f"{stem}.txt")

    stamp.write_text("ok\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse
    import sys

    p = argparse.ArgumentParser(description="生成 DroneVehicle OBB 布局（YOLOMM task=obb）")
    p.add_argument(
        "drone_src",
        nargs="?",
        default=None,
        help="原始 DroneVehicle 目录（默认：工程根下 DroneVehicle）",
    )
    p.add_argument(
        "-o",
        "--out",
        default=None,
        help="输出根目录（默认：工程根下 DroneVehicle_OBB）",
    )
    p.add_argument("--force", action="store_true", help="重新转换全部 XML")
    args = p.parse_args()
    here = Path(__file__).resolve().parent.parent
    src = Path(args.drone_src).resolve() if args.drone_src else here / "DroneVehicle"
    out = Path(args.out).resolve() if args.out else here / "DroneVehicle_OBB"
    try:
        ensure_dronevehicle_yolo_obb_layout(src, out, force_relabel=args.force)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        sys.exit(1)
    print(f"OBB 布局完成: {out}（{STAMP}）")
