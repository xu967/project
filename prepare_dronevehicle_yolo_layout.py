# -*- coding: utf-8 -*-
"""
将 DroneVehicle 原始目录（trainimg/trainimgr + VOC XML）转为 YOLOMM 所需布局：
  <root>/images/{train|val|test}   → RGB
  <root>/images_ir/{train|val|test} → 红外
  <root>/labels/{train|val|test}   → YOLO txt（由多边形外接框生成）

Ultralytics 要求图像路径中包含片段 ``/images/``，以便映射到 ``/labels/``。
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

STAMP = ".yolomm_layout_v1"

# 与 data_dronevehicle_mm.yaml 中 names 一致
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


def _polygon_to_xyxy(elem: ET.Element) -> tuple[float, float, float, float] | None:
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
    if len(pts) < 2:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _bndbox_to_xyxy(box: ET.Element) -> tuple[float, float, float, float] | None:
    def num(tag: str) -> float:
        el = box.find(tag)
        if el is None or el.text is None:
            raise ValueError("missing")
        return float(el.text)

    try:
        return num("xmin"), num("ymin"), num("xmax"), num("ymax")
    except Exception:
        return None


def _object_to_xyxy(obj: ET.Element, w: float, h: float) -> tuple[int, float, float, float, float] | None:
    name_el = obj.find("name")
    if name_el is None or not (name_el.text or "").strip():
        return None
    raw = name_el.text.strip().lower()
    if raw == "*":
        return None
    cid = CLASS_MAP.get(raw)
    if cid is None:
        return None

    xyxy = None
    poly = obj.find("polygon")
    if poly is not None:
        xyxy = _polygon_to_xyxy(poly)
    if xyxy is None:
        box = obj.find("bndbox")
        if box is not None:
            xyxy = _bndbox_to_xyxy(box)
    if xyxy is None:
        return None

    xmin, ymin, xmax, ymax = xyxy
    if w <= 0 or h <= 0:
        return None
    bw = max(xmax - xmin, 1e-6)
    bh = max(ymax - ymin, 1e-6)
    xc = (xmin + xmax) / 2.0 / w
    yc = (ymin + ymax) / 2.0 / h
    nw = bw / w
    nh = bh / h
    xc = min(max(xc, 0.0), 1.0)
    yc = min(max(yc, 0.0), 1.0)
    nw = min(max(nw, 1e-6), 1.0)
    nh = min(max(nh, 1e-6), 1.0)
    return cid, xc, yc, nw, nh


def _convert_xml_to_yolo_txt(xml_path: Path, txt_path: Path) -> None:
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
        row = _object_to_xyxy(obj, w, h)
        if row is None:
            continue
        cid, xc, yc, nw, nh = row
        lines.append(f"{cid} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}\n")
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


def ensure_dronevehicle_yolo_layout(drone_root: Path, *, force_relabel: bool = False) -> None:
    """
    drone_root: .../DroneVehicle（内含 train/trainimg 等原始子目录）
    """
    drone_root = drone_root.resolve()
    if not drone_root.is_dir():
        raise FileNotFoundError(f"DroneVehicle 目录不存在: {drone_root}")

    stamp = drone_root / STAMP
    images_dir = drone_root / "images"
    images_ir_dir = drone_root / "images_ir"
    labels_root = drone_root / "labels"

    need_convert = force_relabel or not stamp.is_file()

    for split, rgb_sub, ir_sub, lbl_sub in SPLITS:
        src_rgb = drone_root / split / rgb_sub
        src_ir = drone_root / split / ir_sub
        src_lbl = drone_root / split / lbl_sub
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
                if not (src_rgb / f"{stem}.jpg").exists():
                    for ext in (".png", ".jpeg", ".bmp"):
                        if (src_rgb / f"{stem}{ext}").exists():
                            break
                    else:
                        continue
                _convert_xml_to_yolo_txt(xml_file, labels_split / f"{stem}.txt")

    stamp.write_text("ok\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse
    import sys

    epilog = """示例（每行单独执行，勿把文档占位符当路径）：
  cd 到工程根目录后：
    python prepare_dronevehicle_yolo_layout.py
    python prepare_dronevehicle_yolo_layout.py --force
  数据不在默认位置时再写真实绝对路径：
    python prepare_dronevehicle_yolo_layout.py /你的路径/DroneVehicle --force
"""
    p = argparse.ArgumentParser(
        description="为 YOLOMM 生成 DroneVehicle 的 images/images_ir/labels 布局",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=epilog,
    )
    p.add_argument(
        "drone_root",
        nargs="?",
        default=None,
        help="DroneVehicle 目录（默认：本脚本所在目录下的 DroneVehicle）",
    )
    p.add_argument("--force", action="store_true", help="重新转换全部 VOC 标签（忽略 .yolomm_layout_v1 标记）")
    args = p.parse_args()
    root = Path(args.drone_root).resolve() if args.drone_root else Path(__file__).resolve().parent / "DroneVehicle"
    try:
        ensure_dronevehicle_yolo_layout(root, force_relabel=args.force)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        print(
            "\n提示：不要把说明里的「/path/to/DroneVehicle」原样粘贴进终端。"
            "默认处理本工程下 DroneVehicle 时请只运行：\n"
            "  python prepare_dronevehicle_yolo_layout.py\n"
            "  或加 --force 强制重转 XML。",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"完成: {root}（已写入 {STAMP}）")
