# 多模态 YOLOMM 检测脚本 - RGB 和 IR 同时推理 + GT 可视化
# GT 绘制与模型 plot() 一致：Ultralytics Annotator + colors(cls)，矩形框 + 左上角色块标签 + 白字
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from pathlib import Path

from ultralytics import YOLOMM
from ultralytics.utils.plotting import Annotator, colors

WEIGHT = '/root/B/MutilModel_3871538535/runs/mm_train/yolo11n-mm-mbsg-cm-cascade-V5-dronevehicle/weights/best.pt'
RGB_IMG = '/root/B/MutilModel_3871538535/DroneVehicle/val/valimg/00085.jpg'
IR_IMG = '/root/B/MutilModel_3871538535/DroneVehicle/val/valimgr/00085.jpg'

# GT：DroneVehicle 的 vallabel 为 VOC XML。设为 None 则自动使用 val/vallabel/{与 RGB 同名的 stem}.xml
GT_XML = None

# VOC 类名（小写）→ 模型 class_id；无法从 model.names 自动对应时在此补（如 {'van': 0}）
GT_CLASS_MAP = {}

PROJECT = 'runs/detect'
NAME = 'drone-mm-00085-dual-ours'

# GT 与推理一致：None 则与 Annotator 默认相同（随图像尺寸缩放线宽）；标签 False 则只画框
GT_LINE_WIDTH = None
GT_SHOW_LABEL = False


def _polygon_points(poly_el):
    xs, ys = [], []
    for i in range(1, 64):
        xe, ye = poly_el.find(f'x{i}'), poly_el.find(f'y{i}')
        if xe is None or ye is None or xe.text is None or ye.text is None:
            break
        xs.append(int(float(xe.text)))
        ys.append(int(float(ye.text)))
    if len(xs) < 3:
        return None
    return np.stack([xs, ys], axis=1).astype(np.int32)


def load_gt_voc_xml(xml_path):
    """
    读取 VOC XML，返回每项含 name、bbox (x1,y1,x2,y2)、pts（polygon 仅用于算外接框，绘制为水平框与推理一致）。
    """
    path = Path(xml_path)
    if not path.exists():
        return []

    tree = ET.parse(path)
    root = tree.getroot()
    items = []

    for obj in root.findall('object'):
        name_el = obj.find('name')
        name = name_el.text.strip() if name_el is not None and name_el.text else '?'

        bbox_el = obj.find('bndbox')
        poly_el = obj.find('polygon')

        if bbox_el is not None:
            x1 = int(float(bbox_el.find('xmin').text))
            y1 = int(float(bbox_el.find('ymin').text))
            x2 = int(float(bbox_el.find('xmax').text))
            y2 = int(float(bbox_el.find('ymax').text))
            items.append({'name': name, 'bbox': (x1, y1, x2, y2)})
        elif poly_el is not None:
            pts = _polygon_points(poly_el)
            if pts is None:
                continue
            x1, y1 = int(pts[:, 0].min()), int(pts[:, 1].min())
            x2, y2 = int(pts[:, 0].max()), int(pts[:, 1].max())
            items.append({'name': name, 'bbox': (x1, y1, x2, y2)})
        else:
            continue

    return items


def _clip_box(x1, y1, x2, y2, w, h):
    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w - 1, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h - 1, y2))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def _normalize_names(names):
    if not names:
        return {0: 'object'}
    return {int(k): str(v) for k, v in names.items()}


def build_name_to_cls(names, extra_map=None):
    """model.names 中类别名（小写）→ class_id，供 VOC name 对齐；extra_map 覆盖/补充。"""
    m = {}
    for k, v in names.items():
        m[str(v).strip().lower()] = int(k)
    if extra_map:
        for k, v in extra_map.items():
            m[str(k).strip().lower()] = int(v)
    return m


def draw_gt_like_predict(img, gt_items, names, name_to_cls, show_label=GT_SHOW_LABEL, line_width=GT_LINE_WIDTH):
    """
    与 MultiModalResults._annotate_image / r.plot(conf=False) 相同绘制管线：
    框线宽、字体比例、标签位置与配色均走 Annotator.box_label + colors(cls_id, True)。
    polygon 标注仅画外接水平矩形，与 Detect 头输出一致。
    """
    if not gt_items:
        return img.copy()

    names = _normalize_names(names)
    h, w = img.shape[:2]
    im = np.ascontiguousarray(img.copy())
    annotator = Annotator(im, line_width=line_width, pil=False)

    for it in gt_items:
        x1, y1, x2, y2 = _clip_box(*it['bbox'], w, h)
        if x1 >= x2 or y1 >= y2:
            continue

        raw = it['name'].strip()
        lo = raw.lower()
        cls_id = name_to_cls.get(lo, 0)
        color = colors(cls_id, True)

        if show_label:
            if lo in name_to_cls:
                label = str(names.get(cls_id, raw)).lower()
            else:
                label = lo
        else:
            label = ''

        annotator.box_label(box=[x1, y1, x2, y2], label=label, color=color)

    return annotator.result()


def resolve_gt_xml_path(rgb_path, explicit):
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    stem = Path(rgb_path).stem
    p = Path(rgb_path).parent.parent / 'vallabel' / f'{stem}.xml'
    return p if p.exists() else None


def merge_side_by_side(left, right):
    h0, w0 = left.shape[:2]
    h1, w1 = right.shape[:2]
    if h0 != h1:
        right = cv2.resize(right, (int(w1 * h0 / h1), h0))
    return np.hstack([left, right])


if __name__ == '__main__':
    model = YOLOMM(WEIGHT)
    save_dir = Path(PROJECT) / NAME
    save_dir.mkdir(parents=True, exist_ok=True)

    rgb_orig = cv2.imread(RGB_IMG)
    ir_orig = cv2.imread(IR_IMG)
    if rgb_orig is None or ir_orig is None:
        raise FileNotFoundError(f'无法读取图像: RGB={RGB_IMG!r} IR={IR_IMG!r}')

    results = model.predict(
        rgb_source=RGB_IMG,
        x_source=IR_IMG,
        save=False,
        imgsz=640,
        conf=0.25,
        iou=0.7,
    )

    sample_id = Path(RGB_IMG).stem
    x_modality = 'ir'

    for r in results:
        annotated = r.plot(conf=False)
        sample_id = r.meta.get('id', sample_id)
        x_modality = r.meta.get('x_modality', x_modality)

        cv2.imwrite(str(save_dir / f'{sample_id}_rgb.jpg'), annotated['rgb'])
        if 'x' in annotated:
            cv2.imwrite(str(save_dir / f'{sample_id}_{x_modality}.jpg'), annotated['x'])

        merged = r.plot_merged(conf=False)
        if merged is not None:
            cv2.imwrite(str(save_dir / f'{sample_id}_multimodal.jpg'), merged)

    gt_path = resolve_gt_xml_path(RGB_IMG, GT_XML)
    if gt_path is not None:
        gt_items = load_gt_voc_xml(gt_path)
        if gt_items:
            name_to_cls = build_name_to_cls(model.names, GT_CLASS_MAP)
            rgb_gt = draw_gt_like_predict(
                rgb_orig, gt_items, model.names, name_to_cls, GT_SHOW_LABEL, GT_LINE_WIDTH
            )
            ir_gt = draw_gt_like_predict(
                ir_orig, gt_items, model.names, name_to_cls, GT_SHOW_LABEL, GT_LINE_WIDTH
            )
            cv2.imwrite(str(save_dir / f'{sample_id}_gt_rgb.jpg'), rgb_gt)
            cv2.imwrite(str(save_dir / f'{sample_id}_gt_{x_modality}.jpg'), ir_gt)
            cv2.imwrite(
                str(save_dir / f'{sample_id}_gt_multimodal.jpg'),
                merge_side_by_side(rgb_gt, ir_gt),
            )
            print(f'GT 已绘制（{len(gt_items)} 个目标，与推理同风格），来自 {gt_path}')
        else:
            print(f'[提示] GT 文件无有效目标: {gt_path}')
    else:
        print('[提示] 未找到 GT XML（可设置 GT_XML 或保证 val/vallabel/{{stem}}.xml 存在）')

    print(f'\n检测完成，结果已保存至 {PROJECT}/{NAME}/')
    print(f'  - {sample_id}_rgb.jpg')
    print(f'  - {sample_id}_{x_modality}.jpg')
    print(f'  - {sample_id}_multimodal.jpg')
    print(f'  - {sample_id}_gt_rgb.jpg / _gt_{x_modality}.jpg / _gt_multimodal.jpg（若存在 VOC 标注）')
