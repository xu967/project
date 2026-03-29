# ============================================================
# 多模态训练脚本 (RGB + 红外)
# 适用数据集: DroneVehicle（ROOT/DroneVehicle，VOC XML → prepare 生成 images/labels + 红外链接）
# 支持: YOLOMM (YOLO系列) / RTDETRMM (RT-DETR系列)
# 统一训练参数: epochs=200, imgsz=640；batch 随 model_scale 调整（融合模块显存大；amp 已关）
# ============================================================

import os
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# 减轻显存碎片（PyTorch 2.x 用 PYTORCH_ALLOC_CONF）
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

from ultralytics import YOLOMM, RTDETRMM

from prepare_dronevehicle_yolo_layout import ensure_dronevehicle_yolo_layout

# B 工程根目录（trainMM.py 所在目录，例如 /root/B/MutilModel_3871538535）
ROOT = Path(__file__).resolve().parent

DRONE_DATA = ROOT / "DroneVehicle"
DATA_MM = ROOT / "data_dronevehicle_mm.yaml"

if __name__ == '__main__':
    ensure_dronevehicle_yolo_layout(DRONE_DATA)
    # ===================== 选择多模态模型 =====================
    # --- 消融 A0：仅 Concat+C3k2 融合（无 LFEM/NLFEM/FDFTM），关闭 fusion 辅助损失 ---
    model = YOLOMM(ROOT / 'ultralytics/cfg/models/mm/11/yolo11n-mm-mbsg-cm-cascade-V5-abl-A0-concat.yaml')

    # --- 断点续训: 从已有权重恢复 ---
    # model = YOLOMM(ROOT / 'runs/mm_train/yolo11n-mm-mbsg-cm-cascade-V5-abl-A0-dronevehicle/weights/last.pt')

    model.train(
        data=str(DATA_MM),
        # 双骨干+MBSG 极耗显存；fredft 等融合模块在 amp 下易出现 float/half 混用导致验证崩溃，故关闭 amp
        model_scale='n',
        epochs=200,
        batch=4,
        imgsz=640,
        cache='true',
        device=0,
        # Ultralytics 验证阶段 num_workers = workers*2；8→16 会触发 PyTorch「建议≤13」警告，6→12 安全
        workers=4,
        optimizer='SGD',
        amp=False,
        exist_ok=True,
        project=str(ROOT / 'runs/mm_train'),
        name='yolo11n-mm-mbsg-cm-cascade-V5-abl-A0-dronevehicle',
        # A0 无频域融合模块，勿开 fusion 辅助损失
        loss_fusion_v2=False,
        resume=False,
    )
