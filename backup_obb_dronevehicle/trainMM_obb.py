# ============================================================
# 多模态 OBB 训练（备份实验）— DroneVehicle
# 数据: DroneVehicle_OBB（9 列 OBB 标签，与 HBB 的 DroneVehicle/ 分离）
# 模型: backup_obb_dronevehicle/yolo11n-mm-dronevehicle-obb.yaml
#
# 首次运行前:
#   python backup_obb_dronevehicle/prepare_dronevehicle_yolo_obb.py
# 若改 XML 后重转:
#   python backup_obb_dronevehicle/prepare_dronevehicle_yolo_obb.py --force
# ============================================================

import os
import sys
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

BACKUP = Path(__file__).resolve().parent
ROOT = BACKUP.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLOMM

from backup_obb_dronevehicle.prepare_dronevehicle_yolo_obb import ensure_dronevehicle_yolo_obb_layout

DRONE_SRC = ROOT / "DroneVehicle"
DRONE_OBB_ROOT = ROOT / "DroneVehicle_OBB"
DATA_MM_OBB = BACKUP / "data_dronevehicle_mm_obb.yaml"
MODEL_OBB = BACKUP / "yolo11n-mm-dronevehicle-obb.yaml"

if __name__ == "__main__":
    ensure_dronevehicle_yolo_obb_layout(DRONE_SRC, DRONE_OBB_ROOT)

    model = YOLOMM(MODEL_OBB, task="obb")

    model.train(
        data=str(DATA_MM_OBB),
        task="obb",
        model_scale="n",
        epochs=200,
        batch=4,
        imgsz=640,
        cache="true",
        device=0,
        workers=4,
        optimizer="SGD",
        amp=False,
        exist_ok=True,
        project=str(ROOT / "runs/mm_train_obb"),
        name="yolo11n-mm-dronevehicle-obb",
        loss_fusion_v2=False,
        resume=False,
    )
