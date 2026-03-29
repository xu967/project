DroneVehicle 多模态 OBB 备份实验说明
====================================
创建日期参考仓库内文件时间。

1) 本目录作用
   - 保存修改工程前的快照: trainMM_detect_snapshot_*.py.bak, utils.py.before_obb_verify.bak, dataset.py.before_obb_cache.bak
   - 提供 OBB 专用: 标签转换脚本、data yaml、模型 yaml、trainMM_obb.py

2) 主工程中被本实验修改的文件（用于正确读取 9 列 OBB 标签）
   - ultralytics/data/utils.py      → verify_image_label 增加 use_obb 分支
   - ultralytics/data/dataset.py   → cache_labels 传入 repeat(use_obb)
   若需还原，可用本目录 *.bak 覆盖回对应路径（注意路径为 ultralytics/data/）。

3) 数据流（与 HBB 完全分离）
   - 原始数据仍在: DroneVehicle/train/...
   - OBB 布局输出到: DroneVehicle_OBB/（images、images_ir 为链接，labels 为 9 列 txt）
   - 生成命令（在工程根）:
       python backup_obb_dronevehicle/prepare_dronevehicle_yolo_obb.py
       python backup_obb_dronevehicle/prepare_dronevehicle_yolo_obb.py --force

4) 训练
   - 在工程根执行:
       python backup_obb_dronevehicle/trainMM_obb.py
   - 权重与日志: runs/mm_train_obb/

5) 标签格式
   每行: class_id x1 y1 x2 y2 x3 y3 x4 y4 （均归一化 0~1，四点顺序与 VOC polygon 一致）
