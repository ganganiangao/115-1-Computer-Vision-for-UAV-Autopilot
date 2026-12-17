"""Final 賽道環境與相依套件檢測工具（專為無 CUDA 筆電 + conda uav 環境設計）。

用法：
    conda activate uav
    python final_autopilot/check_env.py
"""

import importlib
import os
import sys

try:
    from . import config as cfg
except ImportError:
    import config as cfg


REQUIRED_MODULES = [
    ("cv2", "OpenCV (opencv-contrib-python==4.4.0.46)"),
    ("numpy", "NumPy (須維持 <2.0，建議 1.26.4)"),
    ("djitellopy", "DJI Tello SDK"),
    ("PIL", "Pillow"),
    ("torch", "PyTorch CPU (torch==2.5.1+cpu)"),
    ("torchvision", "TorchVision CPU (torchvision==0.20.1+cpu)"),
    ("yaml", "PyYAML"),
    ("scipy", "SciPy (<1.14)"),
    ("pandas", "Pandas (<2.3)"),
    ("matplotlib", "Matplotlib (<3.10)"),
    ("seaborn", "Seaborn"),
    ("requests", "Requests"),
    ("tqdm", "tqdm"),
]


def main():
    print("=" * 72)
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print("=" * 72)

    missing = []
    warnings = []

    for mod_name, desc in REQUIRED_MODULES:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "ok")
            print(f"[OK]      {mod_name:14s} == {ver:14s} | {desc}")
        except Exception as e:
            print(f"[MISSING] {mod_name:14s}                  | {desc} ({e})")
            missing.append(mod_name)

    print("-" * 72)
    # 檢查 OpenCV contrib / NumPy 版本衝突風險
    if "numpy" not in missing:
        import numpy as np
        major = int(np.__version__.split(".")[0])
        if major >= 2:
            warnings.append(f"numpy={np.__version__} >= 2.0，可能與 opencv-contrib-python 4.4 / Py3.9 套件衝突！")

    if "cv2" not in missing:
        import cv2
        has_ximg = hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning")
        has_aruco = hasattr(cv2, "aruco") and hasattr(cv2.aruco, "estimatePoseSingleMarkers")
        has_ippe = hasattr(cv2, "SOLVEPNP_IPPE")
        print(f"[CHECK]   cv2.ximgproc.thinning          : {has_ximg}")
        print(f"[CHECK]   cv2.aruco.estimatePoseSingle.. : {has_aruco}")
        print(f"[CHECK]   cv2.SOLVEPNP_IPPE              : {has_ippe}")
        if not has_ximg:
            warnings.append("缺少 cv2.ximgproc.thinning（骨架細化會降級較慢），請使用 uav 環境的 opencv-contrib-python 4.4.0.46。")
        if not has_aruco:
            warnings.append("缺少 cv2.aruco.estimatePoseSingleMarkers，請使用 uav 環境而非 base OpenCV 5.x。")

    if "torch" not in missing:
        import torch
        print(f"[CHECK]   torch.cuda.is_available()      : {torch.cuda.is_available()} (無 CUDA 筆電將自動使用 CPU 非同步推論)")

    print("-" * 72)
    # 檢查必要檔案（全部內建於 final_autopilot/assets 與 final_autopilot/yolov7）
    for label, path in [
        ("Tello 相機校正檔", cfg.CALIB_XML),
        ("Haar 人臉模型", cfg.HAAR_CASCADE_XML),
        ("YOLOv7 推論模組", os.path.join(cfg.YOLO_REPO_DIR, "models", "experimental.py")),
        ("YOLOv7 娃娃權重", cfg.YOLO_WEIGHTS),
    ]:
        exists = os.path.exists(path)
        tag = "[OK]     " if exists else "[MISSING]"
        print(f"{tag} {label}: {path}")
        if not exists:
            warnings.append(f"找不到必要檔案: {path}")

    # 若套件齊全，實測載入 best.pt 並驗證推論速度
    if not missing and os.path.exists(cfg.YOLO_WEIGHTS):
        print("-" * 72)
        print("[TEST] 實測載入獨立打包的 best.pt 並測試推論...")
        try:
            from .doll_detector import AsyncDollDetector
        except ImportError:
            from doll_detector import AsyncDollDetector
        det = AsyncDollDetector(enabled=True)
        if det.available:
            print(f"[OK]   YOLOv7 載入成功 ({det.device.upper()})！類別: {det.names} | cls_conf={det.cls_conf}")
            sample_img = os.path.join(cfg.FINAL_ROOT, "lab9", "runs", "train", "yolov7-lab09", "test_batch0_labels.jpg")
            if os.path.exists(sample_img):
                import cv2
                mosaic = cv2.imread(sample_img)
                if mosaic is not None:
                    mh, mw = mosaic.shape[:2]
                    th, tw = mh // 4, mw // 4
                    sn_tile = mosaic[2 * th : 3 * th, 0:tw]
                    gb_tile = mosaic[0:th, 0:tw]
                    p1, ms1 = det.infer_sync(sn_tile)
                    p2, ms2 = det.infer_sync(gb_tile)
                    avg_ms = 0.5 * (ms1 + ms2)
                    eff_fps = 1000.0 / max(1e-3, avg_ms)
                    s1 = [(x.raw_name, round(x.conf, 2)) for x in p1]
                    s2 = [(x.raw_name, round(x.conf, 2)) for x in p2]
                    print(
                        f"[OK]   實測單格推論: avg={avg_ms:.1f}ms ({eff_fps:.1f} FPS) | "
                        f"Snorlax格={s1} | Ginger格={s2} "
                        f"(跳幀 1/{cfg.YOLO_EVERY_N_FRAMES}f / >={cfg.YOLO_MIN_INTERVAL_S:.2f}s)"
                    )
            else:
                import numpy as np
                dummy = np.zeros((480, 640, 3), dtype=np.uint8)
                _, ms = det.infer_sync(dummy)
                eff_fps = 1000.0 / max(1e-3, ms)
                print(
                    f"[OK]   實測推論成功 (合成畫面): {ms:.1f}ms ({eff_fps:.1f} FPS) "
                    f"(跳幀 1/{cfg.YOLO_EVERY_N_FRAMES}f / >={cfg.YOLO_MIN_INTERVAL_S:.2f}s)"
                )
            det.close()
        else:
            warnings.append(f"YOLOv7 載入失敗: {det.load_error}")

    print("=" * 72)
    if missing:
        print(f"缺少 {len(missing)} 個套件: {', '.join(missing)}")
        print("\n建議在 conda uav 環境下以無衝突方式安裝（鎖定 numpy==1.26.4 與 opencv 4.4）：")
        print("  conda activate uav")
        print("  pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu -c final_autopilot/uav_constraints.txt")
        print("  pip install -r final_autopilot/requirements_uav_cpu.txt -c final_autopilot/uav_constraints.txt")
    elif warnings:
        print("套件皆已安裝，但有以下警告：")
        for w in warnings:
            print(f"  - {w}")
    else:
        print("所有 Final 賽道環境與模型檢查全部通過！可直接執行 final_autopilot/final_v3_rec.py")
    print("=" * 72)


if __name__ == "__main__":
    main()
