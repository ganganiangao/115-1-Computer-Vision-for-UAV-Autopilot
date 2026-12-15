"""Lab11 v1–v3 共用的 Tello 鏡頭校正。校正後的畫面中心對準光軸。"""

from pathlib import Path

import cv2
import numpy as np


CALIBRATION_FILE = Path(__file__).resolve().with_name("calibration_result.xml")
# 這份 XML 沒有記錄校正時的影像尺寸，依原 Tello 影像設定。
CALIBRATION_SIZE = (960, 720)


class WallCamera:
    def __init__(self, path=CALIBRATION_FILE):
        path = Path(path)
        # 用 Path 讀取，避免 Windows 上 OpenCV 無法開啟含中文的資料夾。
        xml = path.read_text(encoding="utf-8-sig")
        fs = cv2.FileStorage(xml, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
        try:
            self.intrinsic = fs.getNode("intrinsic").mat()
            self.distortion = fs.getNode("distortion").mat()
        finally:
            fs.release()
        k, d = self.intrinsic, self.distortion
        if (k is None or k.shape != (3, 3) or not np.isfinite(k).all()
                or min(k[0, 0], k[1, 1]) <= 0 or d is None or not np.isfinite(d).all()
                or d.size not in (4, 5, 8, 12, 14) or 1 not in d.shape):
            raise ValueError(f"相機校正檔的 intrinsic 或 distortion 無效：{path}")
        self.size = None
        self.maps = None
        print(f"[Camera] 已載入 {path}，校正基準 {CALIBRATION_SIZE[0]}x{CALIBRATION_SIZE[1]}")

    def undistort(self, rgb):
        """僅在影像尺寸改變時重建對照表，每個新影格只重映射一次。"""
        h, w = rgb.shape[:2]
        if self.size != (w, h):
            k = self.intrinsic.astype(np.float64)
            k[0] *= w / CALIBRATION_SIZE[0]
            k[1] *= h / CALIBRATION_SIZE[1]
            # 三版都用畫面中心對碼、追線，將新主點置中，避免偏移沿用到控制誤差。
            new_k, _ = cv2.getOptimalNewCameraMatrix(
                k, self.distortion, (w, h), 0, (w, h), centerPrincipalPoint=True)
            self.maps = cv2.initUndistortRectifyMap(
                k, self.distortion, None, new_k, (w, h), cv2.CV_16SC2)
            self.size = (w, h)
        # 若邊緣需補值，一律補白，避免黑邊被判成膠帶。
        return cv2.remap(rgb, *self.maps, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
