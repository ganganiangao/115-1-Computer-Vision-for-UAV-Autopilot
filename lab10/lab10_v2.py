# -*- coding: utf-8 -*-
"""
Lab10 追線 (Tello EDU, 前鏡頭對著貼黑線的牆/板子)

    python lab10.py            # Part 1: 直角賽道, 追水平 + 垂直線 (4 方向), ArUco id 2
    python lab10.py --diag     # Part 2: 三角形賽道, 追斜線 (8 方向, 含 45 度), ArUco id 4
    python lab10.py --cam 0    # 不連無人機, 用筆電鏡頭測偵測與決策 (只印指令)

#  手動控制 (OpenCV 視窗要在前景)
=========================== [ 快捷鍵速查表 ] ===========================
  【飛行狀態】          【鍵盤佈局對照】              【賽道除錯救援】
   [1] 起飛                [w] 前進                    [r] 狀態重置為 0
   [2] 降落        [a] 左移         [d] 右移           [b] 狀態退回上一關
   [3] 急停懸停            [s] 後退                    [n] 強制跳下一關
   [ESC] 緊降退出
  ---------------------------------------------------------------------
  【高度與轉向】        【狀態查詢】
   [x] 上升              [5] 查詢高度
   [z] 下降              [6] 查詢電量
   [c] 順時針轉 45°(右轉)
   [v] 逆時針轉 45°(左轉)
=======================================================================
  狀態: 0 對齊起點 ArUco -> 1 追線 -> 2 對齊終點 ArUco -> 3 降落
  [1] 起飛後自動從狀態 0 開始; [3] 或任何手動鍵會暫停自動,
  按 [r]/[b]/[n] 會從對應狀態繼續自動。

線的偵測用投影片「參考方法 2」: 灰階 -> GaussianBlur -> Canny -> dilate (讓粗黑線的
兩條邊緣合成一塊) -> close 填滿 -> open(先 erode 再 dilate) 去掉細線雜訊。
決策用九宮格 (3x3), 規則見 LineFollower 上方的說明表。
"""
import argparse
import math
import time

import cv2
import numpy as np

# ===================== 可調參數 =====================
CALIB_FILE = "calibration_result.xml"   # 節點: intrinsic, distortion
ARUCO_DICT = cv2.aruco.DICT_4X4_50
MARKER_LEN = 15.0          # cm, ArUco 實際邊長
# 各賽道的 ArUco id (起點和終點是同一個 marker: 繞一圈回到原點)
COURSE_MARKER_ID = {
    "hv": 2,               # 直角賽道 (python lab10.py)
    "diag": 4,             # 三角形賽道 (python lab10.py --diag)
}
START_ID = None            # 執行時依賽道自動設定, 不用改這裡
END_ID = None
ALIGN_DIST = 80.0          # cm, 起點對齊時與 marker 的距離 (也就是追線時離牆的距離)
LAND_DIST = 70.0           # cm, 終點對齊距離
ALIGN_TOL_XY = 6.0         # cm, 對齊容許誤差
ALIGN_TOL_Z = 10.0         # cm
ALIGN_OK_FRAMES = 15       # 連續幾幀在容許範圍內才算對齊完成
YAW_ALIGN = True           # 對齊時順便把機頭轉正對 marker (方向反了就把 YAW_SIGN 改成 -1)
YAW_SIGN = 1
MIN_FOLLOW_SEC = 6.0       # 開始追線後至少幾秒才接受終點 marker (避免一開始又看到起點 marker 就降落)
INIT_DIR = None            # 起點對齊完後的第一個方向, None = 自動 (看哪個邊格有線)
                           # 也可以指定 "R" "L" "U" "D" "UR" "UL" "DR" "DL"

PROC_W, PROC_H = 480, 360  # 線偵測用的縮小影像大小
SPEED = 18                 # 沿線前進速度 (rc 單位 -100~100)
SHIFT_STRONG = 16          # 九宮格表格: 線在旁邊格 -> 大幅修正
SHIFT_SLIGHT = 8           #             線在中間+旁邊 -> 小幅修正
FINE_K = 0.25              # 線在正中格時, 用格內質心再做比例微調
TURN_PENALTY = 0.05        # 選方向時每多轉 45 度扣的分數 (越大越不愛轉彎)
CONFIRM_FRAMES = 3         # 新方向要連續出現幾幀才真的轉
LOST_BACK_FRAMES = 15      # 線消失超過幾幀就慢慢往後退, 讓視野變大
LOST_BACK_SPEED = 10
TELLO_FRAME_RGB = True     # djitellopy 新版 frame 是 RGB (投影片也用 COLOR_RGB2GRAY)

# 線偵測預設值 (程式執行時可用 "tune" 視窗的滑桿調)
DEFAULT_TUNE = dict(blur=5, canny_lo=50, canny_hi=150, dilate=5, close=21, open=11, cell_on=6)

# ===================== 方向定義 =====================
# 影像座標: x 向右, y 向下。依逆時針排列, 相鄰差 45 度
ORDER = [(1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1)]
NAMES = {(1, 0): "R", (1, -1): "UR", (0, -1): "U", (-1, -1): "UL",
         (-1, 0): "L", (-1, 1): "DL", (0, 1): "D", (1, 1): "DR"}
BY_NAME = {v: k for k, v in NAMES.items()}


def cell_of(d):
    """方向 d 對應到九宮格的哪一格 (row, col)。中心是 (1,1)。"""
    return 1 + d[1], 1 + d[0]


def turn_steps(a, b):
    """a 轉到 b 要轉幾個 45 度 (0~4)。"""
    k = (ORDER.index(b) - ORDER.index(a)) % 8
    return min(k, 8 - k)


# ===================== 線偵測 (參考方法 2) =====================
def detect_line(img_bgr, tune, exclude_polys=()):
    """回傳二值 mask (255 = 黑線)。img_bgr 已縮成 PROC_W x PROC_H。"""
    k = tune["blur"] | 1                                  # kernel_size 要是奇數
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (k, k), 0)
    edges = cv2.Canny(blur, tune["canny_lo"], tune["canny_hi"])

    # 1) dilate: 粗黑線的左右兩條邊緣長胖後黏在一起
    dk = max(1, tune["dilate"])
    mask = cv2.dilate(edges, np.ones((dk, dk), np.uint8), iterations=1)
    # 2) close: 把兩條邊緣中間的黑線內部填滿
    ck = max(1, tune["close"])
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((ck, ck), np.uint8))
    # 3) open = 先 erode 再 dilate: 比 kernel 細的線 (木紋、接縫) 會被消掉
    ok = max(1, tune["open"])
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((ok, ok), np.uint8))

    # ArUco 自己也有黑邊, 把它挖掉免得被當成線
    for poly in exclude_polys:
        c = poly.mean(axis=0)
        big = ((poly - c) * 1.5 + c).astype(np.int32)
        cv2.fillPoly(mask, [big], 0)

    # 只留最靠近畫面中心的那條 (避免追到旁邊其他黑線)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return mask
    min_area = 0.004 * mask.size
    best, best_d = 0, 1e18
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        d = _DIST[labels == i].min()
        if d < best_d:
            best, best_d = i, d
    out = np.zeros_like(mask)
    if best:
        out[labels == best] = 255
    return out


_yy, _xx = np.mgrid[0:PROC_H, 0:PROC_W]
_DIST = np.hypot(_xx - PROC_W / 2, _yy - PROC_H / 2)


def grid_ratios(mask):
    """九宮格每格中黑線像素的比例 (3x3, 0~1)。"""
    h, w = mask.shape
    r = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            cell = mask[i * h // 3:(i + 1) * h // 3, j * w // 3:(j + 1) * w // 3]
            r[i, j] = np.count_nonzero(cell) / cell.size
    return r


# ===================== 九宮格追線決策 =====================
"""
投影片的 3 sensor 表 (車子前方左/中/右 三格):
    0 1 0 前進      0 0 1 右轉      1 0 0 左轉
    0 1 1 微右      1 1 0 微左      0 0 0 / 1 1 1 / 1 0 1 停

無人機改成九宮格:
  (A) 「往哪走」= 看外圈 8 格 (邊格 = 上下左右, 角格 = 斜向)。
      外圈有線的格子就是線離開畫面的出口。
      - 來時的方向 (正後方, 斜線模式含後方 ±45°) 不列入 -> 不會回頭
      - 轉彎後, 「轉彎前那段線」的出口也先封鎖, 直到那格沒線為止
        (例: 往下走轉成往右, 上中格還看得到剛走過的直線, 不能又往上)
      - 正前方那格有線 -> 繼續直走
      - 否則選有線、轉角最小的格子 -> 轉彎 (水平/垂直模式只看 4 個邊格)
      以往右走為例:
         0 0 0        0 1 0          0 0 0          0 0 1 (斜線模式)
         1 1 1 → 右   1 1 0 → 上     1 1 0 → 下     1 1 0 → 右上
         0 0 0        0 0 0          0 1 0          0 0 0

  (B) 「左右偏多少」= 把投影片的 3 sensor 表套在「通過中心、跟前進方向垂直」的那一排:
      往右/左走 -> 中間那一行 (上,中,下)
      往上/下走 -> 中間那一列 (左,中,右)
      往斜向走 -> 另一條對角線
      以往右走為例 (上,中,下):
         0 1 0  直走 (再用中格質心微調)    1 0 0  大幅往上 (前進減速)
         0 0 1  大幅往下 (前進減速)         1 1 0  稍微往上
         0 1 1  稍微往下                     1 1 1 / 1 0 1  不修正、減速 (轉角/交叉)
         0 0 0  線不在中間: 朝整條線的質心修正, 前進減速; 整張圖都沒線 -> 懸停/後退找線
"""


class LineFollower:
    def __init__(self, diag):
        self.allowed = ORDER if diag else ORDER[::2]
        self.diag = diag
        self.cur = None
        self.pending, self.pending_n = None, 0
        self.lost_n = 0
        self.blocked = set()    # 來時的路: 轉彎前那段線的出口, 等它離開畫面前都不准走

    def choose_dir(self, r, on):
        # 被封鎖的出口一旦沒線了 (舊線段已離開畫面) 就解除封鎖
        self.blocked = {d for d in self.blocked if r[cell_of(d)] >= on}
        # 遲滯: 目前方向那格只要一半門檻就算還有線 (剛轉彎還沒置中時, 線常壓在格線上)
        lit = [d for d in self.allowed if d not in self.blocked and
               r[cell_of(d)] >= (on * 0.5 if d == self.cur else on)]
        if self.cur is None:                       # 剛開始: 挑線最多的出口
            return max(lit, key=lambda d: r[cell_of(d)]) if lit else None
        max_turn = 1 if self.diag else 2           # 斜線模式: 前/±45 優先, 再考慮 ±90
        cands = [d for d in lit if turn_steps(self.cur, d) <= max_turn]
        if not cands and self.diag:
            cands = [d for d in lit if turn_steps(self.cur, d) == 2]
        if not cands:
            return self.cur
        score = lambda d: r[cell_of(d)] - TURN_PENALTY * turn_steps(self.cur, d)
        best = max(cands, key=score)
        # 左右兩邊分數一樣 (例如十字), 不確定就維持原方向
        ties = [d for d in cands if abs(score(d) - score(best)) < 1e-6 and d != best]
        if ties and self.cur not in cands:
            return self.cur
        return best

    def update(self, mask, tune):
        """回傳 (lr, ud, info)。lr 右正, ud 上正。"""
        on = tune["cell_on"] / 100.0
        r = grid_ratios(mask)
        info = {"ratios": r, "bits": None, "dir": self.cur}

        if r.max() < on:                           # 整張都沒線
            self.lost_n += 1
            info["lost"] = self.lost_n
            return 0, 0, info
        self.lost_n = 0

        # ---- (A) 方向 + 防抖 ----
        new = self.choose_dir(r, on)
        if self.cur is None:
            self.cur = new
        elif new != self.cur:
            if new == self.pending:
                self.pending_n += 1
            else:
                self.pending, self.pending_n = new, 1
            if self.pending_n >= CONFIRM_FRAMES:
                # 轉彎: 舊方向的反方向 (= 剛剛走過來的那段線) 先封鎖
                old = self.cur
                self.blocked = {d for d in ORDER if turn_steps(old, d) >= 3}
                self.cur, self.pending, self.pending_n = new, None, 0
        else:
            self.pending, self.pending_n = None, 0
        info["dir"] = self.cur
        if self.cur is None:
            return 0, 0, info

        dx, dy = self.cur
        norm = math.hypot(dx, dy)
        fx, fy = dx / norm, dy / norm              # 前進單位向量 (影像座標)
        px, py = -dy, dx                           # 垂直方向 (格子座標, 未正規化)
        pnx, pny = px / norm, py / norm

        # ---- (B) 投影片的 3 sensor 表 ----
        a = r[1 - py, 1 - px] >= on                # 垂直方向 "負側" 那格
        b = r[1, 1] >= on                          # 中心格
        c = r[1 + py, 1 + px] >= on                # 垂直方向 "正側" 那格
        bits = (int(a), int(b), int(c))
        info["bits"] = bits
        table = {
            (0, 1, 0): (1.0, 0),
            (0, 0, 1): (0.4, +SHIFT_STRONG),
            (1, 0, 0): (0.4, -SHIFT_STRONG),
            (0, 1, 1): (0.8, +SHIFT_SLIGHT),
            (1, 1, 0): (0.8, -SHIFT_SLIGHT),
            (1, 1, 1): (0.5, 0),
            (1, 0, 1): (0.5, 0),
        }
        h, w = mask.shape
        if bits in table:
            fwd, shift = table[bits]
            if bits == (0, 1, 0):                  # 直走時用中心格質心微調
                ys, xs = np.nonzero(mask[h // 3:2 * h // 3, w // 3:2 * w // 3])
                if len(xs):
                    ox = (xs.mean() - w / 6) / (w / 6)     # -1~1
                    oy = (ys.mean() - h / 6) / (h / 6)
                    shift = FINE_K * SHIFT_STRONG * 4 * (ox * pnx + oy * pny)
                    shift = float(np.clip(shift, -SHIFT_SLIGHT, SHIFT_SLIGHT))
        else:                                      # 0 0 0: 朝整條線的質心修正
            ys, xs = np.nonzero(mask)
            off = (xs.mean() - w / 2) * pnx + (ys.mean() - h / 2) * pny
            fwd, shift = 0.3, SHIFT_STRONG * float(np.sign(off))

        vx = fx * SPEED * fwd + pnx * shift
        vy = fy * SPEED * fwd + pny * shift
        return int(round(vx)), int(round(-vy)), info


# ===================== ArUco =====================
def load_calib(path):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    K = fs.getNode("intrinsic").mat()
    D = fs.getNode("distortion").mat()
    fs.release()
    if K is None:
        raise RuntimeError(f"讀不到 {path} 的 intrinsic")
    return K, D


def make_aruco_detector():
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    if hasattr(cv2.aruco, "ArucoDetector"):                       # OpenCV >= 4.7
        det = cv2.aruco.ArucoDetector(d, cv2.aruco.DetectorParameters())
        return lambda g: det.detectMarkers(g)
    p = cv2.aruco.DetectorParameters_create()
    return lambda g: cv2.aruco.detectMarkers(g, d, parameters=p)


_L = MARKER_LEN / 2
_OBJ = np.array([[-_L, _L, 0], [_L, _L, 0], [_L, -_L, 0], [-_L, -_L, 0]], np.float32)


def marker_pose(corner, K, D):
    """回傳 (tvec[x,y,z] cm, yaw 角度 rad)。yaw>0 表示機頭偏右。"""
    ok, rvec, tvec = cv2.solvePnP(_OBJ, corner.reshape(4, 2).astype(np.float32), K, D,
                                  flags=cv2.SOLVEPNP_IPPE_SQUARE)
    R, _ = cv2.Rodrigues(rvec)
    yaw = math.atan2(R[0, 2], -R[2, 2])
    return tvec.ravel(), yaw


class PID:
    def __init__(self, kp, ki, kd, lim):
        self.kp, self.ki, self.kd, self.lim = kp, ki, kd, lim
        self.reset()

    def reset(self):
        self.i, self.prev, self.t = 0.0, None, None

    def __call__(self, err):
        t = time.time()
        dt = 0.05 if self.t is None else max(1e-3, t - self.t)
        self.i = float(np.clip(self.i + err * dt, -50, 50))
        d = 0.0 if self.prev is None else (err - self.prev) / dt
        self.prev, self.t = err, t
        u = self.kp * err + self.ki * self.i + self.kd * d
        return int(np.clip(u, -self.lim, self.lim))


class Aligner:
    """把無人機對到 marker 正前方 dist 公分處。"""

    def __init__(self):
        self.pid_x = PID(0.5, 0.0, 0.1, 25)
        self.pid_y = PID(0.5, 0.0, 0.1, 25)
        self.pid_z = PID(0.4, 0.0, 0.1, 25)
        self.pid_yaw = PID(40, 0.0, 0.0, 20)
        self.ok_n = 0

    def reset(self):
        for p in (self.pid_x, self.pid_y, self.pid_z, self.pid_yaw):
            p.reset()
        self.ok_n = 0

    def update(self, tvec, yaw, dist):
        x, y, z = tvec
        lr = self.pid_x(x)
        ud = -self.pid_y(y)
        fb = self.pid_z(z - dist)
        yv = -YAW_SIGN * self.pid_yaw(yaw) if YAW_ALIGN and abs(yaw) > math.radians(5) else 0
        ok = abs(x) < ALIGN_TOL_XY and abs(y) < ALIGN_TOL_XY and abs(z - dist) < ALIGN_TOL_Z
        self.ok_n = self.ok_n + 1 if ok else 0
        return lr, fb, ud, yv, self.ok_n >= ALIGN_OK_FRAMES


# ===================== 畫面 =====================
def draw_overlay(vis, info, state, rc):
    h, w = vis.shape[:2]
    r = info.get("ratios") if info else None
    for i in range(3):
        for j in range(3):
            x0, y0, x1, y1 = j * w // 3, i * h // 3, (j + 1) * w // 3, (i + 1) * h // 3
            if r is not None:
                lit = r[i, j] >= _tune_get()["cell_on"] / 100.0
                if lit:
                    sub = vis[y0:y1, x0:x1]
                    sub[:] = (0.6 * sub + 0.4 * np.array([0, 200, 0])).astype(np.uint8)
                cv2.putText(vis, f"{r[i, j] * 100:.0f}", (x0 + 5, y0 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 255, 255), 1)
    d = info.get("dir") if info else None
    if d:
        c = (w // 2, h // 2)
        cv2.arrowedLine(vis, c, (c[0] + d[0] * 60, c[1] + d[1] * 60), (0, 0, 255), 3, tipLength=0.3)
    txt = f"{state}  dir={NAMES.get(d, '-')}  bits={info.get('bits') if info else None}"
    cv2.putText(vis, txt, (5, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cv2.putText(vis, f"rc lr={rc[0]} fb={rc[1]} ud={rc[2]} yaw={rc[3]}", (5, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)


_tune_cache = dict(DEFAULT_TUNE)


def _tune_get():
    return _tune_cache


def make_tune_window():
    cv2.namedWindow("tune")
    lim = dict(blur=31, canny_lo=255, canny_hi=255, dilate=31, close=61, open=61, cell_on=50)
    for k, v in DEFAULT_TUNE.items():
        cv2.createTrackbar(k, "tune", v, lim[k], lambda _: None)


def read_tune():
    for k in DEFAULT_TUNE:
        _tune_cache[k] = cv2.getTrackbarPos(k, "tune")
    return _tune_cache


# ===================== 主程式 =====================
def safe(fn, *args, retry=2):
    """呼叫 tello 指令; djitellopy 失敗會丟 TelloException, 這裡接住避免飛行中整支程式當掉。"""
    for i in range(retry):
        try:
            return fn(*args)
        except Exception as e:
            print(f"[警告] {fn.__name__}{args} 失敗 ({i + 1}/{retry}): {e}")
    return None


HELP_TEXT = '''
=========================== [ 快捷鍵速查表 ] ===========================
  【飛行狀態】          【鍵盤佈局對照】              【賽道除錯救援】
   [1] 起飛                [w] 前進                    [r] 狀態重置為 0
   [2] 降落        [a] 左移         [d] 右移           [b] 狀態退回上一關
   [3] 急停懸停            [s] 後退                    [n] 強制跳下一關
   [ESC] 緊降退出
  ---------------------------------------------------------------------
  【高度與轉向】        【狀態查詢】
   [x] 上升              [5] 查詢高度
   [z] 下降              [6] 查詢電量
   [c] 順時針轉 45°(右轉)
   [v] 逆時針轉 45°(左轉)
=======================================================================
  狀態: 0 對齊起點 ArUco -> 1 追線 -> 2 對齊終點 ArUco -> 3 降落
  [1] 起飛後自動從狀態 0 開始; [3] 或任何手動鍵會暫停自動,
  按 [r]/[b]/[n] 會從對應狀態繼續自動。
'''

STAGES = ["ALIGN_START", "FOLLOW", "ALIGN_END", "LAND"]
MANUAL_SPEED = 30
MANUAL_HOLD = 0.35        # 按一下手動鍵, rc 維持幾秒 (按住會因鍵盤連發一直維持)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag", action="store_true", help="Part 2 追斜線 (8 方向)")
    ap.add_argument("--cam", type=int, default=None, help="不飛, 用電腦鏡頭測試")
    ap.add_argument("--video", default=None, help="不飛, 用影片測試")
    args = ap.parse_args()

    global START_ID, END_ID
    course = "diag" if args.diag else "hv"
    START_ID = END_ID = COURSE_MARKER_ID[course]
    print(f"賽道: {'三角形' if args.diag else '直角'}, ArUco id = {START_ID}")

    K, D = load_calib(CALIB_FILE)
    detect_aruco = make_aruco_detector()
    make_tune_window()

    dry = args.cam is not None or args.video is not None
    if dry:
        cap = cv2.VideoCapture(args.video if args.video else args.cam)
        tello = None
    else:
        from djitellopy import Tello
        tello = Tello()
        tello.connect()
        print("battery:", tello.get_battery())
        tello.streamoff()
        tello.streamon()
        frame_read = tello.get_frame_read()

    print(HELP_TEXT)
    follower = LineFollower(args.diag)
    aligner = Aligner()
    stage = 0                 # 0 對齊起點, 1 追線, 2 對齊終點, 3 降落
    auto = False              # False = 手動 / 懸停
    flying = False
    follow_t0 = 0.0
    manual_rc, manual_until = [0, 0, 0, 0], 0.0
    status_msg = ""

    def enter_stage(i):
        nonlocal stage, follower, follow_t0
        stage = int(np.clip(i, 0, len(STAGES) - 1))
        aligner.reset()
        if STAGES[stage] == "FOLLOW":
            follower = LineFollower(args.diag)
            if INIT_DIR:
                follower.cur = BY_NAME[INIT_DIR]
            follow_t0 = time.time()
        print(f"[狀態] {stage} {STAGES[stage]}")

    def do_land():
        nonlocal flying, auto
        if tello and flying:
            tello.send_rc_control(0, 0, 0, 0)
            safe(tello.land, retry=3)
        flying, auto = False, False
        print("已降落")

    while True:
        if dry:
            ok, frame = cap.read()
            if not ok:
                break
        else:
            frame = frame_read.frame
            # 影像還沒進來前, djitellopy 給的是 400x300 的全黑圖, 先跳過
            if frame is None or frame.shape[:2] == (300, 400):
                cv2.waitKey(1)
                continue
            if TELLO_FRAME_RGB:
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        frame = frame.copy()
        tune = read_tune()

        # ---- ArUco ----
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detect_aruco(gray)
        markers = {}
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            for c, i in zip(corners, ids.ravel()):
                markers[int(i)] = c.reshape(4, 2)

        # ---- 線 ----
        small = cv2.resize(frame, (PROC_W, PROC_H))
        sx, sy = PROC_W / frame.shape[1], PROC_H / frame.shape[0]
        polys = [m * [sx, sy] for m in markers.values()]
        mask = detect_line(small, tune, polys)

        rc = [0, 0, 0, 0]
        info = None

        def pick(want):
            if want is not None:
                return want if want in markers else None
            return next(iter(markers)) if markers else None

        # ---- 自動任務 (狀態機) ----
        name = STAGES[stage]
        if auto and name == "ALIGN_START":
            mid = pick(START_ID)
            if mid is not None:
                tvec, yaw = marker_pose(markers[mid], K, D)
                lr, fb, ud, yv, done = aligner.update(tvec, yaw, ALIGN_DIST)
                rc = [lr, fb, ud, yv]
                if done:
                    print("起點對齊完成, 開始追線")
                    enter_stage(1)

        elif auto and name == "FOLLOW":
            lr, ud, info = follower.update(mask, tune)
            fb = -LOST_BACK_SPEED if info.get("lost", 0) > LOST_BACK_FRAMES else 0
            rc = [lr, fb, ud, 0]
            if pick(END_ID) is not None and time.time() - follow_t0 > MIN_FOLLOW_SEC:
                print("看到終點 marker, 對齊後降落")
                enter_stage(2)

        elif auto and name == "ALIGN_END":
            mid = pick(END_ID)
            if mid is not None:
                tvec, yaw = marker_pose(markers[mid], K, D)
                lr, fb, ud, yv, done = aligner.update(tvec, yaw, LAND_DIST)
                rc = [lr, fb, ud, yv]
                if done:
                    enter_stage(3)

        elif auto and name == "LAND":
            do_land()
            rc = [0, 0, 0, 0]

        # ---- 鍵盤 ----
        key = cv2.waitKey(1) & 0xFF
        if key == 27:                                   # ESC 緊降退出
            print("緊急降落並退出")
            break
        elif key == ord("1") and not flying:            # 起飛, 自動從狀態 0 開始
            if tello:
                safe(tello.takeoff, retry=1)
            flying = True
            enter_stage(0)
            auto = True
        elif key == ord("2"):                           # 降落
            do_land()
            rc = [0, 0, 0, 0]
        elif key == ord("3"):                           # 急停懸停 (暫停自動)
            auto = False
            manual_until = 0.0
            rc = [0, 0, 0, 0]
            print("急停懸停 (自動暫停, 按 r/b/n 繼續)")
        elif key == ord("r"):                           # 狀態重置為 0
            enter_stage(0)
            auto = True
        elif key == ord("b"):                           # 狀態退回上一關
            enter_stage(stage - 1)
            auto = True
        elif key == ord("n"):                           # 強制跳下一關
            enter_stage(stage + 1)
            auto = True
        elif key in (ord("c"), ord("v")):               # 轉 45 度
            auto = False
            if tello and flying:
                tello.send_rc_control(0, 0, 0, 0)
                if key == ord("c"):
                    safe(tello.rotate_clockwise, 45, retry=1)
                else:
                    safe(tello.rotate_counter_clockwise, 45, retry=1)
            print("順時針轉 45°" if key == ord("c") else "逆時針轉 45°")
        elif key == ord("5"):                           # 查詢高度
            status_msg = f"height = {safe(tello.get_height)} cm" if tello else "height: (dry run)"
            print(status_msg)
        elif key == ord("6"):                           # 查詢電量
            status_msg = f"battery = {safe(tello.get_battery)} %" if tello else "battery: (dry run)"
            print(status_msg)

        manual = {ord("w"): (0, MANUAL_SPEED, 0, 0), ord("s"): (0, -MANUAL_SPEED, 0, 0),
                  ord("a"): (-MANUAL_SPEED, 0, 0, 0), ord("d"): (MANUAL_SPEED, 0, 0, 0),
                  ord("x"): (0, 0, MANUAL_SPEED, 0), ord("z"): (0, 0, -MANUAL_SPEED, 0)}
        if key in manual:                               # 手動鍵: 暫停自動
            auto = False
            manual_rc, manual_until = list(manual[key]), time.time() + MANUAL_HOLD
        if not auto:
            rc = manual_rc if time.time() < manual_until else [0, 0, 0, 0]

        if tello and flying:
            tello.send_rc_control(*[int(v) for v in rc])
        elif dry and auto:
            print(STAGES[stage], "rc =", rc, "dir =", NAMES.get(info["dir"]) if info else "-")

        vis = small.copy()
        label = f"{stage}:{STAGES[stage]}" + ("" if auto else " (PAUSED)")
        draw_overlay(vis, info or {"ratios": grid_ratios(mask)}, label, rc)
        if status_msg:
            cv2.putText(vis, status_msg, (5, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        cv2.imshow("lab10", vis)
        cv2.imshow("mask", mask)

    if tello:
        if flying:
            tello.send_rc_control(0, 0, 0, 0)
            safe(tello.land, retry=3)
        safe(tello.streamoff, retry=1)
        safe(tello.end, retry=1)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()