"""期末賽道的所有可調參數。長度單位一律是 cm，角度是度，時間是秒。

賽道尺寸的來源請看 final_racetrack.md；現場要調參數時只改這個檔案。
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")        # 飛行需要的檔案都在 final/ 內，可以單獨複製這個資料夾

# ---------------------------------------------------------------- 檔案
CALIBRATION = os.path.join(ASSETS, "calibration_result.xml")   # 來自 lab11 (Tello 960x720)，不可換成 lab8 的
FACE_CASCADE = os.path.join(ASSETS, "haarcascade_frontalface_default.xml")     # 來自 lab8
DOLL_MODEL = os.path.join(HERE, "models", "doll_yolov7_tiny_640x480.onnx")
RESULTS_DIR = os.path.join(HERE, "results")

# ---------------------------------------------------------------- 相機
FRAME_W, FRAME_H = 960, 720
CAMERA_TILT_DEG = 10.0      # 鏡頭朝下的角度，由 Lab11 六組對齊紀錄反推 (8~11 度)

# ---------------------------------------------------------------- 賽道
MARKER_CM = 15.0
ID_WALL_START, ID_WALL_END, ID_BOARD, ID_LAND = 1, 2, 3, 4

BOARD_A_TOP = 175.0         # 第一段要飛越的板子頂端
TABLE1_HEIGHT = 95.0
TABLE1_REAR = 300.0         # 牆到桌子 1 後緣；桌子在 250~300
TURN_DIST = 400.0           # 右轉位置離牆的距離 (人臉2 到 Marker 3 中心為 100)
HOLE_BOTTOM, HOLE_TOP = 33.0, 72.0      # 板子 B 的洞口離地高度
FACE_W = 15.0               # 照片中的臉寬 (Haar 框)；會影響人臉測距，現場可校正

# ---------------------------------------------------------------- 各段飛行目標
# 第一段
FACE_TRIGGER = 120.0        # 靠近到離人臉這麼遠就開始爬升
CROSS_HEIGHT = 205.0        # 飛越板子 A 的高度
CROSS_MARGIN = 70.0         # 飛過板子 A 之後再多飛多少才開始下降
WALL_KEEPOUT = 105.0        # 飛越時離牆不可小於這個距離
DESCEND_KEEP = 140.0        # 過板後「先下降」時與牆保持的距離
# 牆面對齊
WALL_DIST = 95.0            # 追線與對齊 Marker 1、2 的離牆距離
ALIGN_ABOVE = 17.0          # 對齊時無人機比 marker 高多少 (95cm x tan10 度，marker 剛好在畫面中央)
# 第三段
BACKUP_HEIGHT = 140.0       # 後退越過桌子 1 的高度
FACE2_WAIT = 4.0            # 退到定位後最多再等人臉2 多久；逾時但位置已確認就繼續 (會記錄異常)
# 第四段
M3_DIST = 90.0              # 下降前離 Marker 3 的距離
M3_HEIGHT = 100.0           # 右轉時與對齊 Marker 3 的高度
HOLE_HEIGHT = 53.0          # 穿洞高度 (洞的正中央)
HOLE_GATE = (46.0, 60.0)    # ToF 在這個範圍內才准前進穿洞
HOLE_MARGIN = 45.0          # 穿過板子 B 後鏡頭再往前多少 (機身要完全離開板子)
M4_SEARCH = (95.0, 165.0)   # 找 Marker 4 的高度範圍
M4_FIRST_HEIGHT = 128.0
M4_APPROACH = 110.0         # 先在這個距離對齊左右，再靠近
LAND_DIST = 47.0            # 降落時鏡頭離 Marker 4 的距離；機身中心在鏡頭後約 3cm，剛好是桌子 2 中心 50
M4_ABOVE = 14.0             # 靠近時比 Marker 4 高多少
TABLE2_MIN_HEIGHT = 35.0    # ToF 要比估計高度少這麼多，才算下方是桌面

# ---------------------------------------------------------------- 控制 (RC 值，不是 cm/s)
# 飛行紀錄估計的速度比：左右約 0.8、前後約 1.6、上下約 0.4~0.5 (cm/s)/RC
#             kp    kd    最小  最大  死區(cm 或度)
GAIN_LAT = (0.80, 0.35, 9, 30, 3.0)
GAIN_FWD = (0.35, 0.20, 8, 28, 4.0)
GAIN_UP = (1.40, 0.30, 15, 45, 4.0)
GAIN_YAW = (1.50, 0.15, 8, 50, 1.5)
BACKUP_RC = 28
SPEED_SDK = 40              # SDK 定距移動 (forward N) 的速度 cm/s

MAX_HEIGHT = 250.0          # 高於此值禁止再上升
MIN_HEIGHT = 35.0           # 低於此值禁止再下降 (降落除外)

# ---------------------------------------------------------------- 第二段追線
BLACK_THRESH = 63           # Lab11 現場實測值，飛行中可用 [ ] 調整
MORPH_KERNEL = 7
MARKER_PAD = 0.38           # marker 外圍的固定膠帶也要遮掉 (marker 邊長的比例)
TAPE_CM = 2.3               # 黑膠帶寬度，只在量不到 marker 距離時使用
LINE_CRUISE = 28            # 直線段 RC
LINE_SLOW = 15              # 接近轉角時 RC
LINE_VERTICAL = 1.6         # 上下比左右慢，垂直分量要放大的倍率
LINE_KP, LINE_KD = 0.85, 0.40       # 垂直於線方向的誤差 (cm) -> RC
LINE_CORR_MAX = 16

# ---------------------------------------------------------------- 偵測
FACE_MIN_PX = 42            # 原圖像素；42px 約在 330cm
FACE_HITS = 3
DOLL_CONF = 0.45
DOLL_VOTES = 4              # 至少幾票才決定
DOLL_SHARE = 0.75           # 勝方至少要佔的比例

# ---------------------------------------------------------------- 逾時 (超過就懸停等待接管)
TIMEOUT = {
    "S1_SEARCH_FACE": 15, "S1_CLIMB": 12, "S1_CROSS": 16, "S1_DESCEND": 15, "S1_ALIGN_M1": 20,
    "S2_TRACK": 120, "S2_ALIGN_M2": 15,
    "S3_BACKUP": 25, "S3_DESCEND": 12,
    "S4_TURN": 10, "S4_ALIGN_M3": 20, "S4_DROP": 12, "S4_HOLE": 14, "S4_DOLL": 12,
    "S4_FIND_M4": 25, "S4_ALIGN_M4": 25, "S4_LAND": 15,
}
LINE_LOST_TIMEOUT = 5.0
FRAME_STALE = 0.5           # 這麼久沒有新影像就懸停
