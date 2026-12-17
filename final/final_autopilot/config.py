"""Final Course (EAB06) Autopilot Configuration.

All course geometry, ArUco IDs, camera calibration paths, vision thresholds,
wall-line tracking PID/pruning parameters, and 4-stage state parameters are
centralized here for quick tuning during EAB06 practice.
"""

import os

# ==========================================
# 路徑設定（一律相對於 final/ 根目錄，不覆蓋 lab8 / lab9 / lab11）
# ==========================================
PKG_DIR = os.path.dirname(os.path.abspath(__file__))
FINAL_ROOT = os.path.dirname(PKG_DIR)

# 相機內參：一律使用 Tello 無人機校正檔 lab11/calibration_result.xml
CALIB_XML = os.path.join(FINAL_ROOT, "lab11", "calibration_result.xml")

# Lab8 人臉 Haar cascade
HAAR_CASCADE_XML = os.path.join(FINAL_ROOT, "lab8", "haarcascade_frontalface_default.xml")

# Lab9 YOLOv7 模型與權重（卡比獸 Snorlax / 薑餅人 gingerbread man）
YOLO_REPO_DIR = os.path.join(FINAL_ROOT, "lab9")
YOLO_WEIGHTS = os.path.join(
    FINAL_ROOT, "lab9", "runs", "train", "yolov7-lab09", "weights", "best.pt"
)

# 實驗輸出根目錄：final/results/YYYY-MM-DD-HHMM_<名稱>/
RESULTS_ROOT = os.path.join(FINAL_ROOT, "results")

# ==========================================
# ArUco Marker 設定（期末賽道 EAB06 — 依最新 Final Lab11 (1).pdf）
# ==========================================
ARUCO_ID_WALL_START = 1       # 第二段起點（牆面右側，下方擺放娃娃）
ARUCO_ID_WALL_END = 2         # 第二段終點 / 第三段後退起點（牆面左側）
ARUCO_ID_S4_BOARD = 3         # 第四段板子前方 Marker 3（對齊後再下降鑽過板子下方）
ARUCO_ID_LAND = 4             # 第四段降落區（桌子後方左右各有一個 Marker 4）
MARKER_LENGTH = 15.0          # ArUco 實際邊長 (cm)

WALL_TARGET_DIST = 95.0       # 牆面起點/終點 ArUco 3D 對齊目標距離 (cm)
S4_M3_ALIGN_DIST_CM = 105.0   # 第四段對齊板子前 Marker 3 的目標距離 (cm)
S4_LAND_TARGET_DIST = 65.0    # 第四段對準 Marker 4 降落距離 (cm，桌子與板子距 50cm)
MIN_LAND_DIST = 45.0          # 降落時離板子最小安全距離 (cm)

# 飛行高度與邊界安全保護
MIN_SAFE_TOF_CM = 35          # 防撞地板 ToF 最低高度 (cm)
MAX_SAFE_HEIGHT_CM = 260      # 防撞天花板高度上限 (cm)

# ==========================================
# Lab8 人臉辨識參數（使用 Tello 相機內參 + solvePnP，跳幀節流避免拖慢主迴圈）
# ==========================================
FACE_W_CM = 15.0
FACE_H_CM = 26.5
FACE_SCALE_FACTOR = 1.1
FACE_MIN_NEIGHBORS = 6        # 兼顧 130~180cm 偵測靈敏度與抗誤判（搭配 MIN_HITS=3）
FACE_MIN_SIZE = (45, 45)
FACE_PROC_SCALE = 0.5         # 0.5x 縮圖跑 Haar 加速 3~4 倍，再還原原圖座標算 solvePnP
FACE_EVERY_N_FRAMES = 4       # 每 4 幀做一次人臉辨識（跳過幀沿用快取，維持主迴圈 30Hz）
FACE_MIN_INTERVAL_S = 0.12    # 人臉辨識最小時間間隔 (s)
FACE_EMA_ALPHA = 0.3
FACE_MIN_HITS = 3
FACE_RANGE_CM = (25.0, 240.0)

# ==========================================
# Lab9 YOLOv7 娃娃偵測參數（整合新版 lab9_video.py 分類門檻 + 跳幀非同步推論）
# ==========================================
YOLO_IMG_SIZE = 640           # 預設 640 (~10-11 FPS CPU)；也可用 --yolo-size 448 (~15 FPS) 或 1280
YOLO_CONF_THRES = 0.38        # 共通預設信心門檻
YOLO_CONF_SNORLAX = 0.38      # Snorlax (class 0) 專用門檻（實測 F:641 半切卡比獸已達 0.51）
YOLO_CONF_GINGER = 0.42       # gingerbread man (class 1) 專用門檻（搭配超大木牆框濾除防誤報）
YOLO_IOU_THRES = 0.65         # 對齊新版 lab9_video.py (--iou 0.65)
YOLO_MAX_BOX_AREA_RATIO = 0.36  # 剔除面積 > 36% 的木牆/背景全畫面誤報框（1820 實飛誤報達 88~96%）
YOLO_MAX_BOX_W_RATIO = 0.65     # 剔除寬度 > 65% 畫面的背景誤報框
YOLO_MAX_BOX_H_RATIO = 0.70     # 剔除高度 > 70% 畫面的木板條誤報框
YOLO_MIN_BOX_AREA_RATIO = 0.003 # 保留遠距/部分入鏡真娃娃（1820 F:641 真卡比獸為 0.01）
YOLO_EVERY_N_FRAMES = 6       # 每 6 幀才送 1 幀推論（11 FPS 推論下不吃滿 CPU）
YOLO_MIN_INTERVAL_S = 0.22    # 兩次 YOLOv7 推論最小間隔 (s，最高 ~4.5 Hz)
YOLO_CPU_THREADS = 4          # 保留 CPU 執行緒給 OpenCV 主迴圈與錄影執行緒
DOLL_CONFIRM_HITS = 3         # 連續/累計同類偵測 3 次即鎖定娃娃類型
DOLL_STALE_SEC = 1.2          # 超過此秒數的推論結果不再顯示為即時框

# ==========================================
# 第一段 (10%)：看到人臉 -> 向上飛越板子 -> 降高掃描娃娃 -> Y 優先對齊 Marker 1
# ==========================================
S1_FWD_RC = 22                # 起點前進搜尋人臉速度
S1_FACE_CENTER_KP = 0.08      # 看到人臉時微幅左右對中 (px -> RC)，上限 ±10
S1_FACE_TRIGGER_CM = 135.0    # 人臉距離 <= 此值時開始向上飛越板子
S1_SEARCH_MAX_S = 12.0        # 搜尋人臉超時保護 (s)

S1_CLIMB_RC = 35              # 原 30 -> 35，快速爬升越過約 162cm 高白板
S1_BOARD_CLEAR_HEIGHT_CM = 200  # 原 170 -> 200cm（高出白板頂端 ~35-40cm 安全餘裕）
S1_CLIMB_MAX_S = 5.5          # 爬升超時保護 (s)

S1_CROSS_RC = 26              # 飛越板子上方的向前速度
S1_CROSS_MIN_S = 1.6          # 至少前進此秒數確保已起飛越過板子前緣
S1_CROSS_MAX_S = 4.2          # 飛越超時後轉入降高掃描娃娃
S1_BOARD_DIP_TOF_CM = 95      # ToF 低於此值判定正處白板正上方（1820 實飛曾降至 18cm）
S1_BOARD_CLEAR_TOF_CM = 140   # 過板後 ToF 回升超過此值代表已飛過白板後方
S1_MARKER1_CAPTURE_DIST_CM = 210.0  # 若未測到 ToF 驟降但已飛 2.8s 且看到 Marker 1 <= 此距離亦切入降高

S1_DOLL_SCAN_ALT_CM = 100     # 過板後先降至此高度（ToF），讓 Marker 1 下方娃娃清楚入鏡
S1_DOLL_SCAN_START_ALT_CM = 155  # 高度降至 <= 155cm 後才開始 YOLOv7 投票，避免高空盯木牆
S1_DOLL_SCAN_DIST_CM = 135.0  # 掃描娃娃時與 Marker 1 維持的理想距離 (cm)
S1_DOLL_SCAN_MAX_S = 10.0     # 娃娃掃描超時 (s)，超時後懸停等待或按 [o]/[p] 手動指定
S1_DOLL_SCAN_WAIT_S = 1.2     # （相容 v1）
S1_DOLL_SCAN_Y_OFFSET_CM = -16.0  # （相容 v1）
S1_SEARCH_M1_DESCEND_HEIGHT_CM = 115  # 遺失 Marker 1 時的預設目標高度 (cm)
S1_Y_PRIORITY_ERR_CM = 16.0   # 對齊 Marker 1 時若 |Y| > 16cm 先降/升對齊高度，不衝近牆以免掉框

# ==========================================
# 第二段 (30%)：牆上黑線追蹤（沿用 Lab11 v3 並提速 + 修正 215114 瓶頸）
# ==========================================
BLACK_THRESH = 63             # 現場實測二值化門檻 (設 0 切回 Otsu)
MORPH_KERNEL = 7              # 現場實測開運算核大小
ARUCO_PAD_PCT = 35            # ArUco 遮罩外擴比例 (%)

WORK_HEIGHT = 288             # 骨架追蹤縮圖高度 (960x720 -> 384x288)
MIN_BLOB_AREA_WORK = 80
LOOKAHEAD = 22
MATCH_OFFSETS = (-36, -20, -10, 0, 10, 20, 36)
MAX_SHIFT = 48
MAX_OFFSET = 95
MATCH_ERR_MAX = 26.0
FALLBACK_ANGLE_DEG = 75.0
SHARP_CORNER_LOST_FRAMES = 6

# 偏移分級門檻（避免 30px 偏移就降到龜速爬行）
CENTER_ONLY_OFFSET = 70
SLOW_OFFSET_THRESH = 36

# 提速後的強阻尼法向 PID（改善 215114 垂直下降 30 秒龜速問題，同時維持零震盪）
CRUISE_RC = 24                # 原 18 -> 24（期末計時提速）
SLOW_RC = 18                  # 原 13 -> 18（彎道/岔路流暢不卡死）
MIN_MOVE_RC = 14              # 原 11 -> 14（徹底突破 Tello 靜摩擦死區）
UP_BOOST_RC = 3               # 向上爬升重力補償
LINE_KP = 0.27                # 原 0.22 -> 0.27（避免 35px 穩態偏移時 LR 掉進死區）
LINE_KI = 0.02                # 微量積分消除長直線/下降段穩態偏移（限幅 ±4）
LINE_KD = 0.18                # 保留 v3 驗證有效的強微分阻尼
CROSS_DEADBAND = 4.0
CORRECTION_LIMIT = 14         # 原 11 -> 14
MAX_TOTAL_RC = 30             # 原 26 -> 30

# 線寬感知距離保護（加強至 -10/-13/+10 突破 Tello FB 死區，防 95cm 漂近至 49cm）
LINE_WIDTH_DEFAULT_PX = 10.0
LINE_WIDTH_NEAR_RATIO = 1.25
LINE_WIDTH_VERY_NEAR = 1.42
LINE_WIDTH_FAR_RATIO = 0.76
FB_NEAR_RC = -10
FB_VERY_NEAR_RC = -13
FB_FAR_RC = 10

# 骨架剪枝與三岔口判別（徹底剪除 25~32px 尖角實心黑三角突刺，適用 > 與 < 兩側路線）
SPUR_LENGTH = 38              # 原 24 -> 38
MIN_BORDER_SPUR = 10
MIN_FORK_ARM_LEN = 40.0       # 原 26 -> 40
BORDER_MARGIN_PX = 4
ARM_PROBE = 28
FORK_DISTANCE = 36
FORK_FRAMES = 2
FORK_TOLERANCE = 23.0         # 清晰區分 -128° / -90° / -50° 三個分支角

# Anti-Reverse Guard（阻斷直線段 180° 倒飛，同時放行 150° 尖角）
ANTI_REVERSE_DOT = -0.94      # cos(160°) = -0.94；150° 尖角 cos=-0.866 不受影響
ANTI_REVERSE_STRAIGHT_DOT = 0.70

# 兩種娃娃對應的牆面三岔口地圖（影像座標：右 0°、下 90°、左 180°、上 -90°）
# 每個三元組為 (來路, 選用出口, 不選的支線)，皆為「從岔點向外看」的角度。
FORK_ARMS_GINGERBREAD = {
    "RIGHT -> UP-LEFT": (0, -125, 180),     # 右底岔口：取左上斜線（同 Lab11）
    "PEAK -> DOWN": (30, 90, 150),          # 頂點：垂直向下
    "BASE -> LEFT": (-90, 180, 0),          # 中央底岔口：左轉
    "LEFT -> STRAIGHT": (0, 180, -50),      # 左底岔口：直走往 Marker 2
}

FORK_ARMS_SNORLAX = {
    "RIGHT -> STRAIGHT": (0, 180, -125),    # 右底岔口：直走略過右斜線
    "BASE -> UP": (0, -90, 180),            # 中央底岔口：垂直向上爬樹幹
    "PEAK -> DOWN-LEFT": (90, 150, 30),     # 頂點：轉左下斜線
    "LEFT-DIAG -> LEFT": (-50, 180, 0),     # 左底岔口：自左下斜線接底線左轉往 Marker 2
}

# 狀態確認與終點接手參數
YAW_HOLD_KP = 1.5
ALIGN_CONFIRM_FRAMES = 6      # 加快 ArUco 對齊確認 (~0.2s)
LAND_CONFIRM_FRAMES = 8
MIN_TRACK_TIME_S = 1.5
END_CAPTURE_XY_CM = 30.0
END_CONFIRM_FRAMES = 3
LOST_LINE_RECOVER_FRAMES = 50

# ==========================================
# 第三段 (10%)：自 Marker 2 後退 300cm 飛越桌子 -> 看到桌後人臉（再交由第四段右轉找 Marker 3）
# ==========================================
S3_BACKUP_MIN_HEIGHT_CM = 125   # 後退飛越桌子時的最低安全高度 (cm)
S3_BACKUP_RC = 24               # 後退速度 (距離加長至 300cm，FB = -24)
S3_MIN_BACKUP_S = 2.5           # 離開牆面至少此秒數後才受理人臉觸發
S3_FACE_CLEAR_DIST_CM = 85.0    # 看到桌後人臉並確認已越過桌子（約在桌後 100cm 走廊）
S3_POST_FACE_EXTRA_S = 0.8      # 看到人臉後若距離仍偏近，補退秒數上限
S3_MAX_BACKUP_S = 13.0          # 300cm 後退最大超時保護 (s)

# ==========================================
# 第四段 (15%)：右轉 90° -> 對齊 Marker 3 -> 下降鑽過板子下方 -> 看娃娃 -> 多 Marker 4 左右降落
# ==========================================
S4_TURN_DEG = 90.0              # 順時針右轉 90° (面對第四段 Marker 3 與板子)
S4_YAW_TOL_DEG = 5.0
S4_YAW_CONFIRM_FRAMES = 6
S4_YAW_MAX_RC = 45
S4_YAW_MIN_RC = 12

S4_M3_CONFIRM_FRAMES = 4        # 對齊板子前 Marker 3 確認幀數
S4_M3_SEARCH_FWD_RC = 12        # 右轉後尚未看到 Marker 3 時緩慢前進尋找
S4_M3_TIMEOUT_S = 6.5           # Marker 3 搜尋/對齊超時保護 (s)

S3_DESCEND_RC = 24              # 下降速度 (實際送出 UD = -S3_DESCEND_RC)
S3_LOW_TARGET_TOF_CM = 55       # 鑽過第四段板子下方的低空目標高度 (cm)
S3_DESCEND_CONFIRM_FRAMES = 5
S3_DESCEND_MAX_S = 4.5

S4_UNDER_BOARD_RC = 24          # 鑽過板子下方的前進速度
S4_UNDER_BOARD_TIME_S = 2.4     # 鑽過板子下方的前進時間 (s)
S4_LOW_HOLD_MIN_TOF = 42        # 鑽板子時高度容許下限 (cm)
S4_LOW_HOLD_MAX_TOF = 66        # 鑽板子時高度容許上限 (cm)

S4_SCAN_HEIGHT_CM = 100         # 通過板子後略微爬升至此高度辨識娃娃與 Marker 4
S4_SCAN_CREEP_RC = 10           # 尚未看到娃娃且距離 Marker 4 尚遠時緩慢推進
S4_DOLL_TIMEOUT_S = 7.0         # 辨識第四段娃娃超時保護 (s)

S4_CRUISE_HEIGHT_CM = 115       # 飛向桌子左/右 Marker 4 時的安全高度 (cm)
S4_SIDE_SHIFT_RC = 22           # 若畫面未同時看到兩個 Marker 4，先往目標側橫移切道
S4_SIDE_SHIFT_TIME_S = 1.1      # 切道時間 (s)
S4_APPROACH_FWD_RC = 18         # 尚未鎖定 Marker 4 時前進尋找速度

# ==========================================
# 迴圈與介面常數
# ==========================================
FRAME_TIMEOUT = 0.35
MAX_PROCESS_HZ = 35.0
MANUAL_CMD_HOLD_S = 0.18
DEBUG_LOG_INTERVAL = 0.35
HOVER = (0, 0, 0, 0)
