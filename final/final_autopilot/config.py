"""Final Course (EAB06) Autopilot Configuration.

All course geometry, ArUco IDs, camera calibration paths, vision thresholds,
wall-line tracking PID/pruning parameters, and 4-stage state parameters are
centralized here for quick tuning during EAB06 practice.
"""

import os

# ==========================================
# 路徑設定（完全獨立打包於 final_autopilot/ 內，不依賴外部 lab8 / lab9 / lab11）
# ==========================================
PKG_DIR = os.path.dirname(os.path.abspath(__file__))
FINAL_ROOT = os.path.dirname(PKG_DIR)
ASSETS_DIR = os.path.join(PKG_DIR, "assets")

# 相機內參：一律使用 Tello 無人機校正檔
CALIB_XML = os.path.join(ASSETS_DIR, "calibration_result.xml")

# 人臉 Haar cascade（face1.py 使用）
HAAR_CASCADE_XML = os.path.join(ASSETS_DIR, "haarcascade_frontalface_default.xml")

# YOLOv7 精簡推論模組與權重（卡比獸 Snorlax / 薑餅人 gingerbread man）
YOLO_REPO_DIR = os.path.join(PKG_DIR, "yolov7")
YOLO_WEIGHTS = os.path.join(ASSETS_DIR, "best.pt")

# 實驗輸出根目錄：final/results/YYYY-MM-DD-HHMM_<名稱>/
RESULTS_ROOT = os.path.join(FINAL_ROOT, "results")

# ==========================================
# ArUco Marker 設定（最終實測賽道 EAB06 — 綠字為實測離地高度 cm）
# ==========================================
ARUCO_ID_WALL_START = 1       # 第二段起點（牆面右側，離地 90cm；下方娃娃 floor:15 / chair:55）
ARUCO_ID_WALL_END = 2         # 第二段終點 / 第三段起點（牆面左側，離地 115cm）
ARUCO_ID_S4_BOARD = 3         # 第四段板子前方 Marker 3（離地 85cm；對齊後降 25~30cm 鑽板下）
ARUCO_ID_LAND = 4             # 第四段降落區（桌子後方左右各有一個 Marker 4，離地 90~165cm）
MARKER_LENGTH = 15.0          # ArUco 實際邊長 (cm)

# 場地各目標實測離地高度 (cm)
M1_HEIGHT_CM = 90             # Marker 1 離地高度（更正：85 -> 90cm）
M2_HEIGHT_CM = 115            # Marker 2 離地高度
S1_BOARD_TOP_HEIGHT_CM = 175  # 第一段板子離地高度
S1_DOLL_FLOOR_HEIGHT_CM = 15  # 娃娃坐地上離地高度
S1_DOLL_CHAIR_HEIGHT_CM = 55  # 娃娃坐椅子離地高度
S3_TABLE_HEIGHT_CM = 95       # 第三段桌子離地高度
S4_BOARD_HEIGHT_CM = 83       # 第四段 Marker 3 中心離地高度（實測 83cm，見 ID3-info.jpg）
S4_BOARD_BOTTOM_CM = 72       # 第四段板子 B 下緣離地高度（實測 72cm，非 85cm！）
S4_CROSSBAR_TOP_CM = 33       # 第四段板子 B 橫桿上緣離地高度（實測 33cm，洞高 39cm）
S4_M4_HEIGHT_MIN_CM = 90      # 第四段 Marker 4 最低離地高度
S4_M4_HEIGHT_MAX_CM = 165     # 第四段 Marker 4 最高離地高度

WALL_TARGET_DIST = 95.0       # 牆面起點/終點 ArUco 3D 對齊目標距離 (cm)
S4_M3_ALIGN_DIST_CM = 90.0    # 第四段對齊板子前 Marker 3 的目標距離 (cm)
S4_LAND_TARGET_DIST = 48.0    # 第四段對準 Marker 4 降落距離 (cm，桌子 2 中心 50cm、桌面 27.5~72.5cm)
S4_LAND_Z_TOL_CM = 8.0        # 第四段降落前後距離容許誤差 (±8cm -> 40~56cm 穩落桌中)
MIN_LAND_DIST = 40.0          # 降落時離板子最小安全距離 (cm，配合新目標 48cm 由 45->40)
S4_TABLE_TOF_DROP_CM = 25     # 降落前確認 ToF <= height - 25cm（確認正下方確實是桌子 2 桌面）
ARUCO_YAW_USE_DIST_CM = 130.0 # Z > 此距離時改由 IMU 維持航向，防止遠距 ArUco 平面 PnP 鏡像翻轉甩機頭
ARUCO_YAW_MAX_FLIP_DEG = 32.0 # Marker yaw_diff 超過此值視為鏡像翻轉異常，改回 IMU 保護
ARUCO_YAW_IMU_GUARD_DEG = 22.0 # 機身偏離 IMU 目標超過此角度時強制由 IMU 拉回
ARUCO_YAW_MAX_RC = 15         # 近距對齊時 ArUco Yaw 修正上限（防劇烈甩尾失鎖）

# 飛行高度與邊界安全保護
MIN_SAFE_TOF_CM = 35          # 防撞地板 ToF 最低高度 (cm)
MAX_SAFE_HEIGHT_CM = 260      # 防撞天花板高度上限 (cm)

# ==========================================
# Lab8 新版 (face1.py) A4 彩色人臉辨識參數（detectMultiScale3 + YCrCb 膚色 + solvePnP）
# ==========================================
FACE_SIZE_CM = 13.5           # 實測 EAB06 A4 人臉 Haar 內臉框實際寬度 ~13.5cm（原 17.0 高估距離 ~26%）
FACE_W_CM = 13.5              # 相容舊欄位
FACE_H_CM = 13.5              # 相容舊欄位
FACE_SCALE_FACTOR = 1.1
FACE_MIN_NEIGHBORS = 7        # face1.py 實測防誤判門檻 (7~10)
FACE_MIN_SIZE = (60, 60)      # A4 人臉最小框 (全解析度 960x720 座標)
FACE_MIN_SCORE = 1.5          # detectMultiScale3 信心分數下限
FACE_MIN_SKIN_RATIO = 0.25    # YCrCb 框內膚色像素佔比下限 (25%)
FACE_USE_CLAHE = False        # 室內背景雜亂時關閉
FACE_BOX_EMA_ALPHA = 0.55     # 縮短追蹤框平滑延遲（原 0.35）
FACE_DIST_EMA_ALPHA = 0.55    # 取消雙重平滑並加快測距響應（原 0.25 延遲近 1 秒）
FACE_MIN_HITS = 2             # detectMultiScale3 + YCrCb 雙重過濾下 2 次連續命中即零誤判且大幅降低觸發延遲
FACE_MAX_MISSED = 4
FACE_MATCH_IOU_THRESH = 0.30
FACE_PROC_SCALE = 0.5         # 0.5x 縮圖跑 Haar (~12ms)，原圖跑 YCrCb 與 solvePnP
FACE_EVERY_N_FRAMES = 2       # 每 2 幀做一次人臉辨識（12ms 耗時下主迴圈仍穩 30Hz，大幅降低逼近延遲）
FACE_MIN_INTERVAL_S = 0.06    # 人臉辨識最小時間間隔 (s)
FACE_RANGE_CM = (20.0, 350.0)

# ==========================================
# Lab9 YOLOv7 娃娃偵測參數（整合新版 lab9_video.py 分類門檻 + 跳幀非同步推論）
# ==========================================
YOLO_IMG_SIZE = 640           # 預設 640 (~10-11 FPS CPU)；也可用 --yolo-size 448 (~15 FPS) 或 1280
YOLO_CONF_THRES = 0.35        # 共通預設信心門檻
YOLO_CONF_SNORLAX = 0.33      # Snorlax (class 0) 專用門檻（2121 實景實體卡比獸達 0.35~0.69，背景雜訊僅 0.07）
YOLO_CONF_GINGER = 0.48       # gingerbread man (class 1) 專用門檻（2059/2121 實景實體薑餅人達 0.59~0.93，防膚色手掌誤報）
YOLO_IOU_THRES = 0.65         # 對齊新版 lab9_video.py (--iou 0.65)
YOLO_MAX_BOX_AREA_RATIO = 0.36  # 剔除面積 > 36% 的木牆/背景全畫面誤報框（1820 實飛誤報達 88~96%）
YOLO_MAX_BOX_W_RATIO = 0.65     # 剔除寬度 > 65% 畫面的背景誤報框
YOLO_MAX_BOX_H_RATIO = 0.70     # 剔除高度 > 70% 畫面的木板條誤報框
YOLO_MIN_BOX_AREA_RATIO = 0.003 # 保留遠距/部分入鏡真娃娃（1820 F:641 真卡比獸為 0.01）
# Stage 4 過板 / 椅前近拍專用放寬門檻（2137 實測 F:1020..1080 真卡比獸 conf=0.65~0.80 因 ar=0.37~0.49, h=0.64~0.94 被木牆門檻全砍）
YOLO_S4_MAX_BOX_AREA_RATIO = 0.68  # 保留近距佔滿椅面的真娃娃，仍擋掉 >68% 全畫面異常框
YOLO_S4_MAX_BOX_W_RATIO = 0.80     # 保留近距寬框真娃娃
YOLO_S4_MAX_BOX_H_RATIO = 0.99     # 保留近距頂到底真娃娃（如 2137 F:1020 h=0.94）
YOLO_S4_FAST_EVERY_N = 2           # S4_UNDER_BOARD 過板時無 ArUco/追線負擔，提高 YOLO 取樣率（原 6 -> 2）
YOLO_S4_FAST_INTERVAL_S = 0.10     # S4_UNDER_BOARD 過板時縮短推論間隔（原 0.22s -> 0.10s），把握中距清晰視窗
YOLO_EVERY_N_FRAMES = 6       # 每 6 幀才送 1 幀推論（11 FPS 推論下不吃滿 CPU）
YOLO_MIN_INTERVAL_S = 0.22    # 兩次 YOLOv7 推論最小間隔 (s，最高 ~4.5 Hz)
YOLO_CPU_THREADS = 4          # 保留 CPU 執行緒給 OpenCV 主迴圈與錄影執行緒
DOLL_CONFIRM_HITS = 3         # 連續/累計同類偵測 3 次即鎖定娃娃類型
DOLL_STALE_SEC = 1.2          # 超過此秒數的推論結果不再顯示為即時框

# ==========================================
# 第一段 (10%)：看到人臉 -> 爬升至 210cm 安全飛越 175cm 板子 -> 降高掃描娃娃(floor 15 / chair 55) -> 對齊 90cm Marker 1
# ==========================================
S1_FWD_RC = 22                # 起點前進搜尋人臉速度
S1_FACE_CENTER_KP = 0.08      # 看到人臉時左右對中 (px -> RC)
S1_FACE_LR_MAX = 18           # 橫向對中上限（原 ±10 低於 Tello 死區，提升至 ±18 才能拉回偏邊人臉）
S1_FACE_LR_MIN = 13           # 當 |px_err| > 55px 時最小起跳速度，突破 Tello 橫移死區
S1_FACE_LR_DEADBAND_PX = 55   # 人臉水平偏移小於此值不強制補最小起跳
S1_FACE_EDGE_SLOW_PX = 180    # 人臉偏離中心超過此值時，前進減速至 12 避免滑出側邊框
S1_FACE_TRIGGER_CM = 140.0    # 人臉距離 <= 此值時開始向上飛越板子（搭配 13.5cm 校準約為實距 125~140cm）
S1_FACE_TOP_CROP_Y_PX = 38    # 防切頭保護：白板高處人臉框頂緣 <= 38px 且距離 <= 185cm 時立即觸發爬升
S1_FACE_TOP_CROP_MAX_DIST_CM = 185.0
S1_SEARCH_MAX_S = 12.0        # 搜尋人臉超時保護 (s)

S1_CLIMB_RC = 35              # 快速爬升越過 175cm 板子
S1_BOARD_CLEAR_HEIGHT_CM = 210  # 實測板子高 175cm + 升 60cm 概念 -> 目標 210cm（高出板頂 ~35cm）
S1_CLIMB_MAX_S = 5.5          # 爬升超時保護 (s)

S1_CROSS_RC = 28              # 飛越板子上方的向前速度（v7 由 26->28，約 36cm/s）
S1_CROSS_MIN_S = 3.2          # 至少前進此秒數確保已真正越過 123~140cm 遠的白板（1843 實測 1.6s 僅飛 ~50cm！）
S1_CROSS_DIP_MIN_S = 1.5      # 過板前 1.5s 內忽略 ToF 驟降雜訊（防 1843 F:432 t=0.6s 誤觸發）
S1_CROSS_DIP_CONFIRM_FRAMES = 2  # 需連續 2 幀 ToF < S1_BOARD_DIP_TOF_CM 才視為正處白板上方
S1_CROSS_POST_CLEAR_S = 0.7   # ToF 回升後額外再前飛 0.7s (~25cm)，確保機尾完全離開白板後緣再下降
S1_CROSS_MAX_S = 8.0          # 飛越板子超時保護 (s，逾時改為懸停、不可直接下降撞板頂！)
S1_BOARD_DIP_TOF_CM = 70      # 210cm 飛越 175cm 白板時 ToF 約 25~55cm（v7 由 95->70 避免 89cm 雜訊誤觸發）
S1_BOARD_CLEAR_TOF_CM = 145   # 過板後 ToF 回升超過此值代表已飛過白板後方
S1_MARKER1_CAPTURE_DIST_CM = 225.0
S1_DESCEND_BARO_DIFF_CM = 50  # 下降掃描時若 height - tof >= 50cm（ToF 誤掃板頂 29cm），改用氣壓計高度 height_cm

# 掃描娃娃高度：Z=145cm 時垂直視野約 ±56cm；Alt=68cm 可同時框進 90cm Marker 1、55cm 椅上娃娃與 15cm 地上娃娃！
S1_DOLL_SCAN_ALT_CM = 68      # 首選掃描高度 (ToF)，同時覆蓋 chair:55、Marker1:90 與 floor:15
S1_DOLL_SCAN_LOW_ALT_CM = 50  # 若在 68cm 掃描 2.2s 未見娃娃（可能坐地上 15cm），自動再降至 50cm 掃描
S1_DOLL_SCAN_START_ALT_CM = 135  # 高度降至 <= 135cm 後才開始 YOLOv7 投票，避免高空盯木牆
S1_DOLL_SCAN_DIST_CM = 145.0  # 掃描娃娃時與 Marker 1 維持的理想距離 (cm，讓 ±56cm 視野涵蓋地上娃娃)
S1_DOLL_SCAN_ACTIVE_TIMEOUT_S = 11.0  # v7: 真正降到 <=135cm 開始 YOLO 掃描後才倒數 11s（避免 1843 在 200cm 高空就超時鎖死！）
S1_DOLL_SCAN_MAX_S = 22.0     # 娃娃掃描含下降階段之總安全超時 (s)，超時後懸停等待或按 [o]/[p] 手動指定
S1_DOLL_SCAN_WAIT_S = 1.2     # （相容 v1）
S1_DOLL_SCAN_Y_OFFSET_CM = -16.0  # （相容 v1）
S1_SEARCH_M1_DESCEND_HEIGHT_CM = 90  # Marker 1 實測離地 90cm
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
MAX_OFFSET = 125              # v7: 95->125 擴大中心偏移容許半徑，避免黑線在畫面上下緣就丟失鎖定 (1843 F:3409/3601)
MATCH_ERR_MAX = 26.0
FALLBACK_ANGLE_DEG = 75.0
SHARP_CORNER_LOST_FRAMES = 6

# 偏移分級門檻（避免 30px 偏移就降到龜速爬行）
CENTER_ONLY_OFFSET = 70
SLOW_OFFSET_THRESH = 36

# v8 單向不倒退追線與防死區/高空頂棚脫困參數（根據 2026-12-18-2202_final_v7 實飛分析）
V8_CENTER_ONLY_OFFSET = 100   # 70->100：避免在 72~94px 偏移時過早停步進 CENTER 卡死 (2202 F:1720/2720)
V8_CORRECTION_LIMIT = 18      # 14->18：強化大偏移法向拉回力道，解決 Seg7 漂移拉不回問題
V8_CROSS_MIN_RC = 14          # 單軸法向死區補償下限：|Cross|>=18px 且 PID 同向時至少送 ±14，突破 Tello 單軸死區
V8_CENTER_STEER_MAX = 18.0    # CENTER 模式最大修正速度（原 13.0 對下降軸太弱，F:2720 UD=-13 卡住 4s）
V8_CENTER_STEER_MIN = 15.0    # CENTER 模式最小修正速度（原 10.0）
V8_CEILING_ALT_CM = 198       # Tello 實測高度上限約 ToF 207~212cm；達 >=198cm 仍想爬斜線時改強制橫移脫困
V8_CEILING_LATERAL_RC = 16    # 觸頂棚時維持橫向推進速度（讓 Seg5 順滑切進 PEAK->DOWN 絕不卡死 20s）
V8_S1_BOARD_CLEAR_HEIGHT_CM = 202  # 210->202cm（仍高出 175cm 板頂 27cm，免在 207cm 頂棚乾等 5.5s 超時）
V8_S4_M3_TIMEOUT_S = 8.5      # M3 搜尋超時略放寬，配合看到 ID4 主動後退尋回板前 M3
V8_S4_M3_BACKOFF_RC = -14     # 搜尋 M3 時若已看到後方 ID4，代表過近/過右看穿板子 B，改溫和後退拉寬視野
V8_S4_DESCEND_MIN_RC = 15     # 2159 F:770..820 UD=-13 在 ToF=64cm 拖 2s，提至 15 俐落落入 [46..58] 洞口窗

# v9 防追線早跳賽段護欄 + 板子 B 洞口精準對中（根據 2026-12-21-1820 & 1834 實飛分析）
V9_SEG_CONFIRM_HITS = 5       # 切入下一賽段需連續 5 幀 (~0.2s) 雙切線直線確認（原 v8 僅 2 幀，1834 F:879/1215 早跳）
V9_SEG_STRAIGHT_DOT = 0.85    # 當前切線與前瞻 12px 切線夾角餘弦下限（拒絕 Marker 1 90° 轉角 -135° 偽斜線！）
V9_S4_M3_X_TOL_CM = 6.5       # 收嚴 M3 水平對齊容差 12->6.5cm（1834 F:2226 放行 X=-10,Yaw=+6 導致鑽洞擦撞右柱停機）
V9_S4_M3_Z_TOL_CM = 15.0      # 收嚴 M3 距離容差 18->15cm (75..105cm)
V9_S4_M3_YAW_TOL_DEG = 6.0    # 收嚴 M3 航向容差 10->6°（避免歪頭鑽洞偏撞側柱）
V9_S4_M3_CONFIRM_FRAMES = 5   # M3 對齊確認幀數 4->5

# v10 人臉靈敏度 + Stage 3 過桌降高掃臉 + 全四段安全提速（根據 2026-12-21-1834_final_v8 分析）
V10_FACE_PROC_SCALE = 0.65    # 0.50->0.65（1834 實測提早 54 幀於 168cm 穩定鎖臉，且 Stage 3 維持 0 誤報）
V10_FACE_MIN_NEIGHBORS = 5    # 7->5（仍具 score>=1.5 + YCrCb 膚色 + 連續命中雙重防誤判）
V10_S3_POST_TABLE_FACE_ALT_CM = 100  # 飛越 95cm 桌後緣 0.35s 後主動降至 100cm，讓桌緣 A4 人臉進入畫面正中央！
V10_S3_FACE_SCAN_ALT_CM = 95         # 抵 M2=395cm 若尚未看到臉，懸停微降至 95cm 掃臉
V10_S3_FACE_MIN_SKIN = 0.42          # Stage 3 桌緣人臉膚色門檻（0.58->0.42，相容深鏡框/光影 A4 照且 1834 實測 0 誤報）
V10_S3_FACE_MIN_HITS = 2             # Stage 3 連續命中 2 次即確認人臉
V10_S3_FACE_CENTER_X_MIN = 0.22      # 中央區域左界 (22%)
V10_S3_FACE_CENTER_X_MAX = 0.78      # 中央區域右界 (78%)
V10_S3_FACE_WAIT_MAX_S = 2.5         # 抵 M2=395cm 後最多懸停掃臉 2.5s，看到臉立即右轉，逾時安全備援轉向

V10_S1_FWD_RC = 30            # Stage 1 前進尋臉加速 (22->30)
V10_S1_CLIMB_RC = 45          # Stage 1 快速爬升越板 (35->45)
V10_S1_CROSS_RC = 34          # Stage 1 高空飛越板子加速 (28->34)
V10_S1_CROSS_MIN_S = 2.6      # 配合加速縮短最小過板秒數 (3.2->2.6s)
V10_S1_CROSS_POST_CLEAR_S = 0.55  # 過板回升後安全緩衝 (0.7->0.55s)
V10_S1_DESCEND_RC = 34        # Stage 1 過板後快速降高掃娃娃 (26->34)
V10_ALIGN_CONFIRM_FRAMES = 4  # M1 / M2 3D 對齊確認幀數 (6->4)

V10_CRUISE_RC = 29            # Stage 2 追線直線巡航提速 (24->29)
V10_SLOW_RC = 21              # Stage 2 彎道/岔路提速 (18->21)
V10_MIN_MOVE_RC = 15          # Stage 2 最小移動速度 (14->15)
V10_MAX_TOTAL_RC = 35         # Stage 2 總合速度上限 (30->35)
V10_SEG_DWELL_SCALE = 0.80    # 配合追線提速將賽段最小停留秒數與幀數等比縮為 0.80x，兼顧防早跳與快彎流暢度

V10_S3_BACKUP_RC = 32         # Stage 3 後退 400cm 提速 (26->32)
V10_S3_M2_REACH_CONFIRM_FRAMES = 2  # M2 >= 395cm 確認幀數 (3->2)

V10_S4_YAW_MAX_RC = 55        # Stage 4 右轉 90° 提速 (45->55)
V10_S4_YAW_CONFIRM_FRAMES = 4 # 轉向確認幀數 (6->4)
V10_S4_DESCEND_RC = 32        # Stage 4 降入板洞口提速 (24->32)
V10_S4_DESCEND_MIN_RC = 16    # 降入洞口最小速度 (15->16)
V10_S4_DESCEND_CONFIRM_FRAMES = 3  # ToF 洞口窗確認幀數 (5->3)
V10_S4_VANTAGE_CLIMB_RC = 42  # 過板後快速垂直爬升看雙 M4 (32->42)
V10_S4_APPROACH_NEAR_MAX = 16 # <=110cm 近距前進上限 (14->16)
V10_S4_APPROACH_SLOW_MAX = 11 # <=80cm 極近距前進上限 (10->11，保留防切框安全)
V10_LAND_CONFIRM_FRAMES = 5   # 桌中對齊降落確認幀數 (8->5)

# v11 氣壓偏置自校正 + Stage 2 解除 0.95*chord 隱藏限速 & 消除銳角 UNKNOWN FORK 卡頓 + Stage 3 零過衝平順煞停（根據 2026-12-21-1937_final_v10 全程分析）
V11_BARO_OFFSET_MIN_CM = -25.0   # 氣壓高度偏置 (ToF - H) 合理下限
V11_BARO_OFFSET_MAX_CM = 80.0    # 氣壓高度偏置 (ToF - H) 合理上限（1937 實測 +47~+56cm）
V11_BARO_OBS_REJECT_CM = 18.0    # ToF 突降超過當前估計偏置 18cm 時視為飛越障礙物（不更新偏置）

V11_S1_DESCEND_RC = 42           # 過板後快速降高掃娃娃 (34->42)
V11_S1_DOLL_SCAN_START_ALT_CM = 150  # 135->150cm 提早 15cm 啟動 Stage 1 娃娃 YOLO 投票

V11_CRUISE_RC = 28               # 解除 0.95*22=21 隱藏限速後的實戰高速巡航（實際比 v10 的 21 快 +33%！）
V11_SLOW_RC = 20                 # 彎道/岔路實際執行速度（原被 0.95*11 卡死在 15）
V11_MIN_MOVE_RC = 15             # 最小移動速度
V11_MAX_TOTAL_RC = 35            # 總合速度上限
V11_SEG_DWELL_SCALE = 0.68       # 配合實速 +33% 將賽段最小停留門檻縮至 0.68x（仍穩擋 1834 轉角與尖角早跳）
V11_UNKNOWN_FORK_BYPASS_FRAMES = 6   # 假岔口停頓繞行幀數 (12->6) + 單幀閃爍改衰減不歸零

V11_S3_BACKUP_FAST_RC = 34       # Stage 3 M2<340cm 快速後退飛越桌子
V11_S3_BACKUP_SLOW_RC = 20       # Stage 3 M2>=340cm 分段減速，消除 1937 滑過 395->423cm 28cm 過衝！
V11_S3_DECEL_DIST_CM = 340.0     # 開始分段減速的 Marker 2 距離 (cm)
V11_S3_STOP_DIST_CM = 388.0      # 提前 7cm 煞停使慣性剛好落於 ~395~400cm 正對 Marker 3！
V11_S3_HOLD_ALT_CM = 132         # 過桌前/過桌中以校正後氣壓穩守 132cm（不再因氣壓偏低衝到 173cm）
V11_S3_POST_TBL_DESC_MAX_RC = 28 # 過桌後加速降至 100cm 掃桌緣人臉 (22->28)

V11_S4_YAW_MAX_RC = 60           # Stage 4 右轉 90° 最大角速度 (55->60)
V11_S4_YAW_MIN_RC = 16           # 提高尾段轉向最小速度 (12->16，消除最後 10° 拖 1.0s)
V11_S4_DESCEND_RC = 38           # 降入板洞口最大速度 (32->38)
V11_S4_DESCEND_MIN_RC = 18       # 降入洞口尾段最小速度 (16->18，消除最後 13cm 拖 1.5s)
V11_S4_VANTAGE_HEIGHT_CM = 140   # 過板後快速爬升看雙 M4 目標高度 (145->140cm，配合氣壓校正絕不衝到 183cm)
V11_S4_VANTAGE_CLIMB_RC = 48     # 過板後快速爬升速度 (42->48)
V11_S4_APPROACH_NEAR_MAX = 18    # <=110cm 近距前進上限 (16->18)
V11_S4_APPROACH_SLOW_MAX = 12    # <=80cm 極近距前進上限 (11->12)

# v12 追線防過衝預判煞車 + 斜線限速 + 亂序假岔口過濾（根據 2026-12-21-2010_final_v11 分析；保留 v11 極佳的 S1/S3/S4）
V12_CRUISE_RC = 26               # 水平/垂直長直線穩定高速（28->26，消除高速慣性衝過頭）
V12_DIAG_CRUISE_RC = 22          # 斜線 (UP-LEFT / DOWN-LEFT) 專用巡航上限（抑制雙軸耦合與撞頂棚衝出）
V12_SLOW_RC = 17                 # 彎道/岔口進彎減速（20->17，貼線過彎零衝出）
V12_CORNER_MIN_RC = 15           # 緊鄰岔口/銳角 (<=36px) 煞停過彎速度
V12_MIN_MOVE_RC = 14             # 最小移動速度
V12_MAX_TOTAL_RC = 30            # 總合輸出上限（35->30，根除 2010 F:1095 UD=+35 衝頂棚失線！）
V12_CORRECTION_LIMIT = 15        # 法向 PID 上限（18->15，消除過修擺盪）
V12_BRAKE_LOOKAHEAD_PX = 115     # 預判轉角/岔口前瞻距離 (~0.9s 提前線性減速，原僅 36~66px 來不及煞車)
V12_BRAKE_NEAR_PX = 58           # 距轉角/岔口 <=58px 降至 slow_rc，<=36px 降至 corner_min_rc
V12_SEG_DWELL_SCALE = 0.72       # 配合 V12 穩健配速調整賽段最小停留倍率 (0.72x)

# v13 銳角 `<` 折返防陷阱護欄（根據 2026-12-21-2033_final_v12 卡比獸 S5_RIGHT 誤跳 S6/S7 分析）
V13_PROGRESS_MIN_RC = 13         # 計入實質前進步數的最小主軸 RC（排除在死區 LR=+10 原地抖動就耗完停留門檻）
V13_RIGHT_MIN_PROG_FRAMES = 24   # S4_RIGHT / S5_RIGHT 必須累計 >=24 幀 (~1.0s) 實質右飛 (LR>=+13) 才解鎖下一段！
V13_RIGHT_MIN_SEC = 1.6          # S4_RIGHT / S5_RIGHT 最小停留秒數下限（確保完全離開 `<` 尖角）
V13_ADV_MIN_REMAINING_PX = 36    # 無岔口直線切段需剩餘軌跡 >=36px 且 +24px 遠切線共線，徹底拒絕 18px `<` 膠帶突刺
V13_SEG7_MAX_ALT_CM = 175.0      # Seg7 (底線 S7_LEFT_END) 無真岔口時僅於高度 <175cm 才解鎖，絕不在 195cm `<` 尖角誤跳 Seg7！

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

# 線寬感知距離保護（v7 收嚴至 1.30/1.50 並開放 TRACE SLOW 與 LOST 自動退離，徹底根除 1843 一路貼牆到 Z=37cm！）
LINE_WIDTH_DEFAULT_PX = 10.0
LINE_WIDTH_MIN_REF_PX = 9.5   # 參考線寬下限，防對齊稍遠時 ref=8.0px 導致轉角 10px 誤判過近
LINE_WIDTH_NEAR_RATIO = 1.30  # v7: 1.55->1.30（離牆 <73cm 即溫和微退，防止越飛越貼牆）
LINE_WIDTH_VERY_NEAR = 1.50   # v7: 1.85->1.50（離牆 <63cm 立即拉開距離）
LINE_WIDTH_LOST_BACK_RATIO = 1.32  # v7: 若在貼牆狀態下 LOST RECOVER，自動附加 FB=-10 拉開視野
LINE_WIDTH_FAR_RATIO = 0.72
FB_NEAR_RC = -8
FB_VERY_NEAR_RC = -12
FB_FAR_RC = 8

# 骨架剪枝與三岔口判別（徹底剪除 25~44px 尖角實心黑三角突刺，適用 > 與 < 兩側路線）
SPUR_LENGTH = 44              # v7: 38->44，剪除貼牆加粗後的 > / < 尖角毛刺
MIN_BORDER_SPUR = 10
MIN_FORK_ARM_LEN = 40.0       # 原 26 -> 40
BORDER_MARGIN_PX = 4
ARM_PROBE = 28
FORK_DISTANCE = 36
FORK_FRAMES = 2
FORK_TOLERANCE = 23.0         # 清晰區分 -128° / -90° / -50° 三個分支角
UNKNOWN_FORK_BYPASS_FRAMES = 12  # v7: 假岔口/尖角毛刺停頓超過 12 幀 (~0.4s) 即依有序線段角帶直接切往合法出射臂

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
# 第三段 (10%)：自 Marker 2 (115cm) 後退 300cm 飛越桌子 (95cm) -> 再退 100cm 至第四段板前中心線 -> 迎對 Marker 3
# ==========================================
S3_BACKUP_MIN_HEIGHT_CM = 125   # 飛越 95cm 桌子時維持 125~130cm（高出桌面 ~30cm）
S3_BACKUP_RC = 26               # 後退速度 (v5 由 24 提至 26，加快 300+100cm 長距後退)
S3_MIN_BACKUP_S = 6.5           # 離開牆面至少此秒數後才檢視人臉（防止尚未過桌誤觸發）
S3_TABLE_DIP_TOF_CM = 75        # 飛越 95cm 桌子時 ToF 驟降至 ~31~45cm (<75cm 判定已抵桌上方)
S3_TABLE_CLEAR_TOF_CM = 105     # 離開桌後緣 ToF 回升 >=105cm 判定已飛過桌子
S3_TABLE_FALLBACK_S = 9.2       # 若未觸發 ToF 落差，至少後退此秒數才視為已越過桌子
S3_POST_TABLE_MIN_S = 3.0       # 越過桌後緣後至少再退 3.0s (~85cm) 才允許中央人臉觸發右轉
S3_POST_TABLE_AUTO_S = 3.8      # 越過桌後緣後若未見合法臉，滿 3.8s (~105cm) 自動右轉對準 ID3 板中心
S3_FACE_CLEAR_DIST_CM = 95.0    # 看到桌後人臉距離門檻 (cm)
S3_FACE_MIN_SKIN = 0.58         # Stage 3 高膚色純度門檻（實場 A4 人臉 71~99%，徹底拒絕 2202 46% 褲椅誤報）
S3_FACE_MIN_HITS = 3            # Stage 3 要求連續命中 3 次以上（防偶發誤報）
S3_FACE_CENTER_X_MIN = 0.28     # Stage 3 只採信畫面中央區人臉 (cx >= 28% 寬)，拒絕左側場邊路人誤報 (cx=22%)
S3_FACE_CENTER_X_MAX = 0.75     # Stage 3 只採信畫面中央區人臉 (cx <= 75% 寬)
S3_POST_FACE_EXTRA_S = 1.0      # 看到合法臉後若距離仍偏近，補退秒數上限
S3_MAX_BACKUP_S = 16.0          # 300+100cm 後退總超時保護 (s，原 13.0 -> 16.0)
S3_TARGET_WALL_DIST_CM = 395.0  # Marker 2 測距離牆 ~400cm（牆到桌後緣 300cm + 桌後到 Marker 3 中心線 100cm）
S3_M2_REACH_CONFIRM_FRAMES = 3  # Marker 2 離牆達標連續確認幀數
S3_M2_LOST_HOVER_FRAMES = 12    # 第三段看不到 Marker 2 超過此幀數即先懸停等待，不繼續盲退
S3_M2_NEAR_FINISH_DIST_CM = 365.0  # Marker 2 達此距離且過桌後若淡出，允許依中央人臉或補退完成對齊
S3_FACE_M2_MIN_DIST_CM = 370.0  # 看到合法中央人臉時，若 Marker 2 仍可見則至少需退到 >=370cm 才右轉
S3_POST_FACE_ALT_CM = 88        # 第三段完成後對齊高度（對準離地 83cm 的 Marker 3）

# ==========================================
# 第四段 (15%)：右轉 90° -> 對齊 83cm Marker 3 -> 降至洞口中央 ToF 53cm (46~60cm) -> SDK move_forward 徹底鑽過板下 -> 辨識娃娃 -> 快速上升至 145cm 一次看雙 Marker 4 -> 純左右橫移對齊桌中降落
# ==========================================
S4_TURN_DEG = 90.0              # 順時針右轉 90° (面對 83cm Marker 3 與板子 B)
S4_YAW_TOL_DEG = 5.0
S4_YAW_CONFIRM_FRAMES = 6
S4_YAW_MAX_RC = 45
S4_YAW_MIN_RC = 12

S4_M3_CONFIRM_FRAMES = 4        # 對齊板子前 Marker 3 確認幀數
S4_M3_SEARCH_FWD_RC = 12        # 右轉後尚未看到 Marker 3 時緩慢前進尋找
S4_M3_TIMEOUT_S = 6.5           # Marker 3 搜尋/對齊超時保護 (s，逾時改懸停不盲降穿板)

S3_DESCEND_RC = 24              # 下降速度 (實際送出 UD = -S3_DESCEND_RC)
S3_LOW_TARGET_TOF_CM = 53       # 板子 B 洞口為 33~72cm，目標瞄準正中央 53cm（由 56->53）
S3_DESCEND_CONFIRM_FRAMES = 5
S3_DESCEND_MAX_S = 6.0          # 下降超時改懸停等待，ToF 不在 46~60cm 內絕不前進穿洞

S4_UNDER_BOARD_RC = 26          # （相容舊版 v5 計時前進）
S4_UNDER_BOARD_TIME_S = 4.4     # （相容舊版 v5 計時前進）
S4_UNDER_BOARD_EXTRA_CM = 45.0  # v6 SDK 定距穿板：move_forward(int(對齊時 Marker 3 距離 + 45))
S4_UNDER_BOARD_MIN_MOVE_CM = 110  # 穿板定距下限 (cm)
S4_UNDER_BOARD_MAX_MOVE_CM = 190  # 穿板定距上限 (cm，避免衝過頭撞娃娃椅)
S4_LOW_HOLD_MIN_TOF = 46        # 穿洞前安全 ToF 下限 (cm，距 33cm 橫桿留 13cm)
S4_LOW_HOLD_MAX_TOF = 58        # 穿洞前安全 ToF 上限 (cm，距 72cm 板底留 14cm，v7 由 60->58 更貼近 53cm 正中央)

S4_SCAN_HEIGHT_CM = 72          # 通過板子後先於 72cm 穩定懸停辨識椅上娃娃（2205/2209 實測 2.3~2.9s 即鎖定）
S4_SCAN_CREEP_RC = 0            # 2137 實測過板後已非常靠近娃娃椅，懸停辨識絕不再往前推（原 8 改 0 防過近切框/撞椅）
S4_DOLL_TIMEOUT_S = 7.5         # 辨識第四段娃娃超時保護 (s)

S4_VANTAGE_HEIGHT_CM = 145      # 鎖定娃娃後快速垂直上升至此高度，一次同時看清楚左右兩個 Marker 4（見 racetrack-id4.mp4）
S4_VANTAGE_CLIMB_RC = 32        # 快速垂直上升速度 (UD=+32, LR=0, FB=0, 嚴鎖 stage4_yaw 零轉向)
S4_VANTAGE_MIN_BOTH_ALT_CM = 115  # 上升達此高度以上且同時看到 2 個 Marker 4 即直接鎖定目標側
S4_VANTAGE_SCAN_HOLD_S = 2.0    # 抵達 145cm 後最多停留掃描雙 ID4 的秒數；超時才啟動純左右橫移切道
S4_VANTAGE_MAX_S = 5.5          # 快速上升掃描雙 ID4 總超時保護 (s)

S4_CRUISE_HEIGHT_CM = 135       # 對齊 Marker 4 巡航高度（Marker 4 範圍 90~165cm，135cm 兼顧安全飛越 95cm 桌子）
S4_SIDE_SHIFT_RC = 22           # 若 145cm 仍未同時看到兩個 Marker 4，純左右橫移切道（嚴禁轉向）
S4_SIDE_SHIFT_TIME_S = 1.1      # 切道時間 (s，期間若看到 2 個 ID4 立刻中止盲移鎖定目標)
S4_APPROACH_FWD_RC = 12         # 尚未看過近距 Marker 4 時溫和前進尋找速度
S4_APPROACH_SEEK_MAX_FRAMES = 75  # 切道後找不到 Marker 4 時最多溫和前探幀數 (~2.5s，原 120)
S4_Y_PID_MIN_RC = 14            # v7: 提高垂直最小起跳速度 (12->14)，徹底解決 1843 F:4920..4957 UD=-12 卡在 H=160 降不下來的死區問題
S4_APPROACH_NEAR_DIST_CM = 110.0  # v7: 距離 <= 110cm 時限制前進速度 <= 14，避免高速衝近導致 M4 切框
S4_APPROACH_SLOW_DIST_CM = 80.0   # v7: 距離 <= 80cm 時限制前進速度 <= 10，防煞車抬頭讓 M4 掉出底框
S4_APPROACH_XY_GATE_X_CM = 12.0   # v7: 水平偏移 > 12cm 時近距暫停前進先拉正
S4_APPROACH_XY_GATE_Y_CM = 10.0   # v7: 垂直偏移 > 10cm 時近距暫停前進先拉正（防 1843 F:4958 切底框！）
S4_LOST_NO_FWD_DIST_CM = 115.0    # v7 關鍵安全：曾於 <=115cm 看到 M4 後若失鎖，嚴禁 FB>0 往前盲衝撞板！
S4_LOST_BACKOFF_DIST_CM = 85.0    # v7 關鍵安全：曾於 <=85cm 失鎖 M4，主動微退 FB=-12 並沿 last_y/x 尋回（最多 25 幀，之後懸停）

# ==========================================
# 迴圈與介面常數
# ==========================================
FRAME_TIMEOUT = 0.35
MAX_PROCESS_HZ = 35.0
MANUAL_CMD_HOLD_S = 0.18
DEBUG_LOG_INTERVAL = 0.35
HOVER = (0, 0, 0, 0)
