# Final v1 基準建置與 Lab11 v3 (`215114`) 實飛瓶頸除錯報告 (`fix.md`)

- **實驗資料夾**：`results/2026-12-17-0059_final_v1_offline_replay`
- **建立時間**：`2026-12-17 00:59:24`（依第一個輸出檔產生時間 `YYYY-MM-DD-HHMM` 命名）
- **分析來源**：`lab11/debug_logs/run_lab11_v3_20261215_215114.{mp4, csv, _terminal.log}`（完整通關，總計 2,639 幀，State 2 耗時 73.5s）與 `run_lab11_v3_20261215_213758.mp4`
- **對應離線驗證輸出**：
  - 影片：`run_final_v1_offline_replay_20261217_005924.mp4`
  - 遙測：`run_final_v1_offline_replay_20261217_005924.csv`
  - 終端：`run_final_v1_offline_replay_20261217_005924_terminal.log`
- **新建程式目錄**：`final_autopilot/`（位於根目錄，完全不與 `lab8/`、`lab9/`、`lab11/` 衝突）

---

## 一、Lab11 v3 (`run_lab11_v3_20261215_215114`) 實飛瓶頸與問題總覽

雖然 `lab11_3_rec.py` 在 `215114` 穩定飛完全程並自動降落，但 **State 2 耗時達 73.5 秒**（期末考計時排名佔 35 分！），透過逐幀遙測與實拍影像分析發現五大瓶頸：

| # | 問題現象 | 發生時段 / 幀號 | 量化影響與根因 |
|---|---|---|---|
| **1** | **垂直下降段龜速爬行 30 秒** | `F:1268..2143` (`T=47.6s..77.6s`，共 876 幀) | 僅下降 104 cm（`ToF:240 -> 136cm`）卻耗時 **30 秒（平均 3.2 cm/s）**！主因 `LINE_KP=0.22` 與 `CORRECTION_LIMIT=11` 使橫向誤差停在 `-35..-59px`，`LR=+4..+7` 掉入 Tello 橫移靜摩擦死區拉不回中線，進而持續觸發 `offset > SLOW_OFFSET_THRESH (28px)` 將下降速度鎖死在 `UD=-11` |
| **2** | **右折尖角 `>` 仍卡死停頓 2.5 秒並閃現假岔口** | `F:923..997` (`T=35.7s..38.2s`) | 實拍 `F:924, F:955, F:983` 顯示 25° 銳角黑三角突刺達 25~32 px，超過 `SPUR_LENGTH=24`，反覆觸發 `UNKNOWN FORK - HOVER` 60+ 幀，且在 `F:943, F:983` 兩度誤閃 `CHECK RIGHT -> UP-LEFT 1/2` |
| **3** | **線寬距離保護力度不足，離牆由 95cm 漂近至 49cm** | `F:1650..2401` (`T=60.8s..86.6s`) | `FB=-6 / -8` 仍落在 Tello 前後靜摩擦死區（~8–9），導致線寬從 `10.0px` 暴增至 `16.2px`，抵達終點 ID 4 時距離僅剩 **`49.1 cm`**（逼近危險距離並引發問題 #4） |
| **4** | **近牆導致木櫃垂直細縫進入 Mask，形成偽 4-way 十字路口** | `F:2311` (`T=83.3s`) | 實拍 `F:2311` 左側可見寬約 3–4px 的櫃門垂直黑縫因近牆而穿過 `MORPH_OPEN(7x7)`，與水平黑線交會成偽 4-arm 十字路口（`Tracks=7, blocked=7`） |
| **5** | **斜線爬升初期偏離達 65px 進 `CENTER`** | `F:479..644` (`T=20.6s..26.2s`) | 過 `RIGHT -> UP-LEFT` 後水平慣性使偏移達 `65.2px` 短暫停頓拉回（5 秒內多為 `TRACE SLOW`） |

---

## 二、Final v1 針對性修正與四階段整合設計 (`final_autopilot/`)

### 1. Stage 2 牆上追線提速與結構性根治（`wall_follower.py` + `config.py`）
- **提速與消除垂直下降 30 秒死區**：
  - `CRUISE_RC`: `18 → 24`、`SLOW_RC`: `13 → 18`、`MIN_MOVE_RC`: `11 → 14`、`MAX_TOTAL_RC`: `26 → 30`
  - `SLOW_OFFSET_THRESH`: `28 → 36 px`、`CENTER_ONLY_OFFSET`: `65 → 70 px`
  - `LINE_KP`: `0.22 → 0.27`、`LINE_KI`: `0.0 → 0.02`（限幅 ±4 消除穩態靜差）、維持強阻尼 `LINE_KD = 0.18`、`CORRECTION_LIMIT`: `11 → 14`
- **根除銳角突刺（適用薑餅人 `>` 與卡比獸 `<` 雙側）**：
  - `SPUR_LENGTH`: `24 → 38 px`、`MIN_FORK_ARM_LEN`: `26 → 40 px`、`FORK_TOLERANCE`: `24° → 23°`
- **線寬比木縫濾除（Thin-Seam Filter）**：
  - 於 `skeleton_edges()` 以 `distanceTransform` 計算各線段中段寬度，若遠細於膠帶主線（`< 0.42 × ref_half_w` 且 `ref_half_w >= 4.2`），於建圖前直接剔除，杜絕櫃門細縫製造偽十字路口。
- **Anti-Reverse Guard（防直線 180° 倒飛）**：
  - 於 `match_path()` 拒絕局部平直段上的 180° 反向軌跡（`dot < -0.94`，不誤擋 150° 銳角 `cos(150°)=-0.866`），且在 `UNKNOWN FORK` / `LINE END` 期間不覆寫 `self.previous` 與 `last_tangent`。
- **加強線寬距離保護**：
  - `FB_NEAR_RC`: `-6 → -10`、`FB_VERY_NEAR_RC`: `-8 → -13`、`FB_FAR_RC`: `+6 → +10`，確實突破 Tello FB 死區維持約 95cm 牆距。
- **卡比獸 / 薑餅人雙路線三岔口表**：
  - **薑餅人 (`gingerbread`)**：`RIGHT->UP-LEFT (0,-125,180)` → `PEAK->DOWN (30,90,150)` → `BASE->LEFT (-90,180,0)` → `LEFT->STRAIGHT (0,180,-50)`
  - **卡比獸 (`snorlax`)**：`RIGHT->STRAIGHT (0,180,-125)` → `BASE->UP (0,-90,180)` → `PEAK->DOWN-LEFT (90,150,30)` → `LEFT-DIAG->LEFT (-50,180,0)`

### 2. 四階段完整整合（`final_v1_rec.py`）
- **統一相機內參**：全程載入 `lab11/calibration_result.xml`。
- **Stage 1（10%）**：`face_detector.py`（沿用 `lab8.py` Haar + `solvePnP(SOLVEPNP_IPPE)`）偵測人臉距離 `<= 135cm` → 爬升至 `170cm` 飛越板子 → 對齊 **Marker 1** 並以非同步 CPU `doll_detector.py`（`lab9/.../best.pt`, `img_size=448`, BGR→RGB）辨識下方娃娃（若對齊後未見娃娃自動微退低頭掃描）。
- **Stage 2（30%）**：依娃娃自動切換雙路線追線至 **Marker 2** 並 3D 對齊（不降落，重新校正 `wall_yaw`）；追線期間 YOLOv7 完全休眠（0% CPU）。
- **Stage 3（10%）**：維持安全高度 (`>=125cm`) 持續後退飛越桌子 → 偵測桌子前人臉並確認已越過桌面 → 下降至低空 `ToF <= 55cm`。
- **Stage 4（15%）**：順時針右轉 90° (`wall_yaw + 90°`) → 維持低空鑽過板子下方 → 略升至 `100cm` 以 YOLOv7 辨識娃娃（卡比獸→左、薑餅人→右）→ `select_marker_pose(..., pick="left"|"right")` 處理同時看到兩個 **Marker 3** 的狀況 → 3D 對齊目標側 Marker 3 後降落。

---

## 三、離線實拍影格重播驗證結果

使用 `conda uav` 環境（Python 3.9.25 + OpenCV 4.4.0.46 contrib）對真實 EAB06 飛行影片執行離線驗證：

| 測試項目 | 來源影格 / 情境 | Lab11 v3 表現 | Final v1 驗證結果 | 結論 |
|---|---|---|---|---|
| 薑餅人右底岔口 | `215114 F:455` | `RIGHT -> UP-LEFT` | `tracks=1, blocked=0, ['RIGHT -> UP-LEFT']` | **PASS** |
| 薑餅人右尖角 `>` | `215114 F:910..1010` (101f) | 卡死 `UNKNOWN FORK` 60+ 幀 + 2 次誤判 | **`unknown_fork=0`**, `F:924/935/955/983` 皆 `blocked=0, forks=[]` | **PASS** |
| 薑餅人頂點 / 中央底 | `215114 F:1192, F:2145` | 正常 | `blocked=0`, `['PEAK -> DOWN']`, `['BASE -> LEFT']` | **PASS** |
| 左底岔口 + 木櫃門縫 | `215114 F:2300..2340` (41f) | `F:2311` 出現偽十字路口 (`tracks=7, blocked=7`) | **`tracks=1, blocked=0, ['LEFT -> STRAIGHT']`** | **PASS** |
| 卡比獸四岔口 | `215114 F:455, 2145, 1192, 2311` | 不支援 | 全數 `blocked=0`：`RIGHT->STRAIGHT`, `BASE->UP`, `PEAK->DOWN-LEFT`, `LEFT-DIAG->LEFT` | **PASS** |
| 卡比獸左尖角 `<` | `215114 F:924, 955, 983` 水平鏡像 | 未測 | 全數 `blocked=0, forks=[]` | **PASS** |
| 防 180° 倒飛連續重播 | `213758 F:1155..1295` (140f) | 鎖錯反向軌跡倒飛回起點 | **`UNKNOWN_FORK=0, WRONG_LEFT_REVERSE=0`** | **PASS** |
| 多 Marker 3 左右選擇 | 同幀 2 個 ID 3 + 1 個 ID 1 | 僅取 `matches[0]` | Snorlax 精準取左側 (`X=-45.6cm`)、薑餅人取右側 (`X=+32.7cm`) | **PASS** |

---

## 四、`conda uav` 無 CUDA 環境檢測結果

以 `python final_autopilot/check_env.py` 實測本機 `uav` 環境（Python 3.9.25）：
- **已具備且版本正確（切勿升級覆蓋）**：`opencv-contrib-python==4.4.0.46`（含 `ximgproc.thinning` 與 `aruco.estimatePoseSingleMarkers`）、`numpy==1.26.4`、`djitellopy==2.5.0`、`pillow==11.3.0`、`av==15.1.0`。
- **缺少的 9 個 YOLOv7 CPU 套件**：`torch`、`torchvision`、`PyYAML (yaml)`、`scipy`、`pandas`、`matplotlib`、`seaborn`、`requests`、`tqdm`。
- **無衝突安裝指令（透過 `final_autopilot/uav_constraints.txt` 鎖死 `numpy==1.26.4` 與 OpenCV 4.4）**：
  ```powershell
  conda activate uav
  pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu -c final_autopilot/uav_constraints.txt
  pip install -r final_autopilot/requirements_uav_cpu.txt -c final_autopilot/uav_constraints.txt
  python final_autopilot/check_env.py
  ```
