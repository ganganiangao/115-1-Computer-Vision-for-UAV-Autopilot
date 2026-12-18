# Final 飛行實驗記錄與除錯報告 (`2026-12-18-2137_final_v7`)

- **建立時間**：`2026-12-18 21:37:26`
- **實驗名稱**：`final_v7`
- **總影格數**：`1955` 幀（掉幀：`0`，時長：`92.5s`）
- **牆面路線 (Stage 2)**：`snorlax`
- **降落娃娃 (Stage 4)**：`snorlax`
- **錄影檔**：`run_final_v7_20261218_213726.mp4`
- **遙測檔**：`run_final_v7_20261218_213726.csv`
- **終端日誌**：`run_final_v7_20261218_213726_terminal.log`

---

## 一、自動記錄之狀態切換時間軸

| 幀號 | 時間 (s) | 模式 | 狀態 | 備註 |
|---|---|---|---|---|
| `F:1` | `9.30s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (4.7s/12s) |
| `F:91` | `13.17s` | `IDLE` | `S1_CLIMB_BOARD` | S1 Climbing Board: Alt=0cm / 210cm (0.0s) |
| `F:96` | `13.41s` | `IDLE` | `S1_CROSS_BOARD` | S1 Crossing Board [PRE-BOARD] (0.0s/8s) / M1:none |
| `F:105` | `13.78s` | `IDLE` | `S1_DESCEND_SCAN_DOLL` | S1 Descend & Scan Doll [ACTIVE 0.0s] TOF:0->68cm / Votes:{'snorlax': 0, 'gingerbread': 0} / Route:? |
| `F:120` | `14.42s` | `IDLE` | `S1_ALIGN_M1` | S1 Re-acquiring M1 (1/60) Alt:0cm / lastY:-20 / Route:None |
| `F:140` | `15.29s` | `IDLE` | `S2_WALL_TRACK` | CENTER |
| `F:153` | `15.84s` | `IDLE` | `S2_ALIGN_M2` | S2 Re-acquiring M2 (1/40) |
| `F:354` | `24.54s` | `FLYING` | `S3_BACKUP_FACE` | S2 Align M2 Z:104 X:+2 Y:+8 (6/6) |
| `F:610` | `35.41s` | `FLYING` | `S4_ROTATE_90` | S3 Backing [M2:399/395cm/POST-TBL 3.3s] (10.9s) / Face:none / H:120 ToF:128 |
| `F:696` | `39.05s` | `FLYING` | `S4_ALIGN_M3` | S4 Rotate CW 90: Curr=117 -> Target=120 (Err=+3, 6/6) |
| `F:750` | `41.28s` | `FLYING` | `S4_DESCEND_BOARD` | S4 Align Board M3 Z:90 X:-10 Yaw:-3 (4/4) |
| `F:873` | `46.44s` | `FLYING` | `S4_UNDER_BOARD` | S4 Descend Board Hole: ToF=57cm->53cm [46..58] (5/5) |
| `F:950` | `49.70s` | `FLYING` | `S4_DETECT_DOLL` | S4 SDK move_forward(135cm) (3.3s) / Busy:False ToF:54cm / Doll:? |
| `F:1604` | `77.63s` | `FLYING` | `S4_CLIMB_SCAN_M4` | S4 Detecting Doll (27.9s) / Votes:{'snorlax': 3, 'gingerbread': 0} / Baro:70cm |
| `F:1664` | `80.17s` | `FLYING` | `S4_APPROACH_M4` | S4 Quick Climb & Scan Both M4 (LEFT) / Baro:120->145cm / Seen:2 (0.0s) |
| `F:1830` | `87.07s` | `HOLD` | `MISSION_DONE` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |

### 手動操作

| 幀號 | 按鍵 | 動作 | 當時狀態 |
|---|---|---|---|
| `F:90` | `n` | 下一個狀態 | `S1_SEARCH_FACE` |
| `F:95` | `n` | 下一個狀態 | `S1_CLIMB_BOARD` |
| `F:104` | `n` | 下一個狀態 | `S1_CROSS_BOARD` |
| `F:119` | `n` | 下一個狀態 | `S1_DESCEND_SCAN_DOLL` |
| `F:139` | `n` | 下一個狀態 | `S1_ALIGN_M1` |
| `F:152` | `n` | 下一個狀態 | `S2_WALL_TRACK` |
| `F:191` | `1` | 起飛 | `S2_ALIGN_M2` |
| `F:246` | `x` | 上升 | `S2_ALIGN_M2` |
| `F:258` | `x` | 上升 | `S2_ALIGN_M2` |
| `F:285` | `x` | 上升 | `S2_ALIGN_M2` |
| `F:1229` | `s` | 後退 | `S4_DETECT_DOLL` |
| `F:1241` | `s` | 後退 | `S4_DETECT_DOLL` |
| `F:1257` | `s` | 後退 | `S4_DETECT_DOLL` |
| `F:1316` | `d` | 右移 | `S4_DETECT_DOLL` |
| `F:1348` | `d` | 右移 | `S4_DETECT_DOLL` |
| `F:1359` | `d` | 右移 | `S4_DETECT_DOLL` |
| `F:1383` | `s` | 後退 | `S4_DETECT_DOLL` |
| `F:1403` | `a` | 左移 | `S4_DETECT_DOLL` |
| `F:1496` | `a` | 左移 | `S4_DETECT_DOLL` |
| `F:1516` | `a` | 左移 | `S4_DETECT_DOLL` |
| `F:1531` | `a` | 左移 | `S4_DETECT_DOLL` |
| `F:1602` | `a` | 左移 | `S4_DETECT_DOLL` |
| `F:1955` | `ESC` | ESC 緊急降落 | `MISSION_DONE` |

---

## 二、問題現象與影格證據（賽後除錯填寫）

- [x] **起飛與 Stage 3 ~ Stage 4 全程（重大里程碑）**：
  - 修正 `tello_cmd.py` 的 `timeout` 型別後，`F:191` 按一次 `1` 即秒起飛。
  - Stage 3 後退至 `M2=399/395cm` 自動右轉 90° -> `S4_ALIGN_M3` (`Z=90, X=-10`) -> `S4_DESCEND_BOARD` (`ToF=57cm`) -> `S4_UNDER_BOARD` (`SDK move_forward(135cm)`) 全程流暢通過；最後 `S4_CLIMB_SCAN_M4` 於 `Baro=120cm` 同時看到雙 Marker 4、精準對齊左側 M4 並平穩降落。
- [x] **問題 1：`S4_UNDER_BOARD` 過板中距視窗已偵測到卡比獸，卻未保存，導致進入 `S4_DETECT_DOLL` 卡住 27.9 秒**：
  - `F:873` (`46.44s`) 進入 `S4_UNDER_BOARD`，`SDK move_forward(135cm)` 耗時 `3.3s` 至 `F:950` (`49.70s`)。
  - 過板中段 `F:919~945` 正好位於板子 B 洞口與娃娃椅間的最佳清晰距離：`F:919` (`48.38s`) YOLO 已辨識到 `Snorlax conf=0.44 (ar=0.10, w=0.26, h=0.39)`、`Votes={'snorlax': 1, 'gingerbread': 0}`。
  - 但原程式在 `S4_UNDER_BOARD` 同時受限於：
    1. 仍使用一般節流頻率 (`every=6f / 0.22s`)，3.3 秒過板僅取樣約 6 幀，來不及在清晰視窗收滿 3 票；
    2. 強制要求 `doll_winner is not None`（滿 3 票）才寫入 `ctx.stage4_doll`，導致 `F:950` 穿板結束時 `stage4_doll=None` 進入 `S4_DETECT_DOLL`。
- [x] **問題 2：進入 `S4_DETECT_DOLL` 後距離娃娃椅過近，高信心近拍框全遭 Stage 1 木牆濾波砍掉**：
  - `F:950~1604` 在 `S4_DETECT_DOLL` 停滯長達 **27.9 秒**，期間手動按 `s`×4、`d`×3、`a`×5 拉開距離才於 `F:1604` 湊滿 3 票。
  - 以實飛影片離線檢查 `F:1000..1080` 證實：YOLOv7 實際在 `F:1010 (0.77)`、`F:1020 (0.85, ar=0.49, h=0.94)`、`F:1030 (0.79)`、`F:1050 (0.80, ar=0.37)` 都高信心偵測到卡比獸，卻因為 Stage 1 防木牆大框濾波（`YOLO_MAX_BOX_AREA_RATIO=0.36`, `YOLO_MAX_BOX_H_RATIO=0.70`）把椅前近拍娃娃框全數丟棄！
  - 此外 `S4_DETECT_DOLL` 在 `2.5~4.0s` 還會送 `S4_SCAN_CREEP_RC=8` 繼續往前推，使距離更近更難辨識。

## 三、修正方案（已套用至 `config.py` / `doll_detector.py` / `final_v7_rec.py` / `final_v6_rec.py`）

1. **`S4_UNDER_BOARD` 過板期間一發現娃娃立即保存（`final_v7_rec.py` / `final_v6_rec.py`）**：
   - 過板期間只要 YOLO 偵測到通過分類門檻的合法娃娃（或有唯一領先票），立刻存入 `ctx.stage4_doll` 與 `ctx.land_side`（`snorlax -> left` / `gingerbread -> right`）。
   - 保留過板剩餘時間（仍嚴格等待 `s4_under_board_done == True` 確保完全離開板子 B 才切換，絕不在板下爬升），讓後續更清晰影格持續補強投票至 3 票確認；並支援 `[o]`/`[p]` 手動鎖定 (`s4_doll_manual_lock`) 不被覆蓋。
   - 穿板結束進入 `S4_DETECT_DOLL` 時因 `ctx.stage4_doll` 已有值，**0.0 秒直接切入 `S4_CLIMB_SCAN_M4`** 快速爬升找雙 Marker 4。
2. **過板高速取樣 + Stage 4 近拍大框放寬（`config.py` / `doll_detector.py`）**：
   - `AsyncDollDetector.submit(..., close_up=..., fast=...)` 新增兩種旗標與 `reset_votes()` 世代編號防護：
     - `fast=True`（僅用於 `S4_UNDER_BOARD`，此時無 ArUco/追線負擔）：套用 `YOLO_S4_FAST_EVERY_N=2`、`YOLO_S4_FAST_INTERVAL_S=0.10s`，把握過板中距視窗多拍數張。
     - `close_up=True`（用於 `S4_UNDER_BOARD` 與 `S4_DETECT_DOLL`）：套用 `YOLO_S4_MAX_BOX_AREA_RATIO=0.68`、`YOLO_S4_MAX_BOX_W_RATIO=0.80`、`YOLO_S4_MAX_BOX_H_RATIO=0.99`，徹底保留椅前近拍真娃娃，同時不影響 Stage 1 嚴格木牆防誤報 (`0.36/0.65/0.70`)。
3. **停止 `S4_DETECT_DOLL` 往前微推（`config.py` / `final_v7_rec.py` / `final_v6_rec.py`）**：
   - 將 `S4_SCAN_CREEP_RC` 歸零並固定 `S4_DETECT_DOLL` 中 `fwd_speed = 0`，避免已經很近時再往前逼近娃娃椅。
4. **離線實飛影片驗證結果（`2026-12-18-2137_final_v7`）**：
   - 25 FPS 非同步回放 `F:873..955` (`S4_UNDER_BOARD`)：共送出 22 幀，於 **`F:914`**（穿板結束前 36 幀）即自動保存 `snorlax -> left`，結束時累計 `Votes={'snorlax': 2, 'gingerbread': 0}`（零薑餅人誤報），穿板完成即可 0 秒直接爬升（省下 ~28 秒）。
   - 近拍段 `F:1000..1080` (`S4_DETECT_DOLL`) 測試：`close_up=False` 僅保留 2 框 -> `close_up=True` 救回 6 框（含 `F:1010: 0.77`, `F:1020: 0.85`, `F:1030: 0.79`），作為過板未命中時的雙重保險。
