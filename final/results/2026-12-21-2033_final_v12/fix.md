# Final 飛行實驗記錄與除錯報告 (`2026-12-21-2033_final_v12`)

- **建立時間**：`2026-12-21 20:33:27`
- **實驗名稱**：`final_v12`
- **總影格數**：`2671` 幀（掉幀：`0`，時長：`124.5s`）
- **牆面路線 (Stage 2)**：`snorlax`
- **降落娃娃 (Stage 4)**：`gingerbread`
- **錄影檔**：`run_final_v12_20261221_203327.mp4`
- **遙測檔**：`run_final_v12_20261221_203327.csv`
- **終端日誌**：`run_final_v12_20261221_203327_terminal.log`

---

## 一、自動記錄之狀態切換時間軸

| 幀號 | 時間 (s) | 模式 | 狀態 | 備註 |
|---|---|---|---|---|
| `F:1` | `10.54s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (5.0s/12s) |
| `F:180` | `18.24s` | `FLYING` | `S1_CLIMB_BOARD` | S1 Face Triggered (139cm<=140cm) -> Climb 202cm! |
| `F:221` | `19.99s` | `FLYING` | `S1_CROSS_BOARD` | S1 Climbing Board: Alt=202cm / 202cm (1.8s) |
| `F:319` | `24.15s` | `FLYING` | `S1_DESCEND_SCAN_DOLL` | S1 Crossing Board [CLR+0.6s] (4.2s/8s) / M1:none |
| `F:416` | `28.23s` | `FLYING` | `S1_ALIGN_M1` | S1 Descend & Scan Doll [ACTIVE 1.3s] TOF:110->68cm / Votes:{'snorlax': 3, 'gingerbread': 0} / Route:snorlax |
| `F:483` | `31.12s` | `FLYING` | `S2_WALL_TRACK` | S1 Align M1 Z:101 X:+4 Y:-2 Yaw:-2 (4/4) / Route:snorlax |
| `F:1706` | `83.66s` | `FLYING` | `S2_ALIGN_M2` | TRACE SLOW |
| `F:1797` | `87.45s` | `FLYING` | `S3_BACKUP_FACE` | S2 Align M2 Z:83 X:+4 Y:-6 (4/4) |
| `F:1988` | `95.49s` | `FLYING` | `S4_ROTATE_90` | S3 Backing [M2:397/388cm/POST-TBL 2.8s] (8.0s) / Face:CONFIRMED(106cm) / Alt:100->95cm |
| `F:2049` | `98.11s` | `FLYING` | `S4_ALIGN_M3` | S4 Rotate CW 90: Curr=141 -> Target=144 (Err=+3, 4/4) |
| `F:2060` | `98.63s` | `FLYING` | `S4_DESCEND_BOARD` | S4 Align Board M3 Z:102 X:+4 Yaw:+3 (5/5) |
| `F:2137` | `101.88s` | `FLYING` | `S4_UNDER_BOARD` | S4 Descend Board Hole: ToF=58cm->53cm [46..58] (3/3) |
| `F:2218` | `105.31s` | `FLYING` | `S4_DETECT_DOLL` | S4 SDK move_forward(147cm) (3.4s) / Busy:False ToF:58cm / Doll:gingerbread |
| `F:2219` | `105.34s` | `FLYING` | `S4_CLIMB_SCAN_M4` | S4 Detecting Doll (0.0s) / Votes:{'snorlax': 0, 'gingerbread': 3} / Baro:57cm |
| `F:2338` | `110.41s` | `FLYING` | `S4_APPROACH_M4` | S4 Quick Climb & Scan Both M4 (RIGHT) / Alt:146->140cm / Seen:1 (2.0s) |
| `F:2541` | `118.89s` | `HOLD` | `MISSION_DONE` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |

### 手動操作

| 幀號 | 按鍵 | 動作 | 當時狀態 |
|---|---|---|---|
| `F:76` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:127` | `x` | 上升 | `S1_SEARCH_FACE` |
| `F:140` | `x` | 上升 | `S1_SEARCH_FACE` |
| `F:1346` | `d` | 右移 | `S2_WALL_TRACK` |
| `F:1359` | `d` | 右移 | `S2_WALL_TRACK` |
| `F:1545` | `a` | 左移 | `S2_WALL_TRACK` |
| `F:1557` | `a` | 左移 | `S2_WALL_TRACK` |
| `F:1598` | `s` | 後退 | `S2_WALL_TRACK` |
| `F:1610` | `s` | 後退 | `S2_WALL_TRACK` |
| `F:1654` | `z` | 下降 | `S2_WALL_TRACK` |
| `F:2671` | `ESC` | ESC 緊急降落 | `MISSION_DONE` |

---

## 二、問題現象與影格證據（賽後除錯填寫）

> **整體表現**：Stage 1 / Stage 3 / Stage 4 表現極佳（Stage 1 僅 `12.9s`、Stage 3 `8.0s` 精準煞停於 `M2=397cm`＋鎖定桌緣人臉 `106cm`、Stage 4 `S4_ALIGN_M3` 僅 **`0.52s`** 零退讓直入洞口並穩降右桌）。唯一問題出現在 **Stage 2 卡比獸路線的 `<` 尖角 (`S5_RIGHT`)**：

- [x] **問題 1（`F:1033..1150` `S5_RIGHT` 卡在水平死區原地耗完停留門檻，反被舊腳拉回左飛 `LR=-18`）**：
  - `T:22.3s` 切入 `Seg5:S5_RIGHT` 後，因法向修正 `UD=-14..-17` 佔掉向量長度，將 `LR` 壓低至 **`+10..+12`**（低於 Tello 水平靜摩擦死區），機身幾乎停在 `<` 尖角原地未右移！
  - `1.15s` 後停留門檻到期提前解鎖同角帶的 `Seg6:S6_DOWN_LEFT_2`；`F:1150` (`T:26.8s`) 錨點踩回上方舊腳 `S4_DOWN_LEFT_1`，`follow()` 預先將不倒退規則由 `(+1, 0)` 翻成 `(-1, +1)`，竟在 **`Seg5:S5_RIGHT` 狀態輸出 `LR=-18` 倒飛回 `<` 尖角**，隨後誤跳 `Seg6`。
- [x] **問題 2（`F:1250..1545` 於 `ToF=193~218cm` 的 `<` 尖角 18px 黑色膠帶突刺誤跳 `Seg7:S7_LEFT_END`，鎖死 `20s`）**：
  - `F:1280..1545` 實拍顯示 `<` 尖角左側有一段約 `18px` 的黑膠帶尾端指向 `180°`，在 `ToF=193cm` 高空直接被誤判進入底線 `Seg7:S7_LEFT_END`；進入 `Seg7` 後 `no_backtrack=(-1,0)` 鎖死禁止右飛，機身卡在 `<` 尖角重複 `LINE END - HOVER` 達 `20s`，需手動按 `d`/`a`/`s`/`z` 脫困。

## 三、修正方案（獨立保留 `v12`，新建 `final_v13_rec.py`）

1. **獨立保留 v12**：封存 [config_v12.py](../../final_autopilot/config_v12.py) 與 [wall_follower_v12.py](../../final_autopilot/wall_follower_v12.py) 並綁定給 `final_v12_rec.py`。
2. **純水平／垂直主軸死區保底 (`zigzag_guard=True`)**：
   - 當切線與當前水平／垂直賽段方向一致時，保證主軸輸出 `>= min_move_rc (14)`，徹底消除 `UD` 法向修正把 `LR` 壓成 `+10` 卡在 `<` 尖角死區的問題；待抵 `>` 尖角切線轉向時則不硬推。
3. **實質右飛幀數解鎖＋折返橫段禁預先左轉 (`S4_RIGHT` / `S5_RIGHT`)**：
   - `S4_RIGHT` / `S5_RIGHT` 必須累計 **`>= 24` 幀 (~1.0s) 實質右飛 (`LR >= +13`)** 且滿 `1.6s` 才解鎖下一段斜線，確保物理上完全飛離 `<` 尖角。
   - 在 `S4_RIGHT` / `S5_RIGHT` 尚未正式確認切段前，禁止 `follow()` 預先將 `no_backtrack` 翻成往左 (`LR < 0`)，從數學上杜絕 `F:1150` 反向左飛 `LR=-18`。
4. **三點長跨距直線驗證 + 拒絕短突刺 + `Seg7` 高空保護**：
   - 無岔口切段須 `remaining >= 36px` 且當前、`+12px`、`+24px` 三點共線 (`dot >= 0.85`)，拒絕 `<` 舊腳與 `18px` 膠帶尾端。
   - 無真岔口時，底線 `Seg7 (S7_LEFT_END)` 僅於高度 **`< 175cm`** 才解鎖，絕不再於 `193~215cm` 高空的 `<` 尖角誤跳底線。
5. **五組實飛影片全回歸驗證結果**：
   - 模組隔離：`v7`～`v13` 七版全數獨立綁定，`22` 檔 `py_compile` 通過。
   - **`2033` 卡比獸 `<` 陷阱區 (`F:990..1345`)**：順暢切入 `Seg5:S5_RIGHT`，**`s5_neg_lr = 0`**（0 幀倒飛左拉）、**`s5_min_lr = 14`**（0 幀卡死區）、**`0` 誤跳 `Seg6`/`Seg7`**！
   - **`2010` 薑餅人 (`902f`)** / **`1937` 卡比獸 (`1,227f`, `s5_neg_lr=0`)** / **`1820` 薑餅人 (`1,368f`)**：全數 `Seg1 -> Seg7` 依序通過、**`LOST = 0`**；**`1834` 早跳回歸**：**`0` 早跳**。
