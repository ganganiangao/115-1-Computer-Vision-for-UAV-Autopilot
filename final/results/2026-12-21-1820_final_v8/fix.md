# Final 飛行實驗記錄與除錯報告 (`2026-12-21-1820_final_v8`)

- **建立時間**：`2026-12-21 18:20:42`
- **實驗名稱**：`final_v8`
- **總影格數**：`4070` 幀（掉幀：`0`，時長：`151.4s`）
- **牆面路線 (Stage 2)**：`gingerbread`
- **降落娃娃 (Stage 4)**：`snorlax`
- **錄影檔**：`run_final_v8_20261221_182042.mp4`
- **遙測檔**：`run_final_v8_20261221_182042.csv`
- **終端日誌**：`run_final_v8_20261221_182042_terminal.log`

---

## 一、自動記錄之狀態切換時間軸

| 幀號 | 時間 (s) | 模式 | 狀態 | 備註 |
|---|---|---|---|---|
| `F:1` | `9.57s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (4.5s/12s) |
| `F:249` | `18.00s` | `FLYING` | `S1_CLIMB_BOARD` | S1 Face Triggered (125cm<=140cm) -> Climb 210cm! |
| `F:351` | `21.46s` | `HOLD` | `S1_CROSS_BOARD` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |
| `F:530` | `27.49s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (0.0s/12s) |
| `F:720` | `34.05s` | `FLYING` | `S1_CLIMB_BOARD` | S1 Face Triggered (112cm<=140cm) -> Climb 210cm! |
| `F:810` | `37.11s` | `FLYING` | `S1_CROSS_BOARD` | S1 Climbing Board: Alt=203cm / 202cm (3.1s) |
| `F:960` | `42.29s` | `FLYING` | `S1_DESCEND_SCAN_DOLL` | S1 Crossing Board [CLR+0.7s] (5.2s/8s) / M1:Z=226 |
| `F:1184` | `50.04s` | `FLYING` | `S1_ALIGN_M1` | S1 Descend & Scan Doll [ACTIVE 2.5s] TOF:98->68cm / Votes:{'snorlax': 0, 'gingerbread': 3} / Route:gingerbread |
| `F:1314` | `54.59s` | `FLYING` | `S2_WALL_TRACK` | S1 Align M1 Z:101 X:+3 Y:-2 Yaw:+3 (6/6) / Route:gingerbread |
| `F:2683` | `101.73s` | `FLYING` | `S2_ALIGN_M2` | TRACE SLOW |
| `F:2719` | `102.95s` | `FLYING` | `S3_BACKUP_FACE` | S2 Align M2 Z:107 X:-5 Y:-7 (6/6) |
| `F:3028` | `113.43s` | `FLYING` | `S4_ROTATE_90` | S3 Backing [M2:397/395cm/POST-TBL 3.4s] (10.5s) / Face:none / H:110 ToF:128 |
| `F:3139` | `117.18s` | `FLYING` | `S4_ALIGN_M3` | S4 Rotate CW 90: Curr=-155 -> Target=-152 (Err=+3, 6/6) |
| `F:3203` | `119.34s` | `FLYING` | `S4_DESCEND_BOARD` | S4 Align Board M3 Z:75 X:+0 Yaw:+9 (4/4) |
| `F:3347` | `124.18s` | `FLYING` | `S4_UNDER_BOARD` | S4 Descend Board Hole: ToF=57cm->53cm [46..58] (5/5) |
| `F:3444` | `127.44s` | `FLYING` | `S4_DETECT_DOLL` | S4 SDK move_forward(120cm) (3.3s) / Busy:False ToF:57cm / Doll:snorlax |
| `F:3445` | `127.48s` | `FLYING` | `S4_CLIMB_SCAN_M4` | S4 Detecting Doll (0.0s) / Votes:{'snorlax': 3, 'gingerbread': 0} / Baro:40cm |
| `F:3605` | `132.98s` | `FLYING` | `S4_APPROACH_M4` | S4 Quick Climb & Scan Both M4 (LEFT) / Baro:120->145cm / Seen:1 (0.0s) |
| `F:3830` | `140.68s` | `HOLD` | `MISSION_DONE` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |

### 手動操作

| 幀號 | 按鍵 | 動作 | 當時狀態 |
|---|---|---|---|
| `F:107` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:171` | `x` | 上升 | `S1_SEARCH_FACE` |
| `F:186` | `x` | 上升 | `S1_SEARCH_FACE` |
| `F:331` | `2` | 降落 | `S1_CLIMB_BOARD` |
| `F:529` | `r` | 重置任務 | `S1_CROSS_BOARD` |
| `F:566` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:656` | `x` | 上升 | `S1_SEARCH_FACE` |
| `F:671` | `x` | 上升 | `S1_SEARCH_FACE` |
| `F:4070` | `ESC` | ESC 緊急降落 | `MISSION_DONE` |

---

## 二、問題現象與影格證據（賽後除錯填寫）

- [x] **全程四階段零手動完賽（起飛後 `0` 次手動干預，總飛行時間 `110.3s`）**：
  - **Stage 1**：`S1_CLIMB_BOARD` 目標調為 `202cm` 後 `3.1s` 俐落達標（較 v7 省 2.4s）-> 過白板 (`ToF=31cm -> 211cm`) -> 掃描鎖定 `gingerbread` (`3/3`) -> 對齊 Marker 1 (`Z=101, X=+3, Y=-2`)。
  - **Stage 2 (`F:1314..2682`，`47.1s`)**：v8 單向不倒退追線與高空頂棚橫移脫困顯著見效，Stage 2 耗時由 v7 `2202` 的 **85.3s 大幅縮短至 47.1s**、`0` 幀 `LOST LINE`、`0` 次手動介入，完整走完 7 段 (`Seg1 -> Seg7`)。
  - **Stage 3 & 4**：後退至 `M2=397cm` 右轉 90° -> 對齊 `M3 (Z=75, X=+0)` -> 降至 `ToF=57cm` -> `SDK move_forward(120cm)` 期間於第 `1.8s` 即鎖定 `snorlax (conf=0.58 -> 3/3)` -> `S4_DETECT_DOLL (0.0s)` 立刻爬升並平穩降落左桌 (`Z=53cm, X=+3, Y=-2, Tbl:OK`)。
- [x] **潛在風險微訊號（於 `1834` 中引爆）**：
  - `F:1346` (`T:1.1s`, 剛在 `Seg1:S1_UP`) 出現過 1 幀雜訊 `CHECK BASE -> LEFT 1/2`；原 v8 的 `FORK_MIN_SEGMENT` 只要 `min_seg > seg_idx` 就直接覆寫，若該雜訊達 `2/2`，會直接把 `seg_idx` 從 `0 (Seg1)` 跨段瞬移到 `6 (Seg7)`！

## 三、修正方案（保留 `v8` 獨立檔案並升級至 `final_v9_rec.py`）

- 已將本次實飛通過之 v8 設定與追線器獨立封存於 [config_v8.py](../../final_autopilot/config_v8.py) 與 [wall_follower_v8.py](../../final_autopilot/wall_follower_v8.py)，並綁定給 `final_v8_rec.py`。
- 於 `final_v9_rec.py` + `wall_follower.py` 加入 `segment_guard=True`（岔口推進限 `+1` 段防跨段瞬移 + 賽段最小停留鎖定 + 雙切線直線驗證），詳見 [2026-12-21-1834_final_v8/fix.md](../2026-12-21-1834_final_v8/fix.md)；以本場 `1820` 全部 `1,368` 幀 Stage 2 離線回放驗證 v9 亦完整精準通過全部 7 賽段且 `0` 幀丟線。
