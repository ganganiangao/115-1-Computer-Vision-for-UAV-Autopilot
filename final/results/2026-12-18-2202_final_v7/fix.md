# Final 飛行實驗記錄與除錯報告 (`2026-12-18-2202_final_v7`)

- **建立時間**：`2026-12-18 22:02:03`
- **實驗名稱**：`final_v7`
- **總影格數**：`3925` 幀（掉幀：`0`，時長：`176.8s`）
- **牆面路線 (Stage 2)**：`gingerbread`
- **降落娃娃 (Stage 4)**：`snorlax`
- **錄影檔**：`run_final_v7_20261218_220203.mp4`
- **遙測檔**：`run_final_v7_20261218_220203.csv`
- **終端日誌**：`run_final_v7_20261218_220203_terminal.log`

---

## 一、自動記錄之狀態切換時間軸

| 幀號 | 時間 (s) | 模式 | 狀態 | 備註 |
|---|---|---|---|---|
| `F:1` | `10.07s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (4.8s/12s) |
| `F:382` | `25.92s` | `FLYING` | `S1_CLIMB_BOARD` | S1 Face Triggered (120cm<=140cm) -> Climb 210cm! |
| `F:513` | `31.43s` | `FLYING` | `S1_CROSS_BOARD` | S1 Climbing Board: Alt=206cm / 210cm (5.5s) |
| `F:609` | `35.47s` | `FLYING` | `S1_DESCEND_SCAN_DOLL` | S1 Crossing Board [CLR+0.3s] (4.0s/8s) / M1:Z=223 |
| `F:780` | `42.67s` | `FLYING` | `S1_ALIGN_M1` | S1 Descend & Scan Doll [ACTIVE 1.1s] TOF:122->68cm / Votes:{'snorlax': 0, 'gingerbread': 3} / Route:gingerbread |
| `F:836` | `45.14s` | `FLYING` | `S2_WALL_TRACK` | S1 Align M1 Z:99 X:+5 Y:-9 Yaw:-3 (6/6) / Route:gingerbread |
| `F:2846` | `130.41s` | `FLYING` | `S2_ALIGN_M2` | TRACE SLOW |
| `F:2869` | `131.40s` | `FLYING` | `S3_BACKUP_FACE` | S2 Align M2 Z:98 X:-6 Y:-2 (6/6) |
| `F:3084` | `140.43s` | `FLYING` | `S4_ROTATE_90` | S3 Backing [M2:399/395cm/POST-TBL 2.6s] (9.0s) / Face:none / H:110 ToF:133 |
| `F:3184` | `144.60s` | `FLYING` | `S4_ALIGN_M3` | S4 Rotate CW 90: Curr=127 -> Target=130 (Err=+3, 6/6) |
| `F:3415` | `154.32s` | `FLYING` | `S4_DESCEND_BOARD` | S4 Align Board M3 Z:99 X:-9 Yaw:+2 (4/4) |
| `F:3498` | `157.90s` | `FLYING` | `S4_UNDER_BOARD` | S4 Descend Board Hole: ToF=52cm->53cm [46..58] (5/5) |
| `F:3571` | `161.27s` | `FLYING` | `S4_DETECT_DOLL` | S4 SDK move_forward(144cm) (3.4s) / Busy:False ToF:50cm / Doll:snorlax |
| `F:3572` | `161.31s` | `FLYING` | `S4_CLIMB_SCAN_M4` | S4 Detecting Doll (0.0s) / Votes:{'snorlax': 3, 'gingerbread': 0} / Baro:60cm |
| `F:3688` | `166.52s` | `FLYING` | `S4_APPROACH_M4` | S4 Quick Climb & Scan Both M4 (LEFT) / Baro:140->145cm / Seen:2 (0.3s) |
| `F:3819` | `172.03s` | `HOLD` | `MISSION_DONE` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |

### 手動操作

| 幀號 | 按鍵 | 動作 | 當時狀態 |
|---|---|---|---|
| `F:190` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:242` | `x` | 上升 | `S1_SEARCH_FACE` |
| `F:254` | `x` | 上升 | `S1_SEARCH_FACE` |
| `F:1502` | `d` | 右移 | `S2_WALL_TRACK` |
| `F:1514` | `d` | 右移 | `S2_WALL_TRACK` |
| `F:1825` | `x` | 上升 | `S2_WALL_TRACK` |
| `F:1842` | `x` | 上升 | `S2_WALL_TRACK` |
| `F:1872` | `x` | 上升 | `S2_WALL_TRACK` |
| `F:1884` | `x` | 上升 | `S2_WALL_TRACK` |
| `F:1937` | `x` | 上升 | `S2_WALL_TRACK` |
| `F:1949` | `x` | 上升 | `S2_WALL_TRACK` |
| `F:1993` | `x` | 上升 | `S2_WALL_TRACK` |
| `F:2006` | `x` | 上升 | `S2_WALL_TRACK` |
| `F:2113` | `a` | 左移 | `S2_WALL_TRACK` |
| `F:2127` | `a` | 左移 | `S2_WALL_TRACK` |
| `F:2182` | `a` | 左移 | `S2_WALL_TRACK` |
| `F:2194` | `a` | 左移 | `S2_WALL_TRACK` |
| `F:2766` | `z` | 下降 | `S2_WALL_TRACK` |
| `F:3243` | `s` | 後退 | `S4_ALIGN_M3` |
| `F:3256` | `s` | 後退 | `S4_ALIGN_M3` |
| `F:3317` | `s` | 後退 | `S4_ALIGN_M3` |
| `F:3329` | `s` | 後退 | `S4_ALIGN_M3` |
| `F:3925` | `ESC` | ESC 緊急降落 | `MISSION_DONE` |

---

## 二、問題現象與影格證據（賽後除錯填寫）

- [x] **Stage 1（順利全自動通過；小幅可提速）**：
  - `S1_SEARCH_FACE` (`120cm`) -> `S1_CLIMB_BOARD` -> `S1_CROSS_BOARD` (`ToF=63cm` 偵測白板頂 -> `M1 Z=223cm` 過板) -> `S1_DESCEND_SCAN_DOLL` (`1.1s` 3/3 票鎖定 `gingerbread`) -> `S1_ALIGN_M1` 全程無手動完美銜接。
  - 細節：`S1_CLIMB_BOARD` 在 `ToF=207~208cm` (`H=190`) 觸及該台 Tello 高度上限，原地等滿 `5.5s` 超時才切 `S1_CROSS_BOARD`（改設 `202cm` 可立刻省下約 `2.5s`）。
- [x] **Stage 2 牆面追線（`F:836..2846`，共 `85.3s`，問題集中於 `Seg5` 與 `Seg7`）**：
  - `Seg1~4` (`3.9s / 4.5s / 4.5s / 4.5s`) 與 `Seg6` (`7.4s`) 流暢零手動；但 **`Seg5:S5_UP_LEFT_2` 耗時 `40.7s`**、**`Seg7:S7_LEFT_END` 耗時 `19.4s`**，根因共 4 項：
  1. **倒退（Backtrack）嚴重**：CSV 統計 `Seg5` 自動影格中高達 **426/874 幀 (`48.7%`)** 送出往右倒退 (`LR > 0`，如 `F:1598 LR=+14`、`F:1778..2135 LR=+4..+5`)；`Seg3` (`F:1046..1051`) 與 `Seg7` `BASE->LEFT` (`F:2459..2463 LR=+7..+12`) 亦出現短暫右退。
  2. **`>` 尖角處 `argmin` 落回前段水平腳造成 `LOST LINE` 卡死 10 秒（`F:1400..1600`）**：實拍影格顯示 `S5_UP_LEFT_2` 黑線清晰在十字準心上方 30px，但因 `path` 同條折線包含 `S4_RIGHT` 與 `S5_UP_LEFT_2`，原 `fallback_match_by_heading` 與 `match_path` 只取距中心最近單點（落在 `S4_RIGHT` 0°）就因不符 `allowed_bands` 整條丟棄，共產生 **186 幀 LOST**，須手動按 `d` 才脫困。
  3. **觸及 Tello `ToF≈210cm` 高度頂棚 + `CENTER` 模式停步倒退卡死 20 秒（`F:1720..2194`）**：`H=190~200 / ToF=207~213cm` 時連手動連按 8 次 `x` (`UD=+45`) 都無法再爬高；偏離 `75~94px > CENTER_ONLY_OFFSET(70)` 後進入 `CENTER`，朝右上斜法向送 `RC(LR:+4, UD:+15)`（往右倒退且頂死天花板），直到手動按 `a`×4 左移才立刻切進畫面左側已可見的 `S6_DOWN`。
  4. **`Seg7` 垂直死區拉不動（`F:2650..2766`）**：水平高速左移 `LR=-21` 時法向 `UD=-5..-9` 掉進 Tello 單軸死區，偏移擴大到 `-88px` 進入 `CENTER` 又受限於 `13.0` 上限僅送 `UD=-13` 懸停 4 秒，須手動按 `z` (`F:2766`) 才回線。
- [x] **Stage 3（全自動 `9.0s` 完賽，零手動）**：`M2=399/395cm` + `POST-TBL 2.6s` 精準右轉 90°。
- [x] **Stage 4（`S4_ALIGN_M3` 看到 ID4 卻往前飛過板子 B；其餘全自動完美降落）**：
  - `F:3190` 右轉完成後機身略偏板子 B 右側、已直接看到後方 `IDs:[4, 4]`，但 `S4_ALIGN_M3` 搜尋模式仍送 `FB=+12` 往前飛過板子 B，導致 `M3` 跑出畫面左側超時；手動按 `s`×4 後退至 `F:3360` 立即看見 `M3 (Z:118, X:-55)` 並順利對齊。
  - 後續 `S4_UNDER_BOARD` (`move_forward(144cm)`) 期間第 `1.8s` 即鎖定 `snorlax` (`conf=0.74` -> 滿 3 票)，`S4_DETECT_DOLL (0.0s)` 立刻爬升於 `Baro=140cm` 見雙 M4 並平穩降落左桌 (`Z=53cm, Tbl:OK`)。

## 三、修正方案（已建立 `final_v8_rec.py` 並升級 `wall_follower.py` / `config.py`）

1. **單向不倒退追線護欄 (`SEGMENT_NO_BACKTRACK` + `match_path` 向後視窗 48->12px)**：
   - 為薑餅人與卡比獸各 7 賽段建立嚴格前進符號表（向左段禁 `LR>0`、向右段禁 `LR<0`、向上段禁 `UD<0`、向下段禁 `UD>0`、左上斜線禁 `LR>0` 與 `UD<0`、左下斜線禁 `LR>0` 與 `UD>0`）；前視切線切入下一段角帶時即時切換規則，過彎零衝突。
2. **尖角逐點角帶篩選 (`_closest_valid_point_idx`)**：
   - 先篩選「當前切線 `ok1` 符合 `allowed_bands`」的合法點再取距中心最近者（無 `ok1` 才退採前瞻 `ok2`），徹底根除 `>` / `<` 尖角前段腳干擾成 `LOST` 或誤選回頭腳 (`F:1400..1600`)。
3. **防 `CENTER` 卡死 + 高空頂棚橫移脫困 + 單軸死區補償**：
   - `V8_CENTER_ONLY_OFFSET = 100`、`V8_CORRECTION_LIMIT = 18`、`CENTER` 保留 28% 切線推進與 `15~18` 拉回力道。
   - 達 `ToF >= 198cm` 仍欲爬斜線時自動保證橫向推進 (`LR=-16`) 順滑過頂點切入 `S6_DOWN`。
   - `|Cross| >= 18px` 且 PID 同向出力時單軸至少送 `±14` (`V8_CROSS_MIN_RC`)，突破 Tello 單軸死區。
4. **`S4_ALIGN_M3` 智能退尋 & `S1` 爬升提速**：
   - 未見 M3 但已見後方 ID4 時改溫和後退 `FB=-14` 並降至 83cm（1.5s 後微左帶 `LR=-12`），絕不再 `FB=+12` 飛過板子 B；`V8_S1_BOARD_CLEAR_HEIGHT_CM = 202cm`。
5. **以 `2202` 實飛影片離線回放驗證結果**：
   - `F:1380..1620` (`>` 尖角)：`LOST=0/22`、`倒退=0/22`、`停滯(0,0)=0/22`（原 v7 丟線 186 幀）。
   - `F:1720..2150`（`ToF=207~213` 高空頂棚）：`倒退=0/21`、`21/21` 幀穩定左推 `LR=-16`（原 v7 卡死 `CENTER (+4,+15)` 20 秒）。
   - `F:2650..2770` (`Seg7`)：`倒退=0/13`、`13/13` 幀輸出 `UD=-14..-18`（原 v7 卡死 `UD=-13/-9`）。
