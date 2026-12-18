# Final 飛行實驗記錄與除錯報告 (`2026-12-18-2007_final_v6`)

- **建立時間**：`2026-12-18 20:07:38`
- **實驗名稱**：`final_v6`
- **總影格數**：`1422` 幀（掉幀：`0`，時長：`57.0s`）
- **牆面路線 (Stage 2)**：`未鎖定`
- **降落娃娃 (Stage 4)**：`未鎖定`
- **錄影檔**：`run_final_v6_20261218_200738.mp4`
- **遙測檔**：`run_final_v6_20261218_200738.csv`
- **終端日誌**：`run_final_v6_20261218_200738_terminal.log`

---

## 一、自動記錄之狀態切換時間軸

| 幀號 | 時間 (s) | 模式 | 狀態 | 備註 |
|---|---|---|---|---|
| `F:1` | `8.60s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (4.0s/12s) |
| `F:505` | `25.71s` | `IDLE` | `S1_CLIMB_BOARD` | S1 Climbing Board: Alt=0cm / 210cm (0.0s) |
| `F:536` | `26.80s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (0.0s/12s) |
| `F:1109` | `46.22s` | `IDLE` | `S1_CLIMB_BOARD` | S1 Climbing Board: Alt=0cm / 210cm (0.0s) |
| `F:1122` | `46.64s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (0.0s/12s) |
| `F:1133` | `47.03s` | `IDLE` | `S1_CLIMB_BOARD` | S1 Climbing Board: Alt=0cm / 210cm (0.0s) |
| `F:1139` | `47.23s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (0.0s/12s) |
| `F:1145` | `47.41s` | `IDLE` | `S1_CLIMB_BOARD` | S1 Climbing Board: Alt=0cm / 210cm (0.0s) |
| `F:1150` | `47.59s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (0.0s/12s) |
| `F:1155` | `47.75s` | `IDLE` | `S1_CLIMB_BOARD` | S1 Climbing Board: Alt=0cm / 210cm (0.0s) |
| `F:1163` | `48.02s` | `IDLE` | `S1_CROSS_BOARD` | S1 Crossing Board [DIP->CLR(0/4)] (0.0s/8s) / M1:none |
| `F:1172` | `48.33s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (0.0s/12s) |

### 手動操作

| 幀號 | 按鍵 | 動作 | 當時狀態 |
|---|---|---|---|
| `F:78` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:121` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:179` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:254` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:277` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:289` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:504` | `n` | 下一個狀態 | `S1_SEARCH_FACE` |
| `F:535` | `b` | 上一個狀態 | `S1_CLIMB_BOARD` |
| `F:624` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:643` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:716` | `m` | 人工介入(翻轉/接住) | `S1_SEARCH_FACE` |
| `F:740` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:772` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:790` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:803` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:1028` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:1034` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:1039` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:1045` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:1050` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:1054` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:1099` | `b` | 上一個狀態 | `S1_SEARCH_FACE` |
| `F:1108` | `n` | 下一個狀態 | `S1_SEARCH_FACE` |
| `F:1121` | `b` | 上一個狀態 | `S1_CLIMB_BOARD` |
| `F:1132` | `n` | 下一個狀態 | `S1_SEARCH_FACE` |
| `F:1138` | `b` | 上一個狀態 | `S1_CLIMB_BOARD` |
| `F:1144` | `n` | 下一個狀態 | `S1_SEARCH_FACE` |
| `F:1149` | `b` | 上一個狀態 | `S1_CLIMB_BOARD` |
| `F:1154` | `n` | 下一個狀態 | `S1_SEARCH_FACE` |
| `F:1162` | `n` | 下一個狀態 | `S1_CLIMB_BOARD` |
| `F:1171` | `r` | 重置任務 | `S1_CROSS_BOARD` |
| `F:1176` | `r` | 重置任務 | `S1_SEARCH_FACE` |
| `F:1181` | `r` | 重置任務 | `S1_SEARCH_FACE` |
| `F:1185` | `r` | 重置任務 | `S1_SEARCH_FACE` |
| `F:1220` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:1231` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:1237` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:1241` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:1246` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:1257` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:1286` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:1422` | `ESC` | ESC 緊急降落 | `S1_SEARCH_FACE` |

---

## 二、問題現象與影格證據

- **重要核對**：本趟 `2007_final_v6` (`Bat=63%, Temp=69.0°C`) 從 `F:1` 到 `F:1422` **全程停在木地板上未離地**（`H=0cm, ToF=10cm`，實際完成賽段 3、4 並降落的是稍早的 `2026-12-18-1959_final_v6`）。
- **現象 1 — 連續 18 次 `takeoff` 秒回 `'error'`（`F:78..1246`）**：每次按 `1` 在 `0.2~0.3s` 內即被 Tello 韌體連回 `'error'`；同期 `2006_final_v6` (`Bat=66%`)、`2010_final_v6` (`Bat=63%`)、`2011_final_v6` (`Bat=61%`) 以及 `1940/1941` (`Bat=70%->68%`) 均呈現相同症狀，而換電池後的 `1942..1959` 則連續 11 趟一次起飛成功（含 `89°C`）。
- **現象 2 — `djitellopy` 殘留佇列造成 0.06s「假起飛」鎖死 `[1]`（`F:1257 -> F:1286`）**：
  - `F:1257` 按 `2` 降落失敗後，`F:1286` (`52.15s`) 再按 `1`，僅 **0.06 秒** (`52.21s`) 就撿到 `responses` 殘留封包印出 `[INFO] Takeoff complete | Height=0cm | ToF=10cm`，隨即把 `ctx.is_flying` 誤設為 `True` 並在地板原地送 `FB=+22`（見 `F:1403` 畫面仍貼地）。

## 三、修正方案（已套用至 `tello_cmd.py`、`final_v6_rec.py`、`final_v7_rec.py`）

1. 新增執行緒安全模組 `final_autopilot/tello_cmd.py`（`TelloCommandLink`）：送任何指令前強制 `responses.clear()`，並以單次乾淨 `send_command_with_return` 取代 `djitellopy` 內建 4 次連發重試。
2. 起飛前自動先送 `rc 0 0 0 0` + `command` 喚醒並同步 SDK 模式；收到 `'ok'` 後強制檢查實體離地 (`H >= 20cm` 或 `ToF >= 25cm`，最多等 2.5s)，若仍在地面判定為假起飛、**絕不把 `is_flying` 設為 `True`**。
3. 首次 `takeoff` 失敗自動執行 `rc 0 -> command` 復位後重試一次；仍遭 Tello 韌體拒飛時自動查詢機身序號 `sn?`、輸出完整感測器診斷並於視窗顯示紅色 `[TAKEOFF ERR]` 警示列，新增 `[f]` 鍵隨時做地面 SDK 重連診斷。
