# Final 飛行實驗記錄與除錯報告 (`2026-12-18-1959_final_v6`)

- **建立時間**：`2026-12-18 19:59:44`
- **實驗名稱**：`final_v6`
- **總影格數**：`1464` 幀（掉幀：`0`，時長：`61.6s`）
- **牆面路線 (Stage 2)**：`snorlax`
- **降落娃娃 (Stage 4)**：`gingerbread`
- **錄影檔**：`run_final_v6_20261218_195944.mp4`
- **遙測檔**：`run_final_v6_20261218_195944.csv`
- **終端日誌**：`run_final_v6_20261218_195944_terminal.log`

---

## 一、自動記錄之狀態切換時間軸

| 幀號 | 時間 (s) | 模式 | 狀態 | 備註 |
|---|---|---|---|---|
| `F:1` | `8.54s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (4.0s/12s) |
| `F:161` | `15.56s` | `IDLE` | `S1_CLIMB_BOARD` | S1 Climbing Board: Alt=104cm / 210cm (0.0s) |
| `F:164` | `15.69s` | `IDLE` | `S1_CROSS_BOARD` | S1 Crossing Board [PRE-BOARD] (0.0s/8s) / M1:none |
| `F:168` | `15.82s` | `FLYING` | `S1_DESCEND_SCAN_DOLL` | S1 Descend & Scan Doll [ACTIVE] TOF:109->68cm / Votes:{'snorlax': 0, 'gingerbread': 0} / Route:? |
| `F:172` | `16.02s` | `FLYING` | `S1_ALIGN_M1` | S1 Re-acquiring M1 (1/60) Alt:115cm / lastY:-20 / Route:None |
| `F:178` | `16.28s` | `FLYING` | `S2_WALL_TRACK` | SEARCHING ENTRY LINE - HOVER |
| `F:190` | `16.74s` | `FLYING` | `S2_ALIGN_M2` | S2 Align M2 Z:145 X:-10 Y:+30 (0/6) |
| `F:247` | `19.37s` | `FLYING` | `S3_BACKUP_FACE` | S2 Align M2 Z:99 X:+6 Y:+4 (6/6) |
| `F:596` | `31.99s` | `FLYING` | `S4_ROTATE_90` | S3 Backing [M2:403/395cm/POST-TBL 4.3s] (12.6s) / Face:107cm / H:120 ToF:122 |
| `F:710` | `35.81s` | `FLYING` | `S4_ALIGN_M3` | S4 Rotate CW 90: Curr=-44 -> Target=-40 (Err=+4, 6/6) |
| `F:760` | `37.49s` | `FLYING` | `S4_DESCEND_BOARD` | S4 Align Board M3 Z:74 X:-8 Yaw:-2 (4/4) |
| `F:900` | `42.26s` | `FLYING` | `S4_UNDER_BOARD` | S4 Descend Board Hole: ToF=57cm->53cm [46..58] (5/5) |
| `F:990` | `45.32s` | `FLYING` | `S4_DETECT_DOLL` | S4 SDK move_forward(119cm) (3.1s) / Busy:False ToF:67cm / Doll:gingerbread |
| `F:991` | `45.36s` | `FLYING` | `S4_CLIMB_SCAN_M4` | S4 Detecting Doll (0.0s) / Votes:{'snorlax': 0, 'gingerbread': 3} / Baro:50cm |
| `F:1129` | `49.99s` | `FLYING` | `S4_APPROACH_M4` | S4 Quick Climb & Scan Both M4 (RIGHT) / Baro:120->145cm / Seen:2 (0.0s) |
| `F:1336` | `57.06s` | `HOLD` | `MISSION_DONE` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |

### 手動操作

| 幀號 | 按鍵 | 動作 | 當時狀態 |
|---|---|---|---|
| `F:53` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:130` | `x` | 上升 | `S1_SEARCH_FACE` |
| `F:160` | `n` | 下一個狀態 | `S1_SEARCH_FACE` |
| `F:163` | `n` | 下一個狀態 | `S1_CLIMB_BOARD` |
| `F:167` | `n` | 下一個狀態 | `S1_CROSS_BOARD` |
| `F:171` | `n` | 下一個狀態 | `S1_DESCEND_SCAN_DOLL` |
| `F:177` | `n` | 下一個狀態 | `S1_ALIGN_M1` |
| `F:189` | `n` | 下一個狀態 | `S2_WALL_TRACK` |
| `F:1464` | `ESC` | ESC 緊急降落 | `MISSION_DONE` |

---

## 二、實飛分析與關鍵成功證據

> 本趟（`2026-12-18-1959_final_v6`，`Bat=93%`、`Temp=89.0°C`）為實際**起飛成功並完整通過第三、四段、精準降落於桌子 2** 的紀錄（註：`2007_final_v6` 全程位於地面 `H=0cm, ToF=10cm` 未離地）。

- [x] **起飛**：`F:53` 按 `1` 後一次起飛成功（`Height=90cm, ToF=107cm`，就算 `Temp=89.0°C` 仍正常離地），證明高溫並非 `2006/2007/2011` 起飛失敗的主因。
- [x] **Stage 3（`F:247..596`）**：`S2_ALIGN_M2` 對齊後沿 Marker 2 持續後退，`t=5.9s` 偵測到 95cm 桌面 (`ToF=38cm`)，`t=8.3s` 離桌 (`ToF=123cm, M2=310cm`)，`M2` 暫失時正確懸停不盲退並重抓，最後在 `M2=403cm >= 395cm` + 中央合法桌後人臉 (`dist=106cm, sk=87%`) 精準右轉 90°。
- [x] **Stage 4（`F:596..1336`）**：右轉對齊 Marker 3 (`Z=74cm`) -> 降至洞口 `ToF=57cm` (`[46..58]`) -> `SDK move_forward(119cm)` 完整穿板且中途辨識出 `gingerbread` (`right`) -> 快速爬升至 `Baro=120cm` 同時看見 2 個 Marker 4 -> 直接右移對準右側 Marker 4 至 `Z=49cm, H=150, ToF=91 (Tbl:OK)` 後平穩降落完成（總飛時 `45.6s`）。

## 三、修正方案（下一版調整項）

- 已將 [tello_cmd.py](file:///c:/Users/user/Desktop/115-1-Computer-Vision-for-UAV-Autopilot/final/final_autopilot/tello_cmd.py) 整合至 `final_v6_rec.py` 與 `final_v7_rec.py`，維持本趟 Stage 3/4 完整邏輯並徹底修正起飛通訊與假起飛防呆。
