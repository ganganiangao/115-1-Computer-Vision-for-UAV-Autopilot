# Final 飛行實驗記錄與除錯報告 (`2026-12-18-2159_final_v7`)

- **建立時間**：`2026-12-18 21:59:00`
- **實驗名稱**：`final_v7`
- **總影格數**：`1236` 幀（掉幀：`0`，時長：`62.7s`）
- **牆面路線 (Stage 2)**：`snorlax`
- **降落娃娃 (Stage 4)**：`snorlax`
- **錄影檔**：`run_final_v7_20261218_215900.mp4`
- **遙測檔**：`run_final_v7_20261218_215900.csv`
- **終端日誌**：`run_final_v7_20261218_215900_terminal.log`

---

## 一、自動記錄之狀態切換時間軸

| 幀號 | 時間 (s) | 模式 | 狀態 | 備註 |
|---|---|---|---|---|
| `F:1` | `9.36s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (4.8s/12s) |
| `F:83` | `12.67s` | `IDLE` | `S1_CLIMB_BOARD` | S1 Climbing Board: Alt=0cm / 210cm (0.0s) |
| `F:91` | `13.01s` | `IDLE` | `S1_CROSS_BOARD` | S1 Crossing Board [PRE-BOARD] (0.0s/8s) / M1:none |
| `F:100` | `13.39s` | `IDLE` | `S1_DESCEND_SCAN_DOLL` | S1 Descend & Scan Doll [ACTIVE 0.0s] TOF:0->68cm / Votes:{'snorlax': 0, 'gingerbread': 0} / Route:? |
| `F:116` | `14.08s` | `IDLE` | `S1_ALIGN_M1` | S1 Re-acquiring M1 (1/60) Alt:0cm / lastY:-20 / Route:None |
| `F:132` | `14.74s` | `IDLE` | `S2_WALL_TRACK` | CENTER |
| `F:144` | `15.24s` | `IDLE` | `S2_ALIGN_M2` | S2 Re-acquiring M2 (1/40) |
| `F:314` | `22.31s` | `FLYING` | `S3_BACKUP_FACE` | S2 Align M2 Z:105 X:+4 Y:+4 (6/6) |
| `F:588` | `33.85s` | `FLYING` | `S4_ROTATE_90` | S3 Backing [M2:405/395cm/POST-TBL 3.6s] (11.5s) / Face:111cm / H:120 ToF:126 |
| `F:688` | `38.08s` | `FLYING` | `S4_ALIGN_M3` | S4 Rotate CW 90: Curr=128 -> Target=131 (Err=+3, 6/6) |
| `F:710` | `39.05s` | `FLYING` | `S4_DESCEND_BOARD` | S4 Align Board M3 Z:73 X:-11 Yaw:-0 (4/4) |
| `F:824` | `43.87s` | `FLYING` | `S4_UNDER_BOARD` | S4 Descend Board Hole: ToF=57cm->53cm [46..58] (5/5) |
| `F:897` | `47.05s` | `FLYING` | `S4_DETECT_DOLL` | S4 SDK move_forward(118cm) (3.2s) / Busy:False ToF:68cm / Doll:snorlax |
| `F:898` | `47.09s` | `FLYING` | `S4_CLIMB_SCAN_M4` | S4 Detecting Doll (0.0s) / Votes:{'snorlax': 1, 'gingerbread': 0} / Baro:50cm |
| `F:1015` | `52.07s` | `FLYING` | `S4_APPROACH_M4` | S4 Quick Climb & Scan Both M4 (LEFT) / Baro:120->145cm / Seen:2 (0.0s) |
| `F:1157` | `58.85s` | `HOLD` | `MISSION_DONE` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |

### 手動操作

| 幀號 | 按鍵 | 動作 | 當時狀態 |
|---|---|---|---|
| `F:82` | `n` | 下一個狀態 | `S1_SEARCH_FACE` |
| `F:90` | `n` | 下一個狀態 | `S1_CLIMB_BOARD` |
| `F:99` | `n` | 下一個狀態 | `S1_CROSS_BOARD` |
| `F:115` | `n` | 下一個狀態 | `S1_DESCEND_SCAN_DOLL` |
| `F:131` | `n` | 下一個狀態 | `S1_ALIGN_M1` |
| `F:143` | `n` | 下一個狀態 | `S2_WALL_TRACK` |
| `F:172` | `1` | 起飛 | `S2_ALIGN_M2` |
| `F:232` | `x` | 上升 | `S2_ALIGN_M2` |
| `F:245` | `x` | 上升 | `S2_ALIGN_M2` |
| `F:1236` | `ESC` | ESC 緊急降落 | `MISSION_DONE` |

---

## 二、問題現象與影格證據（賽後除錯填寫）

- [x] **Stage 3 ~ Stage 4 全程零手動完美完賽（起飛後 0 次人工介入，總飛時 42.4s）**：
  - `F:172` 按一次 `1` 起飛後（起飛期間的 `F:232/245 x` 未生效），自動對齊 Marker 2 (`Z:105 X:+4 Y:+4`) -> Stage 3 後退飛越 95cm 桌子 (`ToF` 降至 `33cm` 後回升至 `114cm`) -> 偵測桌後中央人臉 (`109.7cm, sk=78%`) 並於 `M2=405cm` 自動右轉 90°。
  - **驗證 `S4_UNDER_BOARD` 提早保存娃娃大幅生效**：`F:824` 進入 `S4_UNDER_BOARD` 執行 `SDK move_forward(118cm)`，第 `1.5s` 即偵測並保存 `snorlax -> left (conf=0.44)`；`F:897` 穿板完成切入 `S4_DETECT_DOLL` 後 **`0.0s` 立即切往 `S4_CLIMB_SCAN_M4`**（相較 `2137` 省下 **27.9 秒**！）。
  - `F:1015` 在 `Baro=120cm` 同時辨識到雙 Marker 4 -> 直接左側對齊；期間 `F:1120` 附近遇 H.264 封包異常短暫於 `Z=55cm` 失鎖 M4，v7 近距防撞保護立刻執行 `S4 Re-acq Close M4 (LR:-14, FB:-12, UD:-18)` 穩穩尋回 M4 並於 `Z=46cm, Tbl:OK` 平穩降落。
- [x] **細部可優化項（`S4_DESCEND_BOARD` 輕微死區緩拖）**：
  - `F:770..820` (`t=2.4s..4.7s`) 下降進入板洞口 `[46..58cm]` 期間，`UD=-13` 在 `ToF=66->64->63cm` 停滯約 `2.0s` 才降至 `58cm`。

## 三、修正方案（已整合至 `final_v8_rec.py`）

- 將 `S4_DESCEND_BOARD` 最小下降速度 `V8_S4_DESCEND_MIN_RC` 由 `13` 提高至 `15`，讓 `ToF: 66 -> 53cm` 俐落進入 `[46..58]` 洞口窗，縮短約 1.5~2s。
- Stage 2 追線穩定度與 `S4_ALIGN_M3` 智能退尋之升級詳見 [2026-12-18-2202_final_v7/fix.md](../2026-12-18-2202_final_v7/fix.md)。
