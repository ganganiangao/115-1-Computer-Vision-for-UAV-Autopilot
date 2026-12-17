# Final 飛行實驗記錄與除錯報告 (`2026-12-17-2059_final_v3`)

- **建立時間**：`2026-12-17 20:59:28`
- **實驗名稱**：`final_v3`
- **總影格數**：`4780` 幀（掉幀：`0`，時長：`178.4s`）
- **牆面路線 (Stage 2)**：`snorlax`
- **降落娃娃 (Stage 4)**：`未鎖定`
- **錄影檔**：`run_final_v3_20261217_205928.mp4`
- **遙測檔**：`run_final_v3_20261217_205928.csv`
- **終端日誌**：`run_final_v3_20261217_205928_terminal.log`

---

## 一、自動記錄之狀態切換時間軸

| 幀號 | 時間 (s) | 模式 | 狀態 | 備註 |
|---|---|---|---|---|
| `F:1` | `9.01s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (4.1s/12s) |
| `F:258` | `17.69s` | `FLYING` | `S1_CLIMB_BOARD` | S1 Face Triggered (121cm<=140cm) -> Climb 210cm! |
| `F:359` | `21.35s` | `FLYING` | `S1_CROSS_BOARD` | S1 Climbing Board: Alt=213cm / 210cm (3.7s) |
| `F:483` | `25.56s` | `FLYING` | `S1_DESCEND_SCAN_DOLL` | S1 Crossing Board [PRE-BOARD] (4.2s) / M1:Z=316 |
| `F:730` | `34.75s` | `FLYING` | `S1_ALIGN_M1` | S1 Descend & Scan Doll [ACTIVE] Alt:76->68cm / Votes:{'snorlax': 0, 'gingerbread': 3} / Route:gingerbread |
| `F:963` | `42.85s` | `FLYING` | `S2_WALL_TRACK` | S1 Align M1 Z:102 X:+1 Y:-8 Yaw:-1 (6/6) / Route:gingerbread |
| `F:2975` | `115.77s` | `HOLD` | `S2_ALIGN_M2` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |
| `F:3036` | `117.81s` | `HOLD` | `S3_BACKUP_FACE` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |
| `F:3307` | `127.02s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (0.0s/12s) |
| `F:3366` | `129.07s` | `IDLE` | `S1_CLIMB_BOARD` | S1 Climbing Board: Alt=0cm / 210cm (0.0s) |
| `F:3376` | `129.40s` | `IDLE` | `S1_CROSS_BOARD` | S1 Crossing Board [DIP->CLR(0/4)] (0.0s) / M1:none |
| `F:3392` | `129.93s` | `IDLE` | `S1_DESCEND_SCAN_DOLL` | S1 Descend & Scan Doll [ACTIVE] Alt:0->68cm / Votes:{'snorlax': 0, 'gingerbread': 0} / Route:? |
| `F:3431` | `131.26s` | `IDLE` | `S1_ALIGN_M1` | S1 Re-acquiring M1 (1/60) Alt:0cm / lastY:-20 / Route:None |
| `F:3461` | `132.25s` | `IDLE` | `S2_WALL_TRACK` | CENTER |
| `F:3599` | `137.02s` | `IDLE` | `S2_ALIGN_M2` | S2 Re-acquiring M2 (1/40) |
| `F:3717` | `141.08s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (0.1s/12s) |
| `F:4295` | `160.59s` | `HOLD` | `S1_CLIMB_BOARD` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |
| `F:4304` | `160.91s` | `HOLD` | `S1_CROSS_BOARD` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |
| `F:4312` | `161.23s` | `HOLD` | `S1_DESCEND_SCAN_DOLL` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |
| `F:4324` | `161.67s` | `HOLD` | `S1_ALIGN_M1` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |
| `F:4346` | `162.90s` | `HOLD` | `S2_WALL_TRACK` | SEARCHING ENTRY LINE - HOVER |
| `F:4367` | `164.19s` | `HOLD` | `S2_ALIGN_M2` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |

---

## 二、問題現象與影格證據（賽後除錯填寫）

- [ ] Stage 1（人臉偵測距離、飛越板子高度、Marker 1 與娃娃辨識）
- [ ] Stage 2（牆面追線速度、岔口辨識、銳角過彎、離牆距離）
- [ ] Stage 3（後退飛越桌子、人臉觸發下降時機與低空高度）
- [ ] Stage 4（右轉 90°、鑽板子下方、辨識娃娃、多 Marker 3 選擇與降落）

## 三、修正方案（下一版調整項）

- （待依本次錄影與 CSV 分析後填入）
