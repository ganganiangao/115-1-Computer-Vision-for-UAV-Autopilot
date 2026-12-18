# Final 飛行實驗記錄與除錯報告 (`2026-12-17-2154_final_v4`)

- **建立時間**：`2026-12-17 21:54:43`
- **實驗名稱**：`final_v4`
- **總影格數**：`5614` 幀（掉幀：`0`，時長：`208.5s`）
- **牆面路線 (Stage 2)**：`gingerbread`
- **降落娃娃 (Stage 4)**：`gingerbread`
- **錄影檔**：`run_final_v4_20261217_215443.mp4`
- **遙測檔**：`run_final_v4_20261217_215443.csv`
- **終端日誌**：`run_final_v4_20261217_215443_terminal.log`

---

## 一、自動記錄之狀態切換時間軸

| 幀號 | 時間 (s) | 模式 | 狀態 | 備註 |
|---|---|---|---|---|
| `F:1` | `9.51s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (4.1s/12s) |
| `F:268` | `18.51s` | `FLYING` | `S1_CLIMB_BOARD` | S1 Face Triggered (139cm<=140cm) -> Climb 210cm! |
| `F:346` | `21.08s` | `FLYING` | `S1_CROSS_BOARD` | S1 Climbing Board: Alt=211cm / 210cm (2.6s) |
| `F:469` | `25.30s` | `FLYING` | `S1_DESCEND_SCAN_DOLL` | S1 Crossing Board [PRE-BOARD] (4.2s) / M1:none |
| `F:2248` | `85.69s` | `FLYING` | `S1_ALIGN_M1` | S1 Descend & Scan Doll [ACTIVE] Alt:106->68cm / Votes:{'snorlax': 0, 'gingerbread': 3} / Route:gingerbread |
| `F:2310` | `89.73s` | `FLYING` | `S2_WALL_TRACK` | TRACE SLOW |
| `F:2365` | `92.59s` | `FLYING` | `S1_ALIGN_M1` | S1 Align M1 [Y-PRIO] Z:226 X:-33 Y:+71 Yaw:-6 (0/6) / Route:gingerbread |
| `F:2467` | `99.25s` | `FLYING` | `S2_WALL_TRACK` | S1 Align M1 Z:93 X:+3 Y:-5 Yaw:-5 (6/6) / Route:gingerbread |
| `F:2533` | `103.27s` | `FLYING` | `S2_ALIGN_M2` | S2 Re-acquiring M2 (1/40) |
| `F:2822` | `113.10s` | `FLYING` | `S3_BACKUP_FACE` | S2 Align M2 Z:90 X:+7 Y:-4 (6/6) |
| `F:3086` | `122.14s` | `FLYING` | `S4_ROTATE_90` | S3 Backing 300cm Over Table (9.0s) / Face:179cm / H:110 ToF:146 |
| `F:3220` | `126.68s` | `FLYING` | `S4_ALIGN_M3` | S4 Rotate CW 90: Curr=175 -> Target=179 (Err=+4, 6/6) |
| `F:3356` | `131.33s` | `FLYING` | `S4_DESCEND_BOARD` | S4 Align Board M3 Z:119 X:-11 Yaw:-4 (4/4) |
| `F:3479` | `135.85s` | `FLYING` | `S4_UNDER_BOARD` | S4 Descending Under Board: ToF=72cm / 56cm (0/5) |
| `F:3550` | `138.28s` | `FLYING` | `S4_DETECT_DOLL` | S4 Flying Under Board (2.4s/2.4s) / ToF:67cm / Doll:? |
| `F:4449` | `168.89s` | `FLYING` | `S4_APPROACH_M4` | S4 Detecting Doll (30.6s) / Votes:{'snorlax': 0, 'gingerbread': 3} / M4x0 / Baro:90cm |
| `F:5384` | `200.52s` | `HOLD` | `MISSION_DONE` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |

---

## 二、問題現象與影格證據（賽後除錯填寫）

- [ ] Stage 1（人臉偵測距離、飛越板子高度、Marker 1 與娃娃辨識）
- [ ] Stage 2（牆面追線速度、岔口辨識、銳角過彎、離牆距離）
- [ ] Stage 3（後退飛越桌子、人臉觸發下降時機與低空高度）
- [ ] Stage 4（右轉 90°、鑽板子下方、辨識娃娃、多 Marker 3 選擇與降落）

## 三、修正方案（下一版調整項）

- （待依本次錄影與 CSV 分析後填入）
