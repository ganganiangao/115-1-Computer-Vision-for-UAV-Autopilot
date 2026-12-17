# Final 飛行實驗記錄與除錯報告 (`2026-12-17-2104_final_v3`)

- **建立時間**：`2026-12-17 21:04:07`
- **實驗名稱**：`final_v3`
- **總影格數**：`1889` 幀（掉幀：`0`，時長：`76.4s`）
- **牆面路線 (Stage 2)**：`snorlax`
- **降落娃娃 (Stage 4)**：`未鎖定`
- **錄影檔**：`run_final_v3_20261217_210407.mp4`
- **遙測檔**：`run_final_v3_20261217_210407.csv`
- **終端日誌**：`run_final_v3_20261217_210407_terminal.log`

---

## 一、自動記錄之狀態切換時間軸

| 幀號 | 時間 (s) | 模式 | 狀態 | 備註 |
|---|---|---|---|---|
| `F:1` | `9.09s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (4.0s/12s) |
| `F:181` | `15.22s` | `IDLE` | `S1_CLIMB_BOARD` | S1 Climbing Board: Alt=81cm / 210cm (0.0s) |
| `F:193` | `15.61s` | `FLYING` | `S1_CROSS_BOARD` | S1 Crossing Board [DIP->CLR(0/4)] (0.0s) / M1:none |
| `F:211` | `16.25s` | `FLYING` | `S1_DESCEND_SCAN_DOLL` | S1 Descend & Scan Doll [ACTIVE] Alt:77->68cm / Votes:{'snorlax': 0, 'gingerbread': 0} / Route:? |
| `F:226` | `16.79s` | `FLYING` | `S1_ALIGN_M1` | S1 Re-acquiring M1 (1/60) Alt:78cm / lastY:-20 / Route:None |
| `F:262` | `18.34s` | `FLYING` | `S2_WALL_TRACK` | CENTER |
| `F:402` | `24.98s` | `FLYING` | `S2_ALIGN_M2` | S2 Align M2 Z:633 X:-53 Y:+144 (0/6) |
| `F:962` | `43.72s` | `FLYING` | `S3_BACKUP_FACE` | S2 Align M2 Z:84 X:-4 Y:-9 (6/6) |
| `F:1346` | `56.77s` | `FLYING` | `S4_ROTATE_90` | S3 Backing 300cm Over Table (13.0s) / Face:none / H:120 ToF:133 |
| `F:1466` | `60.78s` | `FLYING` | `S4_ALIGN_M3` | S4 Rotate CW 90: Curr=83 -> Target=87 (Err=+4, 6/6) |
| `F:1660` | `67.29s` | `FLYING` | `S4_DESCEND_BOARD` | S4 Searching Board M3 (6.5s) / IDs:[] |
| `F:1731` | `69.82s` | `HOLD` | `S4_UNDER_BOARD` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |

---

## 二、問題現象與影格證據（賽後除錯填寫）

- [ ] Stage 1（人臉偵測距離、飛越板子高度、Marker 1 與娃娃辨識）
- [ ] Stage 2（牆面追線速度、岔口辨識、銳角過彎、離牆距離）
- [ ] Stage 3（後退飛越桌子、人臉觸發下降時機與低空高度）
- [ ] Stage 4（右轉 90°、鑽板子下方、辨識娃娃、多 Marker 3 選擇與降落）

## 三、修正方案（下一版調整項）

- （待依本次錄影與 CSV 分析後填入）
