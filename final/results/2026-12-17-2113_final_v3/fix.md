# Final 飛行實驗記錄與除錯報告 (`2026-12-17-2113_final_v3`)

- **建立時間**：`2026-12-17 21:13:51`
- **實驗名稱**：`final_v3`
- **總影格數**：`4323` 幀（掉幀：`0`，時長：`158.5s`）
- **牆面路線 (Stage 2)**：`snorlax`
- **降落娃娃 (Stage 4)**：`gingerbread`
- **錄影檔**：`run_final_v3_20261217_211351.mp4`
- **遙測檔**：`run_final_v3_20261217_211351.csv`
- **終端日誌**：`run_final_v3_20261217_211351_terminal.log`

---

## 一、自動記錄之狀態切換時間軸

| 幀號 | 時間 (s) | 模式 | 狀態 | 備註 |
|---|---|---|---|---|
| `F:1` | `9.25s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (4.0s/12s) |
| `F:71` | `11.77s` | `IDLE` | `S1_CLIMB_BOARD` | S1 Climbing Board: Alt=0cm / 210cm (0.0s) |
| `F:82` | `12.14s` | `IDLE` | `S1_CROSS_BOARD` | S1 Crossing Board [DIP->CLR(0/4)] (0.0s) / M1:none |
| `F:93` | `12.56s` | `IDLE` | `S1_DESCEND_SCAN_DOLL` | S1 Descend & Scan Doll [ACTIVE] Alt:0->68cm / Votes:{'snorlax': 0, 'gingerbread': 0} / Route:? |
| `F:115` | `13.38s` | `IDLE` | `S1_ALIGN_M1` | S1 Re-acquiring M1 (1/60) Alt:0cm / lastY:-20 / Route:None |
| `F:142` | `14.40s` | `IDLE` | `S2_WALL_TRACK` | CENTER |
| `F:172` | `15.43s` | `IDLE` | `S2_ALIGN_M2` | S2 Re-acquiring M2 (1/40) |
| `F:231` | `17.42s` | `FLYING` | `S1_SEARCH_FACE` | S1 Searching Face... (0.0s/12s) |
| `F:784` | `36.27s` | `HOLD` | `S1_CLIMB_BOARD` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |
| `F:803` | `36.94s` | `HOLD` | `S1_CROSS_BOARD` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |
| `F:819` | `37.47s` | `HOLD` | `S1_DESCEND_SCAN_DOLL` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |
| `F:842` | `38.26s` | `HOLD` | `S1_ALIGN_M1` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |
| `F:866` | `39.05s` | `HOLD` | `S2_WALL_TRACK` | SEARCHING ENTRY LINE - HOVER |
| `F:905` | `40.37s` | `HOLD` | `S2_ALIGN_M2` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |
| `F:1170` | `49.69s` | `FLYING` | `S1_SEARCH_FACE` | S1 Searching Face... (0.0s/12s) |
| `F:1214` | `51.40s` | `FLYING` | `S1_CLIMB_BOARD` | S1 Climbing Board: Alt=52cm / 210cm (0.0s) |
| `F:1226` | `51.80s` | `FLYING` | `S1_CROSS_BOARD` | S1 Crossing Board [DIP->CLR(0/4)] (0.0s) / M1:none |
| `F:1236` | `52.16s` | `FLYING` | `S1_DESCEND_SCAN_DOLL` | S1 Descend & Scan Doll [ACTIVE] Alt:56->68cm / Votes:{'snorlax': 0, 'gingerbread': 0} / Route:? |
| `F:1246` | `52.56s` | `FLYING` | `S1_ALIGN_M1` | S1 Re-acquiring M1 (1/60) Alt:59cm / lastY:-20 / Route:None |
| `F:1259` | `53.25s` | `FLYING` | `S2_WALL_TRACK` | TRACE |
| `F:1268` | `53.71s` | `FLYING` | `S2_ALIGN_M2` | S2 Re-acquiring M2 (1/40) |
| `F:1550` | `63.26s` | `FLYING` | `S3_BACKUP_FACE` | S2 Align M2 Z:83 X:+5 Y:-1 (6/6) |
| `F:1922` | `76.31s` | `FLYING` | `S4_ROTATE_90` | S3 Backing 300cm Over Table (13.0s) / Face:none / H:140 ToF:147 |
| `F:2027` | `79.87s` | `FLYING` | `S4_ALIGN_M3` | S4 Rotate CW 90: Curr=68 -> Target=71 (Err=+3, 6/6) |
| `F:2218` | `86.37s` | `FLYING` | `S4_DESCEND_BOARD` | S4 Searching Board M3 (6.5s) / IDs:[] |
| `F:2315` | `89.67s` | `FLYING` | `S4_UNDER_BOARD` | S4 Descending Under Board: ToF=54cm / 56cm (5/5) |
| `F:2387` | `92.10s` | `FLYING` | `S4_DETECT_DOLL` | S4 Flying Under Board (2.4s/2.4s) / ToF:50cm / Doll:? |
| `F:3239` | `121.30s` | `FLYING` | `S4_APPROACH_M4` | S4 Detecting Doll (29.2s) / Votes:{'snorlax': 0, 'gingerbread': 3} / M4x0 / Alt:94cm |

---

## 二、問題現象與影格證據（賽後除錯填寫）

- [ ] Stage 1（人臉偵測距離、飛越板子高度、Marker 1 與娃娃辨識）
- [ ] Stage 2（牆面追線速度、岔口辨識、銳角過彎、離牆距離）
- [ ] Stage 3（後退飛越桌子、人臉觸發下降時機與低空高度）
- [ ] Stage 4（右轉 90°、鑽板子下方、辨識娃娃、多 Marker 3 選擇與降落）

## 三、修正方案（下一版調整項）

- （待依本次錄影與 CSV 分析後填入）
