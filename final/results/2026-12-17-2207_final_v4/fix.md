# Final 飛行實驗記錄與除錯報告 (`2026-12-17-2207_final_v4`)

- **建立時間**：`2026-12-17 22:07:52`
- **實驗名稱**：`final_v4`
- **總影格數**：`1090` 幀（掉幀：`0`，時長：`47.0s`）
- **牆面路線 (Stage 2)**：`snorlax`
- **降落娃娃 (Stage 4)**：`snorlax`
- **錄影檔**：`run_final_v4_20261217_220752.mp4`
- **遙測檔**：`run_final_v4_20261217_220752.csv`
- **終端日誌**：`run_final_v4_20261217_220752_terminal.log`

---

## 一、自動記錄之狀態切換時間軸

| 幀號 | 時間 (s) | 模式 | 狀態 | 備註 |
|---|---|---|---|---|
| `F:1` | `9.30s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (4.1s/12s) |
| `F:105` | `12.88s` | `IDLE` | `S1_CLIMB_BOARD` | S1 Climbing Board: Alt=0cm / 210cm (0.0s) |
| `F:114` | `13.18s` | `IDLE` | `S1_CROSS_BOARD` | S1 Crossing Board [DIP->CLR(0/4)] (0.0s) / M1:none |
| `F:121` | `13.42s` | `IDLE` | `S1_DESCEND_SCAN_DOLL` | S1 Descend & Scan Doll [ACTIVE] Alt:0->68cm / Votes:{'snorlax': 0, 'gingerbread': 0} / Route:? |
| `F:125` | `13.59s` | `IDLE` | `S1_ALIGN_M1` | S1 Re-acquiring M1 (1/60) Alt:0cm / lastY:-20 / Route:None |
| `F:127` | `13.69s` | `IDLE` | `S2_WALL_TRACK` | UNKNOWN FORK - HOVER |
| `F:130` | `13.77s` | `IDLE` | `S2_ALIGN_M2` | S2 Re-acquiring M2 (1/40) |
| `F:143` | `14.21s` | `IDLE` | `S3_BACKUP_FACE` | S3 Backing 300cm Over Table (0.0s) / Face:none / H:0 ToF:10 |
| `F:147` | `14.36s` | `IDLE` | `S4_ROTATE_90` | S4 Rotate CW 90: Curr=51 -> Target=141 (Err=+90, 0/6) |
| `F:202` | `16.22s` | `IDLE` | `S4_ALIGN_M3` | S4 Searching Board M3 (0.0s) / IDs:[] |
| `F:232` | `17.25s` | `IDLE` | `S4_DESCEND_BOARD` | S4 Descending Under Board: ToF=10cm / 56cm (1/5) |
| `F:267` | `18.41s` | `IDLE` | `S4_UNDER_BOARD` | S4 Flying Under Board (0.0s/2.4s) / ToF:10cm / Doll:? |
| `F:383` | `22.28s` | `IDLE` | `S4_DETECT_DOLL` | S4 Detecting Doll (0.0s) / Votes:{'snorlax': 0, 'gingerbread': 0} / M4x0 / Baro:10cm |
| `F:486` | `25.81s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (0.0s/12s) |
| `F:505` | `26.43s` | `IDLE` | `S1_CLIMB_BOARD` | S1 Climbing Board: Alt=0cm / 210cm (0.0s) |
| `F:507` | `26.52s` | `IDLE` | `S1_CROSS_BOARD` | S1 Crossing Board [DIP->CLR(0/4)] (0.0s) / M1:none |
| `F:509` | `26.60s` | `IDLE` | `S1_DESCEND_SCAN_DOLL` | S1 Descend & Scan Doll [ACTIVE] Alt:0->68cm / Votes:{'snorlax': 0, 'gingerbread': 0} / Route:? |
| `F:513` | `26.76s` | `IDLE` | `S1_ALIGN_M1` | S1 Re-acquiring M1 (1/60) Alt:10cm / lastY:-20 / Route:None |
| `F:515` | `26.83s` | `IDLE` | `S2_WALL_TRACK` | TRACE |
| `F:518` | `26.91s` | `IDLE` | `S2_ALIGN_M2` | S2 Re-acquiring M2 (1/40) |
| `F:521` | `27.01s` | `IDLE` | `S3_BACKUP_FACE` | S3 Backing 300cm Over Table (0.0s) / Face:none / H:20 ToF:38 |
| `F:525` | `27.12s` | `IDLE` | `S4_ROTATE_90` | S4 Rotate CW 90: Curr=54 -> Target=144 (Err=+90, 0/6) |
| `F:526` | `27.16s` | `IDLE` | `S4_ALIGN_M3` | S4 Searching Board M3 (0.0s) / IDs:[] |
| `F:532` | `27.35s` | `IDLE` | `S4_DESCEND_BOARD` | S4 Descending Under Board: ToF=63cm / 56cm (0/5) |
| `F:535` | `27.49s` | `IDLE` | `S4_UNDER_BOARD` | S4 Flying Under Board (0.0s/2.4s) / ToF:67cm / Doll:? |
| `F:553` | `28.09s` | `IDLE` | `S4_DETECT_DOLL` | S4 Detecting Doll (0.0s) / Votes:{'snorlax': 0, 'gingerbread': 0} / M4x0 / Baro:60cm |
| `F:622` | `30.49s` | `FLYING` | `S4_APPROACH_M4` | S4 Detecting Doll (0.0s) / Votes:{'snorlax': 3, 'gingerbread': 0} / M4x0 / Baro:70cm |
| `F:737` | `34.38s` | `FLYING` | `MISSION_DONE` | MISSION COMPLETE! Wall:snorlax / S4:snorlax (left) |

---

## 二、問題現象與影格證據（賽後除錯填寫）

- [ ] Stage 1（人臉偵測距離、飛越板子高度、Marker 1 與娃娃辨識）
- [ ] Stage 2（牆面追線速度、岔口辨識、銳角過彎、離牆距離）
- [ ] Stage 3（後退飛越桌子、人臉觸發下降時機與低空高度）
- [ ] Stage 4（右轉 90°、鑽板子下方、辨識娃娃、多 Marker 3 選擇與降落）

## 三、修正方案（下一版調整項）

- （待依本次錄影與 CSV 分析後填入）
