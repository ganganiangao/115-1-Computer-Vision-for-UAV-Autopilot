# Final 飛行實驗記錄與除錯報告 (`2026-12-17-2121_final_v3`)

- **建立時間**：`2026-12-17 21:21:26`
- **實驗名稱**：`final_v3`
- **總影格數**：`9493` 幀（掉幀：`0`，時長：`340.4s`）
- **牆面路線 (Stage 2)**：`snorlax`
- **降落娃娃 (Stage 4)**：`gingerbread`
- **錄影檔**：`run_final_v3_20261217_212126.mp4`
- **遙測檔**：`run_final_v3_20261217_212126.csv`
- **終端日誌**：`run_final_v3_20261217_212126_terminal.log`

---

## 一、自動記錄之狀態切換時間軸

| 幀號 | 時間 (s) | 模式 | 狀態 | 備註 |
|---|---|---|---|---|
| `F:1` | `9.20s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (4.1s/12s) |
| `F:672` | `32.05s` | `IDLE` | `S1_CLIMB_BOARD` | S1 Climbing Board: Alt=0cm / 210cm (0.0s) |
| `F:687` | `32.59s` | `IDLE` | `S1_CROSS_BOARD` | S1 Crossing Board [DIP->CLR(0/4)] (0.0s) / M1:none |
| `F:701` | `33.06s` | `IDLE` | `S1_DESCEND_SCAN_DOLL` | S1 Descend & Scan Doll [ACTIVE] Alt:0->68cm / Votes:{'snorlax': 0, 'gingerbread': 0} / Route:? |
| `F:715` | `33.62s` | `IDLE` | `S1_ALIGN_M1` | S1 Re-acquiring M1 (1/60) Alt:0cm / lastY:-20 / Route:None |
| `F:724` | `34.36s` | `IDLE` | `S2_WALL_TRACK` | TRACE SLOW |
| `F:733` | `34.95s` | `IDLE` | `S2_ALIGN_M2` | S2 Align M2 Z:124 X:-7 Y:+9 (0/6) |
| `F:1004` | `44.19s` | `IDLE` | `S3_BACKUP_FACE` | S3 Backing 300cm Over Table (0.0s) / Face:none / H:0 ToF:10 |
| `F:1221` | `51.51s` | `IDLE` | `S4_ROTATE_90` | S4 Rotate CW 90: Curr=32 -> Target=122 (Err=+90, 0/6) |
| `F:2062` | `80.10s` | `IDLE` | `S4_ALIGN_M3` | S4 Searching Board M3 (0.0s) / IDs:[] |
| `F:2247` | `86.47s` | `IDLE` | `S4_DESCEND_BOARD` | S4 Descending Under Board: ToF=10cm / 56cm (1/5) |
| `F:2408` | `91.85s` | `IDLE` | `S4_UNDER_BOARD` | S4 Flying Under Board (0.0s/2.4s) / ToF:10cm / Doll:? |
| `F:2468` | `93.89s` | `IDLE` | `S4_DETECT_DOLL` | S4 Detecting Doll (0.0s) / Votes:{'snorlax': 0, 'gingerbread': 0} / M4x0 / Alt:0cm |
| `F:3618` | `132.92s` | `IDLE` | `S4_APPROACH_M4` | S4 Shifting to RIGHT Lane (0.0s/1.1s) / M4x0 |
| `F:4295` | `156.07s` | `IDLE` | `MISSION_DONE` | MISSION COMPLETE! Wall:snorlax / S4:gingerbread (right) |
| `F:4509` | `163.43s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (0.0s/12s) |
| `F:4573` | `165.54s` | `IDLE` | `S1_CLIMB_BOARD` | S1 Climbing Board: Alt=0cm / 210cm (0.0s) |
| `F:4598` | `166.41s` | `IDLE` | `S1_CROSS_BOARD` | S1 Crossing Board [DIP->CLR(0/4)] (0.0s) / M1:none |
| `F:4622` | `167.26s` | `IDLE` | `S1_DESCEND_SCAN_DOLL` | S1 Descend & Scan Doll [ACTIVE] Alt:0->68cm / Votes:{'snorlax': 0, 'gingerbread': 0} / Route:? |
| `F:4686` | `169.38s` | `IDLE` | `S1_CROSS_BOARD` | S1 Crossing Board [DIP->CLR(0/4)] (0.0s) / M1:none |
| `F:4733` | `171.38s` | `IDLE` | `S1_DESCEND_SCAN_DOLL` | S1 Descend & Scan Doll [ACTIVE] Alt:0->68cm / Votes:{'snorlax': 0, 'gingerbread': 0} / Route:? |
| `F:4754` | `172.09s` | `IDLE` | `S1_ALIGN_M1` | S1 Re-acquiring M1 (1/60) Alt:0cm / lastY:-20 / Route:None |
| `F:4792` | `173.61s` | `IDLE` | `S2_WALL_TRACK` | SEARCHING ENTRY LINE - HOVER |
| `F:4801` | `174.25s` | `IDLE` | `S1_ALIGN_M1` | S1 Re-acquiring M1 (1/60) Alt:0cm / lastY:-20 / Route:snorlax |
| `F:4807` | `174.58s` | `IDLE` | `S1_DESCEND_SCAN_DOLL` | S1 Descend & Scan Doll [ACTIVE] Alt:0->68cm / Votes:{'snorlax': 0, 'gingerbread': 0} / Route:snorlax |
| `F:4833` | `175.45s` | `IDLE` | `S1_CROSS_BOARD` | S1 Crossing Board [DIP->CLR(0/4)] (0.0s) / M1:none |
| `F:4840` | `175.68s` | `IDLE` | `S1_DESCEND_SCAN_DOLL` | S1 Descend & Scan Doll [ACTIVE] Alt:0->68cm / Votes:{'snorlax': 0, 'gingerbread': 0} / Route:snorlax |
| `F:8956` | `321.95s` | `IDLE` | `S1_ALIGN_M1` | S1 Re-acquiring M1 (1/60) Alt:0cm / lastY:+44 / Route:snorlax |
| `F:9069` | `325.86s` | `IDLE` | `S1_DESCEND_SCAN_DOLL` | S1 Descend & Scan Doll [ACTIVE] Alt:0->68cm / Votes:{'snorlax': 0, 'gingerbread': 0} / Route:snorlax |
| `F:9092` | `326.62s` | `IDLE` | `S1_CROSS_BOARD` | S1 Crossing Board [DIP->CLR(0/4)] (0.0s) / M1:none |
| `F:9134` | `328.03s` | `IDLE` | `S1_DESCEND_SCAN_DOLL` | S1 Descend & Scan Doll [ACTIVE] Alt:0->68cm / Votes:{'snorlax': 0, 'gingerbread': 0} / Route:snorlax |

---

## 二、問題現象與影格證據（賽後除錯填寫）

- [ ] Stage 1（人臉偵測距離、飛越板子高度、Marker 1 與娃娃辨識）
- [ ] Stage 2（牆面追線速度、岔口辨識、銳角過彎、離牆距離）
- [ ] Stage 3（後退飛越桌子、人臉觸發下降時機與低空高度）
- [ ] Stage 4（右轉 90°、鑽板子下方、辨識娃娃、多 Marker 3 選擇與降落）

## 三、修正方案（下一版調整項）

- （待依本次錄影與 CSV 分析後填入）
