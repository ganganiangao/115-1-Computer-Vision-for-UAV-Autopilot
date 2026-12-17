# Final 飛行實驗記錄與除錯報告 (`2026-12-17-2053_final_v3`)

- **建立時間**：`2026-12-17 20:53:22`
- **實驗名稱**：`final_v3`
- **總影格數**：`1425` 幀（掉幀：`0`，時長：`69.3s`）
- **牆面路線 (Stage 2)**：`gingerbread`
- **降落娃娃 (Stage 4)**：`未鎖定`
- **錄影檔**：`run_final_v3_20261217_205322.mp4`
- **遙測檔**：`run_final_v3_20261217_205322.csv`
- **終端日誌**：`run_final_v3_20261217_205322_terminal.log`

---

## 一、自動記錄之狀態切換時間軸

| 幀號 | 時間 (s) | 模式 | 狀態 | 備註 |
|---|---|---|---|---|
| `F:1` | `9.15s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (4.2s/12s) |
| `F:263` | `18.04s` | `FLYING` | `S1_CLIMB_BOARD` | S1 Face Triggered (136cm<=140cm) -> Climb 210cm! |
| `F:342` | `20.68s` | `FLYING` | `S1_CROSS_BOARD` | S1 Climbing Board: Alt=210cm / 210cm (2.7s) |
| `F:467` | `24.91s` | `FLYING` | `S1_DESCEND_SCAN_DOLL` | S1 Crossing Board [PRE-BOARD] (4.2s) / M1:none |
| `F:845` | `37.81s` | `FLYING` | `S1_ALIGN_M1` | S1 Descend & Scan Doll [ACTIVE] Alt:132->68cm / Votes:{'snorlax': 0, 'gingerbread': 3} / Route:gingerbread |
| `F:1187` | `57.52s` | `FLYING` | `S2_WALL_TRACK` | S1 Align M1 Z:97 X:+4 Y:-0 Yaw:-0 (6/6) / Route:gingerbread |

---

## 二、問題現象與影格證據（賽後除錯填寫）

- [ ] Stage 1（人臉偵測距離、飛越板子高度、Marker 1 與娃娃辨識）
- [ ] Stage 2（牆面追線速度、岔口辨識、銳角過彎、離牆距離）
- [ ] Stage 3（後退飛越桌子、人臉觸發下降時機與低空高度）
- [ ] Stage 4（右轉 90°、鑽板子下方、辨識娃娃、多 Marker 3 選擇與降落）

## 三、修正方案（下一版調整項）

- （待依本次錄影與 CSV 分析後填入）
