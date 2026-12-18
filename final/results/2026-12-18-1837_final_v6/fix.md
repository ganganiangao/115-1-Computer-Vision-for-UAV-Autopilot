# Final 飛行實驗記錄與除錯報告 (`2026-12-18-1837_final_v6`)

- **建立時間**：`2026-12-18 18:37:48`
- **實驗名稱**：`final_v6`
- **總影格數**：`581` 幀（掉幀：`0`，時長：`32.2s`）
- **牆面路線 (Stage 2)**：`未鎖定`
- **降落娃娃 (Stage 4)**：`未鎖定`
- **錄影檔**：`run_final_v6_20261218_183748.mp4`
- **遙測檔**：`run_final_v6_20261218_183748.csv`
- **終端日誌**：`run_final_v6_20261218_183748_terminal.log`

---

## 一、自動記錄之狀態切換時間軸

| 幀號 | 時間 (s) | 模式 | 狀態 | 備註 |
|---|---|---|---|---|
| `F:1` | `11.01s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (4.3s/12s) |
| `F:451` | `27.60s` | `HOLD` | `S1_CLIMB_BOARD` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |

### 手動操作

| 幀號 | 按鍵 | 動作 | 當時狀態 |
|---|---|---|---|
| `F:179` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:231` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:267` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:270` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:274` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:280` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:290` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:293` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:317` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:320` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:322` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:325` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:328` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:331` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:335` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:337` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:341` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:344` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:347` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:349` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:353` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:355` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:359` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:361` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:365` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:368` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:371` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:374` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:377` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:399` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:403` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:407` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:410` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:413` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:417` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:419` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:422` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:425` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:429` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:431` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:449` | `2` | 降落 | `S1_SEARCH_FACE` |
| `F:452` | `2` | 降落 | `S1_CLIMB_BOARD` |
| `F:455` | `2` | 降落 | `S1_CLIMB_BOARD` |
| `F:458` | `2` | 降落 | `S1_CLIMB_BOARD` |
| `F:462` | `2` | 降落 | `S1_CLIMB_BOARD` |
| `F:465` | `2` | 降落 | `S1_CLIMB_BOARD` |
| `F:468` | `2` | 降落 | `S1_CLIMB_BOARD` |
| `F:581` | `ESC` | ESC 緊急降落 | `S1_CLIMB_BOARD` |

---

## 二、問題現象與影格證據（賽後除錯填寫）

- [ ] Stage 1（人臉偵測距離、飛越板子高度、Marker 1 與娃娃辨識）
- [ ] Stage 2（牆面追線速度、岔口辨識、銳角過彎、離牆距離）
- [ ] Stage 3（後退飛越桌子、Marker 2 離牆 400cm 測距與人臉確認）
- [ ] Stage 4（右轉 90°、對齊 Marker 3、ToF 53cm 鑽板下、辨識娃娃、雙 Marker 4 選擇與桌中降落）

## 三、修正方案（下一版調整項）

- （待依本次錄影與 CSV 分析後填入）
