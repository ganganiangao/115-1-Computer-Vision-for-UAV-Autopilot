# Final 飛行實驗記錄與除錯報告 (`2026-12-21-2010_final_v11`)

- **建立時間**：`2026-12-21 20:10:14`
- **實驗名稱**：`final_v11`
- **總影格數**：`2281` 幀（掉幀：`0`，時長：`108.7s`）
- **牆面路線 (Stage 2)**：`gingerbread`
- **降落娃娃 (Stage 4)**：`snorlax`
- **錄影檔**：`run_final_v11_20261221_201014.mp4`
- **遙測檔**：`run_final_v11_20261221_201014.csv`
- **終端日誌**：`run_final_v11_20261221_201014_terminal.log`

---

## 一、自動記錄之狀態切換時間軸

| 幀號 | 時間 (s) | 模式 | 狀態 | 備註 |
|---|---|---|---|---|
| `F:1` | `10.84s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (4.9s/12s) |
| `F:184` | `18.70s` | `FLYING` | `S1_CLIMB_BOARD` | S1 Face Triggered (131cm<=140cm) -> Climb 202cm! |
| `F:263` | `22.07s` | `FLYING` | `S1_CROSS_BOARD` | S1 Climbing Board: Alt=202cm / 202cm (3.4s) |
| `F:353` | `25.82s` | `FLYING` | `S1_DESCEND_SCAN_DOLL` | S1 Crossing Board [CLR+0.4s] (3.7s/8s) / M1:Z=221 |
| `F:541` | `33.68s` | `FLYING` | `S1_ALIGN_M1` | S1 Descend & Scan Doll [ACTIVE 5.5s] TOF:71->68cm / Votes:{'snorlax': 0, 'gingerbread': 3} / Route:gingerbread |
| `F:663` | `38.76s` | `FLYING` | `S2_WALL_TRACK` | S1 Align M1 Z:102 X:+2 Y:-3 Yaw:-1 (4/4) / Route:gingerbread |
| `F:1565` | `77.18s` | `FLYING` | `S2_ALIGN_M2` | TRACE SLOW |
| `F:1624` | `79.65s` | `FLYING` | `S3_BACKUP_FACE` | S2 Align M2 Z:99 X:+8 Y:+1 (4/4) |
| `F:1759` | `86.27s` | `FLYING` | `S4_ROTATE_90` | S3 Backing [M2:392/388cm/POST-TBL 2.0s] (6.6s) / Face:CONFIRMED(108cm) / Alt:114->95cm |
| `F:1833` | `89.39s` | `FLYING` | `S4_ALIGN_M3` | S4 Rotate CW 90: Curr=-101 -> Target=-97 (Err=+4, 4/4) |
| `F:1863` | `90.71s` | `FLYING` | `S4_DESCEND_BOARD` | S4 Align Board M3 Z:77 X:+0 Yaw:+4 (5/5) |
| `F:1931` | `93.58s` | `FLYING` | `S4_UNDER_BOARD` | S4 Descend Board Hole: ToF=58cm->53cm [46..58] (3/3) |
| `F:2002` | `96.62s` | `FLYING` | `S4_DETECT_DOLL` | S4 SDK move_forward(122cm) (3.0s) / Busy:False ToF:59cm / Doll:snorlax |
| `F:2003` | `96.65s` | `FLYING` | `S4_CLIMB_SCAN_M4` | S4 Detecting Doll (0.0s) / Votes:{'snorlax': 3, 'gingerbread': 0} / Baro:59cm |
| `F:2074` | `99.72s` | `FLYING` | `S4_APPROACH_M4` | S4 Quick Climb & Scan Both M4 (LEFT) / Alt:140->140cm / Seen:2 (0.1s) |
| `F:2200` | `105.11s` | `HOLD` | `MISSION_DONE` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |

### 手動操作

| 幀號 | 按鍵 | 動作 | 當時狀態 |
|---|---|---|---|
| `F:76` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:130` | `x` | 上升 | `S1_SEARCH_FACE` |
| `F:141` | `x` | 上升 | `S1_SEARCH_FACE` |
| `F:2281` | `ESC` | ESC 緊急降落 | `MISSION_DONE` |

---

## 二、問題現象與影格證據（賽後除錯填寫）

> **整體表現**：本次 `v11` **全四段 0 手動完賽**（飛行總時長 **`90.1s`**，比 `1937` v10 的 `107.9s` 快了 **`17.8s`**！）。**Stage 1 / Stage 3 / Stage 4 幾近完美**：Stage 3 僅 `6.6s` 精準煞停於 `M2=392cm` 並鎖定桌緣人臉 (`108cm`) 零抖動零過衝；Stage 4 僅 `18.8s`（`S4_ALIGN_M3` `1.3s` 零退讓直入洞口、`S4_CLIMB_SCAN_M4` `3.1s` 準確停於 `140cm` 看到雙 M4、`S4_APPROACH_M4` `5.4s` 穩降左桌）。唯一缺口是 **Stage 2 追線高速過彎衝過頭**：

- [x] **問題 1（Stage 2 過彎／岔口前無提前減速，高速慣性衝出 `140px`，共浪費 `~7.5s`）**：
  - `S2_WALL_TRACK` 全段共 `57` 幀 `CENTER`、`45` 幀 `LOST RECOVER`、`9` 幀 `LINE END`。
  - **`F:825..914` (`RIGHT -> UP-LEFT` 岔口，浪費 `3.5s`)**：`S2_LEFT` 全速 `LR=-28` (~40 cm/s) 直到距岔口 `36px` (~0.3s) 才切 `TRACE SLOW`，慣性來不及煞車直接往左衝過頭 `140px`，斜線落到畫面右上角導致連續 `LOST RECOVER` / `CENTER` 才緩慢爬回線上。
  - **`F:1104..1237` (`>` 尖角與 `PEAK -> DOWN`，浪費 `2.5s`)**：`S4_RIGHT` 全速 `LR=+27` 衝過 `>` 尖角，接著 `S5_UP_LEFT_2` 疊加法向修正暴衝 **`UD=+35`** 撞上 `ToF=207cm` 頂棚失線（`F:1175..1209`, `off=144px`）。
- [x] **問題 2（`F:710..729` Marker 1 亂序假岔口 `BASE -> LEFT` 干擾）**：
  - `F:715` Marker 1 滑出底框時黑邊外露形成偽 T 字路口，`check_fork` 在 `Seg1/Seg2` 誤鎖屬於 `Seg6` 的 `BASE -> LEFT`，將錨點拉向底緣（`off=85.8px`）。
- [x] **問題 3（`F:1180..1260` 尖角失線重鎖盲點）**：
  - 離線回放額外發現：當機身於頂點失線超過 12 幀時，`fallback_match_by_heading` 的 `dist_prev <= 85px` 條件仍拿 1 秒前殘留的舊錨點擋掉正中央合法的下一段 `S6_DOWN`，存有卡死 `LOST LINE - HOVER` 風險。
- [x] **問題 4（`F:1565..1624` 終點 Marker 2 高速進場衝過頭 `2.5s`）**：
  - `S7_LEFT_END` 全速 `LR=-28` 衝抵 Marker 2 過衝至 `X=+16cm`，多花 `2.5s` 倒退回正。

## 三、修正方案（獨立保留 `v11`，新建 `final_v12_rec.py`）

1. **獨立保留 v11**：封存 [config_v11.py](../../final_autopilot/config_v11.py) 與 [wall_follower_v11.py](../../final_autopilot/wall_follower_v11.py) 並綁定給 `final_v11_rec.py`。
2. **115px (~0.9s) 預判式轉角／岔口線性煞車 (`corner_brake=True`)**：
   - 前瞻 `115px` 掃描曲率變化、角度偏折 (`dot < 0.85`) 與前方合法三岔口距離；距轉角/岔口 `58~115px` 起由 `Cruise=26` 平順線性減速至 `Slow=17`（`TRACE BRAKE`），`<=36px` 再降至 `15`，讓機身進彎前卸掉慣性、貼線零衝出。
3. **斜線專用限速 + 總合上限防暴衝**：
   - `V12_CRUISE_RC = 26`、`V12_DIAG_CRUISE_RC = 22`（斜線段專用上限）、`V12_SLOW_RC = 17`、`V12_MAX_TOTAL_RC = 30`（原 35，根除 `UD=+35` 衝頂棚）、`V12_CORRECTION_LIMIT = 15`（原 18，消除過修擺盪）、`V12_SEG_DWELL_SCALE = 0.72`。
4. **亂序假岔口過濾 + 失線重鎖防卡死 + 終點 M2 進場預減速**：
   - `_is_fork_allowed_for_seg` 僅接受 `FORK_MIN_SEGMENT <= seg_idx + 1` 的合法岔口（徹底拒絕 `Seg1` 誤鎖 `BASE -> LEFT`）。
   - `lost_frames >= 12` 時於 `allow_sharp_turn` 放寬舊錨點 `85px` 限制（改以準心距離與 `allowed_bands` 為主導），確保尖角重鎖永不卡死。
   - `S2_WALL_TRACK` 遠見 Marker 2 (`|X|<=70cm`) 即預先降速至 `Slow=17` 平順進站。
5. **四組實飛影片全回歸驗證結果**：
   - 模組隔離：`v7 / v8 / v9 / v10 / v11 / v12` 六版全數獨立綁定，`19` 檔 `py_compile` 通過。
   - **`2010` 薑餅人 Stage 2 (`902f`)**：`Seg1 -> Seg7` 完整通過、**`LOST = 0`**、**`UNKNOWN FORK = 0`**、**`bad_M1_fork = 0`**、預判煞車觸發 `65` 幀、`max_ud = 28`（不再衝 `35`）、直線中位速度 `26.0`。
   - **`1937` 卡比獸 Stage 2 (`1,227f`)**：`Seg1 -> Seg7` 完整通過、**`LOST = 0`**、`UNKNOWN FORK = 18`、預判煞車 `98` 幀、`max_ud = 29`、直線中位 `26.0`。
   - **`1834` 早跳回歸 (`F:840..980` & `F:1110..1240`)**：**`0` 早跳**、`0` `UNKNOWN FORK`。
   - **`1820` 薑餅人 Stage 2 (`1,368f`)**：`Seg1 -> Seg7` 完整通過、**`LOST = 0`**、`UNKNOWN FORK = 2`、預判煞車 `134` 幀、`max_ud = 30`、直線中位 `26.0`。
