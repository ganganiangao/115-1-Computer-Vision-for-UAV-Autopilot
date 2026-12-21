# Final 飛行實驗記錄與除錯報告 (`2026-12-21-1834_final_v8`)

- **建立時間**：`2026-12-21 18:34:33`
- **實驗名稱**：`final_v8`
- **總影格數**：`2499` 幀（掉幀：`0`，時長：`116.4s`）
- **牆面路線 (Stage 2)**：`gingerbread`
- **降落娃娃 (Stage 4)**：`snorlax`
- **錄影檔**：`run_final_v8_20261221_183433.mp4`
- **遙測檔**：`run_final_v8_20261221_183433.csv`
- **終端日誌**：`run_final_v8_20261221_183433_terminal.log`

---

## 一、自動記錄之狀態切換時間軸

| 幀號 | 時間 (s) | 模式 | 狀態 | 備註 |
|---|---|---|---|---|
| `F:1` | `10.39s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (5.0s/12s) |
| `F:274` | `21.81s` | `FLYING` | `S1_CLIMB_BOARD` | S1 Face Triggered (109cm<=140cm) -> Climb 210cm! |
| `F:342` | `24.74s` | `FLYING` | `S1_CROSS_BOARD` | S1 Climbing Board: Alt=204cm / 202cm (2.9s) |
| `F:454` | `29.43s` | `FLYING` | `S1_DESCEND_SCAN_DOLL` | S1 Crossing Board [CLR+0.7s] (4.7s/8s) / M1:Z=226 |
| `F:677` | `38.81s` | `FLYING` | `S1_ALIGN_M1` | S1 Descend & Scan Doll [ACTIVE 3.1s] TOF:99->68cm / Votes:{'snorlax': 0, 'gingerbread': 3} / Route:gingerbread |
| `F:762` | `42.35s` | `FLYING` | `S2_WALL_TRACK` | S1 Align M1 Z:102 X:-0 Y:+1 Yaw:-0 (6/6) / Route:gingerbread |
| `F:1866` | `89.08s` | `FLYING` | `S2_ALIGN_M2` | TRACE SLOW |
| `F:1897` | `90.33s` | `FLYING` | `S3_BACKUP_FACE` | S2 Align M2 Z:108 X:-1 Y:-6 (6/6) |
| `F:2126` | `100.07s` | `FLYING` | `S4_ROTATE_90` | S3 Backing [M2:397/395cm/POST-TBL 2.8s] (9.7s) / Face:none / H:130 ToF:146 |
| `F:2222` | `104.20s` | `FLYING` | `S4_ALIGN_M3` | S4 Rotate CW 90: Curr=69 -> Target=73 (Err=+4, 6/6) |
| `F:2226` | `104.36s` | `FLYING` | `S4_DESCEND_BOARD` | S4 Align Board M3 Z:75 X:-10 Yaw:+6 (4/4) |
| `F:2371` | `110.53s` | `FLYING` | `S4_UNDER_BOARD` | S4 Descend Board Hole: ToF=57cm->53cm [46..58] (5/5) |

### 手動操作

| 幀號 | 按鍵 | 動作 | 當時狀態 |
|---|---|---|---|
| `F:92` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:149` | `x` | 上升 | `S1_SEARCH_FACE` |
| `F:160` | `x` | 上升 | `S1_SEARCH_FACE` |
| `F:2499` | `ESC` | ESC 緊急降落 | `S4_UNDER_BOARD` |

---

## 二、問題現象與影格證據（賽後除錯填寫）

- [x] **問題 1：Stage 2 `Seg2 -> Seg3` 提前誤跳（`F:875..1005`，卡住 5.5 秒）**：
  - 影格 `F:875..890` 顯示機身才剛沿 `Seg2:S2_LEFT` 飛離 Marker 1 約 1.2s（距離真正的 `RIGHT -> UP-LEFT` 岔口 `F:1005` 還有 1.5m）。
  - `F:875` Marker 1 滑出底框 2 幀導致黑框外露，`F:879` 觸發 `RELOCK` 落在 **`S1_UP -> S2_LEFT` 的 90° 轉角上**；14px 弦切線方向約 **`-135°`**，剛好落入 `Seg3:S3_UP_LEFT_1 (-162°..-105°)` 角帶，加上 v8 將 `confirm_hits` 降至 `2` 幀，導致 **`seg_idx` 直接提前由 `Seg2` 跳到 `Seg3`**！
  - 一旦跳到 `Seg3`，水平線 `S2_LEFT (±180°)` 即被角帶禁止，機身在 `F:890..975` 一直鎖回右側 90° 轉角並往上飄，浪費 5.5 秒直到碰巧飄到 `F:1005` 真岔口才恢復。
- [x] **問題 2：Stage 2 `Seg4 -> Seg5` 嚴重早跳，直接跳過整個右側折返翼（`F:1200..1310`）**：
  - 影格 `F:1200` 機身剛抵達 `<` 尖角並切入 `Seg4:S4_RIGHT (LR:+19)`，但僅 **0.6 秒後 (`F:1215`)** 舊腳 `S3_UP_LEFT_1 (-125°)` 仍在準心下方！
  - **根本幾何陷阱**：薑餅人路線的 **`Seg3 (S3_UP_LEFT_1)` 與 `Seg5 (S5_UP_LEFT_2)` 同屬左上角帶**（卡比獸路線的 `Seg4` 與 `Seg6` 亦同屬左下角帶！）。原 v8 一進 `Seg4:S4_RIGHT` 就立刻把 `Seg5` 加進 `allowed_bands`，錨點在 `F:1215` 往回踩到舊腳 `S3_UP_LEFT_1`，2 幀即誤判進入 `Seg5`，隨後封鎖 `S4_RIGHT` 並強制往左 (`LR=-16`) 橫跨空木牆直飛 `S6_DOWN (F:1310)`，整段漏走 `S4_RIGHT` 與 `S5_UP_LEFT_2`！
- [x] **問題 3：Stage 4 `S4_UNDER_BOARD` 鑽洞擦撞右柱停機（`F:2226..2425`）**：
  - `F:2226` `S4_ALIGN_M3` 在 `X=-10cm, Yaw=+6°`（機身偏洞口右側 10cm 又順時針右偏 6°）即放行進入下降；`F:2375` 實拍顯示準心緊貼板子 B 右側黑直柱，前進 `120cm` 途中右槳擦柱觸發 Tello `error Motor stop` 墜落（所幸 `S4_UNDER_BOARD` 早存邏輯仍有正常抓到 `Snorlax`）。

## 三、修正方案（保留 `v8` 獨立封存，新建 `final_v9_rec.py`）

1. **獨立保留 v8**：封存 [config_v8.py](../../final_autopilot/config_v8.py) 與 [wall_follower_v8.py](../../final_autopilot/wall_follower_v8.py) 並綁定給 `final_v8_rec.py`。
2. **賽段最小停留鎖定 (`SEGMENT_MIN_DWELL` + `_is_next_segment_unlocked`)**：
   - 剛進入新賽段時，未達最小停留秒數與本段有效幀數前（如 `S2_LEFT: 1.8s/25f`、`S4_RIGHT & S5_RIGHT: 1.6s/24f`），`_allowed_bands` **嚴格只允許當前段**（不預先解鎖下一段，也不觸發 `follow()` 的提前切段規則），除非確認通過該段對應的真三岔口。
   - 確保進入 `S4_RIGHT`（及卡比獸 `S5_RIGHT`）後必先完全飛離 `<` 尖角與舊腳，絕不把舊腳誤認成下段！
3. **雙切線直線驗證 + 非重鎖推進 + 岔口限 `+1` 段 (`segment_guard=True`)**：
   - 切段需當前點切線 `tan` 與前方 12px 切線 `tan_fwd` 雙雙落入下一段角帶且共線 (`dot >= 0.85`)，連續確認幀數由 `2 -> 5` (`V9_SEG_CONFIRM_HITS`)，並禁止在 `RELOCK` 幀推進賽段（徹底拒絕 Marker 1 90° 轉角 `-135°` 偽斜線）。
   - 三岔口推進限定 `min_seg == self.seg_idx + 1`，徹底杜絕 `1820 F:1346` 類雜訊岔口跨段瞬移。
4. **`S4_ALIGN_M3` 洞口精準對中**：
   - 放行條件收嚴為 `|X| <= 6.5cm`（原 12）、`|Z - 90| <= 15cm`（原 18）、`|Yaw| <= 6°`（原 10）、連續 5 幀確認，避免偏心鑽板擦柱。
5. **實飛影片離線回放驗證結果**：
   - `1834 F:840..1005`（問題 1）：v9 全程穩鎖 `Seg2:S2_LEFT` (`LR=-21`)，`F:980` 前早跳 `Seg3` = **`0` 幀**。
   - `1834 F:1170..1240`（問題 2）：v9 在 `F:1200` 順暢轉進 `Seg4:S4_RIGHT` 並持續 `LR=+16..+21` 往右飛，早跳 `Seg5` = **`0` 幀**。
   - `1820 F:1315..2682`（全程 1,368 幀回歸）：依序精準通過 `Seg1 -> Seg7`，`LOST LINE - HOVER` = **`0` 幀**。
