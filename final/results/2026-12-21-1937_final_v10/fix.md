# Final 飛行實驗記錄與除錯報告 (`2026-12-21-1937_final_v10`)

- **建立時間**：`2026-12-21 19:37:14`
- **實驗名稱**：`final_v10`
- **總影格數**：`2727` 幀（掉幀：`0`，時長：`125.8s`）
- **牆面路線 (Stage 2)**：`snorlax`
- **降落娃娃 (Stage 4)**：`gingerbread`
- **錄影檔**：`run_final_v10_20261221_193714.mp4`
- **遙測檔**：`run_final_v10_20261221_193714.csv`
- **終端日誌**：`run_final_v10_20261221_193714_terminal.log`

---

## 一、自動記錄之狀態切換時間軸

| 幀號 | 時間 (s) | 模式 | 狀態 | 備註 |
|---|---|---|---|---|
| `F:1` | `10.42s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (4.9s/12s) |
| `F:133` | `16.05s` | `FLYING` | `S1_CLIMB_BOARD` | S1 Face Triggered (139cm<=140cm) -> Climb 202cm! |
| `F:175` | `17.77s` | `FLYING` | `S1_CROSS_BOARD` | S1 Climbing Board: Alt=204cm / 202cm (1.7s) |
| `F:283` | `22.34s` | `FLYING` | `S1_DESCEND_SCAN_DOLL` | S1 Crossing Board [CLR+0.6s] (4.6s/8s) / M1:none |
| `F:435` | `28.87s` | `FLYING` | `S1_ALIGN_M1` | S1 Descend & Scan Doll [ACTIVE 0.8s] TOF:119->68cm / Votes:{'snorlax': 3, 'gingerbread': 0} / Route:snorlax |
| `F:486` | `31.05s` | `FLYING` | `S2_WALL_TRACK` | S1 Align M1 Z:101 X:-3 Y:-4 Yaw:-1 (4/4) / Route:snorlax |
| `F:1714` | `82.97s` | `FLYING` | `S2_ALIGN_M2` | TRACE SLOW |
| `F:1733` | `83.76s` | `FLYING` | `S3_BACKUP_FACE` | S2 Align M2 Z:103 X:-8 Y:-5 (4/4) |
| `F:1905` | `91.05s` | `FLYING` | `S4_ROTATE_90` | S3 Backing [M2:423/395cm/POST-TBL 2.3s] (7.3s) / Face:CONFIRMED(147cm) / Alt:145->95cm |
| `F:1988` | `94.58s` | `FLYING` | `S4_ALIGN_M3` | S4 Rotate CW 90: Curr=128 -> Target=131 (Err=+3, 4/4) |
| `F:2116` | `99.91s` | `FLYING` | `S4_DESCEND_BOARD` | S4 Align Board M3 Z:86 X:-5 Yaw:-6 (5/5) |
| `F:2204` | `103.69s` | `FLYING` | `S4_UNDER_BOARD` | S4 Descend Board Hole: ToF=58cm->53cm [46..58] (3/3) |
| `F:2280` | `106.85s` | `FLYING` | `S4_DETECT_DOLL` | S4 SDK move_forward(131cm) (3.2s) / Busy:False ToF:58cm / Doll:gingerbread |
| `F:2281` | `106.90s` | `FLYING` | `S4_CLIMB_SCAN_M4` | S4 Detecting Doll (0.0s) / Votes:{'snorlax': 0, 'gingerbread': 3} / Baro:58cm |
| `F:2412` | `112.43s` | `FLYING` | `S4_APPROACH_M4` | S4 Quick Climb & Scan Both M4 (RIGHT) / Baro:110->145cm / Seen:2 (0.0s) |
| `F:2629` | `121.60s` | `HOLD` | `MISSION_DONE` | [HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land |

### 手動操作

| 幀號 | 按鍵 | 動作 | 當時狀態 |
|---|---|---|---|
| `F:29` | `0x0d` | 其他 | `S1_SEARCH_FACE` |
| `F:53` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:103` | `x` | 上升 | `S1_SEARCH_FACE` |
| `F:2727` | `ESC` | ESC 緊急降落 | `MISSION_DONE` |

---

## 二、問題現象與影格證據（賽後除錯填寫）

> **整體表現**：本次為 `v10` **全四段 0 手動完賽**（飛行總時長 **`107.9s`**，卡比獸牆線 + 薑餅人右桌正中降落），Stage 1 人臉於 `139cm<=140cm` 精準觸發、Stage 3 桌緣人臉 `146.7cm (sk=98%)` 清楚鎖定、Stage 4 過板早存娃娃 `0.0s` 直接爬升。以下為遙測與影格揭露的 **5 大可改進與大幅提速瓶頸**：

- [x] **問題 1（全域根因）：氣壓計偏置 `-52cm` 造成全場三處連鎖異常**：
  - 起飛後 `F:71` 即測得 `H=90cm` 但真實 `ToF=142cm`（生氣壓比真實離地高度低 `47~58cm`），因多處定高與判斷直接讀生氣壓 `height_cm`，連帶造成：
    1. **Stage 1 (`F:175..282`)**：`S1_CROSS_BOARD` 誤以為 `H=160<202` 一路 `UD=+18..+13` 爬到 **`ToF=247cm`**（高出 175cm 板頂 72cm！），害過板後 `S1_DESCEND_SCAN_DOLL` 多降 45cm 浪費 `5.7s`（YOLO 本身只花 `0.8s`）。
    2. **Stage 3 (`F:1734..1905`)**：`PRE-TBL` 誤以為 `H=90<130` 狂送 `UD=+18` 爬到 **`ToF=173cm`**，過桌後 (`F:1859`) 又切 `ToF` 急送 `UD=-22` 急降，疊加過桌緣 ToF 突變 (`56 -> 149cm`) 引發偏航晃動 (`45° -> 35°`)。
    3. **Stage 4 (`F:2281..2411`)**：`S4_CLIMB_SCAN_M4` 於 `F:2385` 明明已飛到 `ToF=135cm` 且同時看到 **2 個 Marker 4 (`Seen:2`)**，卻因 `baro_alt_over_obstacle` 回傳生氣壓 `H=80cm < 115cm` 繼續狂爬至 **`ToF=183cm`** 直到 `5.5s` 超時！連帶讓 `S4_APPROACH_M4` 多花 `4s` 降高與觸發 XY 門檻暫停。
- [x] **問題 2（Stage 2 隱藏限速 Bug，`51.88s` 最大提速點）**：
  - 雖已設定 `V10_CRUISE_RC = 29`、`V10_SLOW_RC = 21`，但 `wall_follower.py` 第 996 行舊式 `min(speed, 0.95 * chord)` 因 `LOOKAHEAD = 22`，在直線段把速度死鎖在 **`0.95 × 22 = 20.9 → 21`**、彎道鎖在 **`0.95 × 11 = 10.45 → 15`**！導致 v10 追線實際仍在以 `LR=-21` 跑，設定提速完全沒生效。
- [x] **問題 3（Stage 2 銳角/頂點 `UNKNOWN FORK - HOVER` 共卡 80 幀 / `3.4s`）**：
  - `F:997..1029`（卡比獸頂點 `PEAK -> DOWN-LEFT`）與 `F:1228..1280`（`<` 尖角剛轉進 `Seg5:S5_RIGHT`，共卡 52 幀 / `2.3s`！）已沿新賽段往外延伸，卻被後方端點 `blocked_start` 擋住；且每 4~10 幀閃出 1 幀 `TRACE SLOW` 就把 `unknown_fork_frames` 歸零，害 bypass 門檻 (`12` 幀) 遲遲無法觸發。
- [x] **問題 4（Stage 3 抖動與過衝至 `423cm`，害 Stage 4 多花 `~4s` 尋回 M3）**：
  - `FB=-32` 全速退至 `M2=402cm (F:1895)` 才煞停，慣性多滑行 **28cm** 到 **`M2=423cm`**；右轉 90° 後 (`F:1985`) 機身位於板子 B 側邊過近 (`ToF=24cm`)，直接看穿板子看到後方 `ID=4`、而 `ID=3` 被切到左下角外！
  - **為何後來能自行回歸**：靠程式內建三道回正保護——(1) `YAW_HOLD_KP` 將過桌偏航 `35°` 拉回 `40°`；(2) `M2>=395cm` 停步等 `0.3s` 穩鎖桌緣人臉 `146.7cm (sk=98%)`；(3) Stage 4 內建 `BACKOFF(see M4)` 偵測到只見 ID4 不見 ID3 時自動後退並微左 `2.6s`，於 `F:2060` 尋回 `ID=3` 並精準對中穿洞。
- [x] **問題 5（Stage 4 尾段速度偏慢）**：
  - `S4_ROTATE_90` 最後 `10° -> 4°` 以 `YAW=+12` 拖了 `1.0s`；`S4_DESCEND_BOARD` 最後 `ToF 71 -> 58cm` 以 `UD=-16` 拖了 `1.5s`；`S4_APPROACH_M4` 橫移對齊 `X` 略擺盪 (`+44 -> -11 -> +24`)。

## 三、修正方案（獨立保留 `v10`，新建 `final_v11_rec.py`）

1. **獨立保留 v10**：封存 [config_v10.py](../../final_autopilot/config_v10.py) 與 [wall_follower_v10.py](../../final_autopilot/wall_follower_v10.py) 並綁定給 `final_v10_rec.py`。
2. **全域氣壓偏置自校正 (`update_baro_offset` + `corr_baro`)**：
   - 於開闊地上空即時估算 `baro_offset_cm = ema(ToF - H)`，當 `ToF` 突降超過估計偏置 `18cm`（飛越桌/板/椅）時拒收更新，並以 `corr_baro = H + baro_offset_cm` 取代生氣壓 `H`（`S1_CROSS_BOARD`、`S3_BACKUP_FACE`、`S4_CLIMB_SCAN_M4`、`S4_APPROACH_M4` 桌頂偵測與全域天花板保護全面受惠）。
3. **Stage 2 解除 `0.95*chord` 隱藏限速 & 消除 `UNKNOWN FORK` 80 幀卡頓**：
   - `wall_follower.follow(..., unlock_speed=True)` 改為僅在線尾 `chord < reach` 時等比降速，完整釋放 **`Cruise=28 / Slow=20 / MaxTotal=35`**（直線實速由 `21 -> 28`，真實提速 **+33%**），同步調整 `dwell_scale=0.68`（完整保留 v9 防早跳護欄）。
   - `smart_blocked_start=True`：離開尖角/岔口正沿當前賽段延伸 (`remaining >= 20px`) 時自動放行後方 `blocked_start`；`unknown_fork_frames` 單幀閃爍改遞減不歸零、bypass 門檻降至 `6` 幀。
4. **Stage 3 零過衝平順煞停 + 無抖動定高**：
   - 過桌前/中改用 `corr_baro` 穩守 `132cm`（不再衝到 `173cm`）；`M2 < 340cm` 以 `-34` 快速過桌、`M2 >= 340cm` 分段減速至 `-20`、`M2 >= 388cm` 煞停精準落於 `~395~400cm` 正對 Marker 3；過桌後 `0.25s` 即以 `max_rc=28` 順降掃臉。
5. **Stage 1 / Stage 4 尾段提速（保留所有安全門檻）**：
   - Stage 1 過板下降 `34 -> 42`、提早於 `ToF <= 150cm` 啟動 YOLO；Stage 4 右轉 `min/max=16/60`、降洞 `min/max=18/38`、過板爬升 `42 -> 48` (目標 `140cm`)、`x_pid` 阻尼 `kd: 0.12 -> 0.16` 抑擺盪；完整保留 v9 M3 嚴格洞口對中 (`|X|<=6.5cm, |Yaw|<=6°, 5f`) 與近距 M4 防切框保護。
6. **三組實飛影片離線回歸驗證結果（目標總飛行時間由 `107.9s` 縮至 `~72~78s`）**：
   - 模組隔離：`v7 / v8 / v9 / v10 / v11` 全數獨立綁定，`16` 檔 `py_compile` 通過。
   - `1937` 氣壓自校正：`S1 F:175 -> 208.8cm`、`S3 F:1734 -> 145.8cm`、`S3 桌頂 F:1841 cb-ToF=+103.2cm`、`S4 F:2385 -> 138.7cm`（立即切對齊）、`S4 降落桌頂 F:2628 cb-ToF=+87.2cm`。
   - `1937` 卡比獸 Stage 2 全程 (`1,227f`)：`Seg1 -> Seg7` 依序完整通過、`LOST LINE - HOVER = 0`、`UNKNOWN FORK` 由 **`80 -> 18` 幀 (-78%)**、直線中位實速由 **`21 -> 28`** (`max_lr=31, max_ud=33`)。
   - `1834` 薑餅人早跳回歸 (`F:840..980` & `F:1110..1240`)：**`0` 早跳**、`0` `UNKNOWN FORK`、直線實速 `28.0`。
   - `1820` 薑餅人 Stage 2 全程 (`1,368f`)：`Seg1 -> Seg7` 依序完整通過、`LOST LINE - HOVER = 0`、`UNKNOWN FORK = 2`、直線實速 `28.0` (`max_lr=32, max_ud=35`)。
