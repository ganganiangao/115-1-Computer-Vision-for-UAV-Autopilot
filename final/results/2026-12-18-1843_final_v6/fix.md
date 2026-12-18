# Final 飛行實驗記錄與除錯報告 (`2026-12-18-1843_final_v6`)

- **建立時間**：`2026-12-18 18:43:09`
- **實驗名稱**：`final_v6`
- **總影格數**：`5415` 幀（掉幀：`0`，時長：`199.2s`）
- **牆面路線 (Stage 2)**：`gingerbread`
- **降落娃娃 (Stage 4)**：`snorlax`
- **錄影檔**：`run_final_v6_20261218_184309.mp4`
- **遙測檔**：`run_final_v6_20261218_184309.csv`
- **終端日誌**：`run_final_v6_20261218_184309_terminal.log`

---

## 一、自動記錄之狀態切換時間軸

| 幀號 | 時間 (s) | 模式 | 狀態 | 備註 |
|---|---|---|---|---|
| `F:1` | `9.20s` | `IDLE` | `S1_SEARCH_FACE` | S1 Searching Face... (4.2s/12s) |
| `F:308` | `19.67s` | `FLYING` | `S1_CLIMB_BOARD` | S1 Face Triggered (123cm<=140cm) -> Climb 210cm! |
| `F:414` | `23.26s` | `FLYING` | `S1_CROSS_BOARD` | S1 Climbing Board: Alt=211cm / 210cm (3.6s) |
| `F:461` | `24.88s` | `FLYING` | `S1_DESCEND_SCAN_DOLL` | S1 Crossing Board [DIP->CLR(24/4)] (1.6s/8s) / M1:none |
| `F:1392` | `56.63s` | `FLYING` | `S1_ALIGN_M1` | S1 Descend & Scan Doll [ACTIVE] TOF:87->68cm / Votes:{'snorlax': 0, 'gingerbread': 3} / Route:gingerbread |
| `F:1506` | `60.57s` | `FLYING` | `S2_WALL_TRACK` | S1 Align M1 Z:102 X:+6 Y:-0 Yaw:-4 (6/6) / Route:gingerbread |
| `F:3797` | `141.45s` | `FLYING` | `S2_ALIGN_M2` | LOST RECOVER (3/50) |
| `F:3869` | `143.89s` | `FLYING` | `S3_BACKUP_FACE` | S2 Align M2 Z:85 X:+4 Y:+8 (6/6) |
| `F:4240` | `156.58s` | `FLYING` | `S4_ROTATE_90` | S3 Backing [M2:397/395cm/POST-TBL 8.9s] (12.7s) / Face:110cm / H:120 ToF:118 |
| `F:4344` | `160.16s` | `FLYING` | `S4_ALIGN_M3` | S4 Rotate CW 90: Curr=69 -> Target=72 (Err=+3, 6/6) |
| `F:4398` | `161.98s` | `FLYING` | `S4_DESCEND_BOARD` | S4 Align Board M3 Z:78 X:-10 Yaw:-4 (4/4) |
| `F:4541` | `166.98s` | `FLYING` | `S4_UNDER_BOARD` | S4 Descend Board Hole: ToF=60cm->53cm [46..60] (5/5) |
| `F:4624` | `169.89s` | `FLYING` | `S4_DETECT_DOLL` | S4 SDK move_forward(123cm) (2.9s) / Busy:False ToF:61cm / Doll:? |
| `F:4661` | `171.25s` | `FLYING` | `S4_CLIMB_SCAN_M4` | S4 Detecting Doll (1.4s) / Votes:{'snorlax': 3, 'gingerbread': 0} / Baro:50cm |
| `F:4773` | `176.76s` | `FLYING` | `S4_APPROACH_M4` | S4 Quick Climb & Scan Both M4 (LEFT) / Baro:140->145cm / Seen:1 (0.6s) |

### 手動操作

| 幀號 | 按鍵 | 動作 | 當時狀態 |
|---|---|---|---|
| `F:50` | `1` | 起飛 | `S1_SEARCH_FACE` |
| `F:106` | `x` | 上升 | `S1_SEARCH_FACE` |
| `F:122` | `x` | 上升 | `S1_SEARCH_FACE` |
| `F:647` | `x` | 上升 | `S1_DESCEND_SCAN_DOLL` |
| `F:661` | `x` | 上升 | `S1_DESCEND_SCAN_DOLL` |
| `F:727` | `w` | 前進 | `S1_DESCEND_SCAN_DOLL` |
| `F:743` | `w` | 前進 | `S1_DESCEND_SCAN_DOLL` |
| `F:1040` | `z` | 下降 | `S1_DESCEND_SCAN_DOLL` |
| `F:1056` | `z` | 下降 | `S1_DESCEND_SCAN_DOLL` |
| `F:1151` | `z` | 下降 | `S1_DESCEND_SCAN_DOLL` |
| `F:1166` | `z` | 下降 | `S1_DESCEND_SCAN_DOLL` |
| `F:1243` | `d` | 右移 | `S1_DESCEND_SCAN_DOLL` |
| `F:1259` | `d` | 右移 | `S1_DESCEND_SCAN_DOLL` |
| `F:1318` | `s` | 後退 | `S1_DESCEND_SCAN_DOLL` |
| `F:1340` | `z` | 下降 | `S1_DESCEND_SCAN_DOLL` |
| `F:2474` | `a` | 左移 | `S2_WALL_TRACK` |
| `F:2513` | `d` | 右移 | `S2_WALL_TRACK` |
| `F:2559` | `s` | 後退 | `S2_WALL_TRACK` |
| `F:3409` | `s` | 後退 | `S2_WALL_TRACK` |
| `F:3424` | `s` | 後退 | `S2_WALL_TRACK` |
| `F:3601` | `s` | 後退 | `S2_WALL_TRACK` |
| `F:3616` | `s` | 後退 | `S2_WALL_TRACK` |
| `F:3775` | `s` | 後退 | `S2_WALL_TRACK` |
| `F:5121` | `s` | 後退 | `S4_APPROACH_M4` |
| `F:5136` | `s` | 後退 | `S4_APPROACH_M4` |
| `F:5309` | `m` | 人工介入(翻轉/接住) | `S4_APPROACH_M4` |
| `F:5355` | `m` | 人工介入(翻轉/接住) | `S4_APPROACH_M4` |
| `F:5359` | `m` | 人工介入(翻轉/接住) | `S4_APPROACH_M4` |
| `F:5378` | `m` | 人工介入(翻轉/接住) | `S4_APPROACH_M4` |
| `F:5382` | `m` | 人工介入(翻轉/接住) | `S4_APPROACH_M4` |
| `F:5385` | `m` | 人工介入(翻轉/接住) | `S4_APPROACH_M4` |
| `F:5415` | `ESC` | ESC 緊急降落 | `S4_APPROACH_M4` |

---

## 二、問題現象與影格證據（賽後除錯填寫）

- [x] **Stage 1（`F:432..830` 過早判定過板 + 高空 200cm 超時鎖死）**：
  - `F:305` 人臉於 `123cm` 觸發爬升，但 `S1_CROSS_BOARD` 僅飛 `0.6s` (~20cm) 時於 `F:432..437` 出現短暫 `ToF=89cm`（低於過寬的 `95cm` 門檻），導致 `t=1.6s` (`F:461`，僅前飛 ~50cm，仍距白板約 70cm) 即提前進入下降！
  - `F:600/647` 白板與人臉再度出現在正前方，操作者緊急手動按 `x/w` 救機過板；因耗時超過 `S1_DOLL_SCAN_MAX_S=11s`，`F:820` 在 `H=180/ToF=202cm`（還沒降到 `<=135cm` 啟動 YOLO）就鎖死於 `S1 Doll Scan Timeout -> Hovering`，被迫手動 `z/d/s` 降高才辨識到薑餅人 (`F:1385`)。
- [x] **Stage 2（`F:2005..3797` 越飛越貼牆到 `Z=37cm`、誤刪粗黑膠帶 `Trk=0`、`>` 尖角 `UNKNOWN FORK` 停頓）**：
  - `LINE_WIDTH_NEAR_RATIO=1.55` 過寬且僅於 `plan.status=="TRACE"` 更新，造成機身從 `95cm` 一路飄近牆面到 `F:3797` 的 `M2 Z=37.0cm`。
  - 貼牆後黑膠帶變寬達 `20~24px`（半寬 `med_hw > 10.5px`），被 `wall_follower.py` line 301 當成大片陰影整條刪除，導致 `F:2230..2559`、`F:3409`、`F:3601` 畫面明明有清晰黑線卻 `Trk=0` 陷入 `LOST LINE - HOVER`，每次手動按 `s` 後退才恢復鎖線。
  - `F:2005..2070` (`Seg5 >` 尖角) 與 `F:2620` (頂點小突刺) 觸發 `UNKNOWN FORK - HOVER` 停頓達 4 秒。
- [x] **Stage 3（`F:3869..4240` 表現優良）**：
  - `M2` 穩健測距至 `397cm >= 395cm`，並偵測到中央合法桌後人臉 (`102cm, sk=97%`)，精準右轉 90° 對準 Marker 3。
- [x] **Stage 4 前半段（`F:4344..4773` 表現極佳）**：
  - `M3` 對齊、`ToF=60cm` 鑽板洞、`SDK move_forward(123cm)` 2.9 秒流暢過板、`Snorlax` 1.4 秒鎖定左降落側皆零失誤。
- [x] **Stage 4 後半段（`F:4920..5309` 致命撞板翻機）**：
  - `F:4920..4957` 接近左側 `M4` 至 `Z=57cm` 且 `Tbl:OK` 時，`y_pid` 送出 `UD=-12` 卡在 Tello 下降死區導致高度停在 `H=160cm` 整整 2.5 秒沒降下來，同時 `FB=+24` 持續高速逼近，終於在 `F:4958` 讓 `M4` 掉出畫面下緣。
  - `F:4959` 失鎖 `M4` 後，`else` 分支未檢查最後距離 `57cm`，竟啟動 `S4 Seeking LEFT M4` 以 `FB=+14` 往前盲衝 120 幀 (4 秒)，`F:5070` 鼻頭直接撞上白色立板翻機 (`F:5200` Yaw 狂甩、`F:5309` 人工介入接住)。

## 三、修正方案（已實作於 `final_v7_rec.py`、`config.py`、`wall_follower.py`）

1. **Stage 4 近距失鎖禁前進 + 垂直對齊強化**：
   - 新增 `last_m4_dist_cm`：曾於 `<=115cm` 看過 `M4` 後失鎖**嚴禁 `FB > 0`**；若 `<=85cm` 失鎖則微退 `FB=-12` (最多 25 幀) 並以 `UD=±18 / LR=±14` 尋回，逾 45 幀安全懸停。
   - 提升 `y_pid` 最小起跳 `12->14`、近距分級限速 (`<=110cm:14`, `<=80cm:10`)、收嚴 XY 優先閘門 (`|X|>12`, `|Y|>10` 暫停前進)。
2. **Stage 1 過板與掃娃娃修正**：
   - `S1_BOARD_DIP_TOF_CM` `95->70cm`、要求 `t>=1.5s` 且連續 2 幀驟降、`S1_CROSS_MIN_S` `1.6->3.2s`、回升後補飛 `0.7s`。
   - `S1_DESCEND_SCAN_DOLL` 改從降到 `<=135cm` 啟動 YOLO 後才倒數 `11s`，手動按鍵重置寬限。
3. **Stage 2 防貼牆與 `Trk=0` / `UNKNOWN FORK` 根治**：
   - `wall_follower.py` 放寬大片暗影半寬過濾 `10.5->22.0px`（頂部暗帶仍維持 `<=10.5px`）、`MAX_OFFSET` `95->125px`、`SPUR_LENGTH` `38->44px`，新增 `UNKNOWN FORK` 逾 12 幀依有序線段自動切往合法出射臂。
   - `LINE_WIDTH_NEAR_RATIO` `1.55->1.30` / `VERY_NEAR` `1.85->1.50`，開放 `TRACE SLOW` 同步更新線寬與微退，`LOST RECOVER` 貼牆時附加 `FB=-10`。
4. **Stage 4 鑽板洞口與起飛診斷**：
   - `S4_LOW_HOLD_MAX_TOF` `60->58cm`；連線與 `takeoff` 失敗時自動印出 Tello 完整感測器健康資訊 (`bat/temp/pitch/roll/tof`)；起飛中按 `[2]` 自動排程完成後立即降落。
