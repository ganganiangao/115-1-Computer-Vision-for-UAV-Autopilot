# v4 飛行紀錄檢查結果與 v5 修改建議

> 檢查對象：`origin/you` 的 `696ef85`（`final_v5_rec.py`、`config.py`、`wall_follower.py`），以及 12/17 的 5 趟 v4 紀錄（2154、2202、2205、2207、2209）。
> 下面的行號都以 `696ef85` 為準。我沒有修改 `you` branch，建議的改法也還沒實飛過。

## 0. 先更新賽道規格

你的 branch 還是舊版賽道 PDF（`lab11/Final  Lab11.pdf`）。主辦方 12/17 的更新版已經放在 `main`，請在自己的 branch 執行：

```bash
git fetch origin
git checkout origin/main -- final/Final-Lab11-new.pdf final/ID3-info.jpg final/final_racetrack.md
```

這只會加入這 3 個檔案，不會合併 `main`，也不會動到你的程式。

| 檔案 | 內容 |
|---|---|
| `final/Final-Lab11-new.pdf` | 主辦方更新版賽道規格 |
| `final/ID3-info.jpg` | 板子 B 洞口與 Marker 3 的量測照片 |
| `final/final_racetrack.md` | 我們整理的賽道理解與現場尺寸 |

新版 PDF 的重點：

- 牆到桌子 1 是 **300 cm**，量到桌子後緣。
- 人臉②在桌子 1 遠離牆的一側。過桌後**再往後退 100 cm**（離牆共 400 cm），才會與 Marker 3 中心對齊。
- 板子 B 上有 Marker 3；降落區是兩個 ID 4。
- 第四段先偵測娃娃，**再往上飛**。卡比獸找左邊的 ID 4，薑餅人找右邊的。
- 第三段改成只寫「看到人臉」，刪掉「往下」。

## 1. 各趟結果

| 紀錄 | 情況 | 怎麼結束 |
|---|---|---|
| 2154 | 地下室拿平板模擬 | 手動降落 |
| 2202 | 真實賽道，飛到第四段開頭 | 太早右轉，找不到 Marker 3，手動降落 |
| 2205 | 真實賽道，單測第四段 | 撞上板子 B 墜機 |
| 2207 | 單測第四段 | 進入 `MISSION_DONE` 後持續轉圈上升，**現場手動翻轉機身強制停止** |
| 2209 | 單測第四段 | 航向多加 90°，往右轉向人群，**現場手動翻轉機身強制停止** |

## 2. v5 下次起飛前一定要改

### 2.1 `MISSION_DONE` 會讓無人機失控（2207）

- **現象**：F737 在飛行中按 `n` 進入 `MISSION_DONE`，畫面顯示 RC 全是 0。但高度從 100 升到 150 cm，航向從 91° 轉到 158°，最後是現場手動翻轉機身才停下來。
- **原因**：`final_v5_rec.py:1927` 有 `ctx.state < MISSION_DONE` 這個條件，所以進入 `MISSION_DONE` 後完全不送指令。Tello 會一直執行最後收到的那筆 `(0, 14, 18, 20)`，也就是前進、上升、右轉。
- **改法**：拿掉這個條件。這個狀態的 RC 本來就是 0，降落期間也有 `is_busy_cmd` 擋著。

```python
if ctx.is_flying and not ctx.dry_run and not ctx.is_busy_cmd:
```

- **另外建議**：飛行中按 `n` 時，不要讓它跳進 `MISSION_DONE`。

### 2.2 下降逾時就穿板，可能撞上板子下緣

- **板子下緣離地是 72 cm，不是 85 cm。** 現場量測：橫桿上緣離地 33 cm，洞高 39 cm，Marker 3 中心離地 83 cm。
- **現象**：2154 下降 4.5 秒逾時（F3479），當時 ToF 還有 **72 cm**，程式照樣往前飛。在真實賽道上會直接撞到板子下緣。
- **改法**：
  - `:1601`：`S3_DESCEND_MAX_S` 逾時改成懸停等待，不要前進。ToF 到 46～60 cm 才准穿洞。
  - `config.py:255`：`S3_LOW_TARGET_TOF_CM` 由 56 改為約 53（洞的正中央）。
  - `config.py:262`：`S4_LOW_HOLD_MAX_TOF` 由 64 改為約 60。
  - `:1578`：`S4_M3_TIMEOUT_S` 逾時也改成懸停。目前沒看到 Marker 3 也會下降並往前飛。

### 2.3 穿板距離可能還是不夠（2205）

- **現象**：前進 2.4 秒後，由橫桿在畫面中的位置估算，只走約 **40 cm**，離板子還有約 **60 cm**，接著就開始上升和左移。
- **更正 `fix.md`**：撞到的不是白板背面。F1926～F1938 還看得到**正面**的 Marker 3，所以是撞到**正面左側的框**。
- **v5 的 4.4 秒可能不夠**：起步後的穩定速度約 28 cm/s，4.4 秒估計走 100～110 cm。從 90 cm 處出發只超過板子約 10～20 cm，不是 45～50 cm。這時用 `UD=+32` 快速上升，仍可能撞到板子。
- **改法**（擇一，建議第一種）：
  - 穿洞改用 SDK 定距移動：`drone.move_forward(int(對齊時的 Marker 3 距離 + 45))`。移動期間設 `is_busy_cmd = True`，並放在另一個執行緒。
  - 維持計時的話，先在沒有板子的地方實測要幾秒，再設定 `S4_UNDER_BOARD_TIME_S`。
- 不論哪種做法，都要確認機身完全離開板子，才准上升或左右移動。

## 3. 會讓賽道飛不完的問題

### 3.1 第二段在「>」尖角沿原路飛回去（2202）

- **現象**：
  - F1625 已到「>」尖角，之後卻沿水平線往左退，再順著斜線退到右下岔口，並多次丟線。
  - F2310 才回到尖角附近，浪費約 **24 秒**。
  - F2255～F2325 的上下指令是負的，高度卻從 169 升到 229 cm，推測是手動拉上去的。移動鍵沒有寫進紀錄，請你確認（見第 6 節）。
- **`fix.md` 沒有提到這點**，而且 v5 沒有改 `wall_follower.py`，所以會再發生。2059 在同一個地方也來回晃了約 12 秒。
- **原因**：轉彎後仍用「和上一幀的形狀像不像」找線，又允許 150° 的尖角重鎖，所以會接回剛走過的線。程式也沒有記錄已經走到哪一段。
- **改法**：路線是固定的，把它拆成有順序的線段，每段只接受該方向的線，轉過後只能往下一段走。

| 段 | 薑餅人 | 卡比獸 |
|---|---|---|
| 1 | 上 | 上 |
| 2 | 左 | 左（右底岔口直走） |
| 3 | 左上 | 上（在中底岔口轉） |
| 4 | 右 | 左下 |
| 5 | 左上（到頂點） | 右 |
| 6 | 下 | 左下 |
| 7 | 左（到 Marker 2） | 左（到 Marker 2） |

### 3.2 第三段後退距離不夠就右轉（2202）

- 人臉誤認（同學的黑褲和椅子）你已經找到，v5 的過濾方向正確。
- 我用影片裡的 Marker 2 重算，右轉時離牆只有 **325 cm**，應該是 400 cm。
- **v5 過桌後補退 3.0～3.8 秒可能還是不夠**：RC -24 時，前段約 30 cm/s，過桌時已慢到約 15～20 cm/s。v5 改成 RC -26，但只靠計時還是不可靠。
- **改法**：用 Marker 2 的距離決定何時右轉，計時只當備援。Marker 2 在 325 cm 處仍偵測得到，400 cm 處還要實測。
  - 把 `S3_BACKUP_FACE` 加進 `ARUCO_ACTIVE_STATES`，目前第三段沒有跑 ArUco。
  - 退到 Marker 2 距離約 400 cm 再右轉。
  - 看不到 Marker 2 時先懸停，不要繼續盲退。

### 3.3 第一段還沒過板子就開始下降（2059、2202）

- **現象**：2202 在 F506 因為滿 4.2 秒就開始下降，F520 左右 ToF 才掃到板頂（29～33 cm）。2059 也是這樣。兩次都沒撞到，是運氣好。
- **改法**：`:1105` 的 `S1_CROSS_MAX_S` 逾時不能當成「已過板」。要等 ToF 驟降再回升，或 Marker 1 夠近，才准下降。把時間放寬到約 8 秒，逾時就懸停。
- 下降時如果 `h` 和 ToF 突然差很多，高度請改看 `h`。F525 就是把 ToF 29 cm 當成離地高度，送出了上升加前進。

### 3.4 降落位置太靠桌緣

- 桌子 2 中心離 Marker 4 為 50 cm，桌深 45 cm，所以桌面大約在 **27.5～72.5 cm** 之間。
- v5 的 `S4_LAND_TARGET_DIST = 65`，容許誤差又有 ±15 cm，最遠會在 80 cm 處降落，已經在桌子外面。
- **改法**：目標改成約 **47～50 cm**，前後誤差縮到 ±8 cm 以內。`MIN_LAND_DIST` 目前是 45，太接近新目標，也要降到約 40。降落前確認 ToF 明顯小於 `h`，代表下方真的是桌面。

### 3.5 起飛會清掉起飛前的設定

- **v4**：按 `n`/`b` 只改 `ctx.state`，沒有改 `selected_start_state`，而 `async_takeoff`（`final_v4_rec.py:455`）會用後者重設狀態，所以起飛後一律回到 `S1_SEARCH_FACE`。2205、2207 就是起飛前已經按到第四段，起飛後被重設，只好在起飛途中重按一遍 `n`。
- **v5 已修好狀態**：`n`/`b` 會同步更新 `selected_start_state`（`:601`、`:618`）。
- **v5 還沒修好 `o`/`p`**：起飛時 `reset()` 會清掉 `wall_route` 和 `stage4_doll`（`:447` 起）。起飛前按 `p` 選薑餅人，起飛後會遺失，第二段會改飛**預設的卡比獸路線**；直接從找 Marker 4 的狀態起飛時，也會預設往**左邊**。
- **改法**：在 `async_takeoff` 呼叫 `ctx.reset(...)` 的前後保留這些設定：

```python
saved = (ctx.wall_route, ctx.stage4_doll, ctx.land_side)
ctx.reset(follower, aruco_pids, face_det, doll_det, start_state=ctx.selected_start_state)
if ctx.state >= S1_ALIGN_M1:                 # 已經過了辨識娃娃①的狀態
    ctx.wall_route = saved[0] or ctx.preset_route
if ctx.state >= S4_CLIMB_SCAN_M4:            # 已經過了辨識娃娃②的狀態
    ctx.stage4_doll, ctx.land_side = saved[1], saved[2]
```

- **還沒改之前**：第二段用啟動參數 `--route gingerbread` 指定路線，或起飛後再按 `o`/`p`。
- **注意**：v5 飛行中按過 `n`/`b`，下一次起飛也會從那個狀態開始。**正式飛行前一定要按 `r`**，並確認畫面顯示 `S1_SEARCH_FACE`。

## 4. 已經修好的部分

- **起飛前按 `n` 選的狀態被重設**：v5 已修，但 `o`/`p` 的選擇仍會遺失（見 3.5）。
- **單測第四段多轉 90°**（2207、2209）：v5 已經在 `S4_ALIGN_M3` 之後改用目前航向。
- **頂點丟線**（2059）：v4 在 2202 有正確認出 `PEAK -> DOWN`，之後順利飛到 Marker 2。
- **先上升、同時看兩個 ID 4 再選邊**：方向正確，也符合新版 PDF。前提是機身已經完全離開板子（見 2.3）。

## 5. 測試建議

1. 先改 2.1，在空曠處起飛後按 `n` 進入 `MISSION_DONE`，確認會停住懸停。手放在降落鍵上。
2. 在沒有板子的地方，用膠帶標出起點，量穿洞那段實際走了幾公分。
3. 娃娃請用真的測。平板上的卡比獸在 2154 又被認成薑餅人。
4. 單測請用 v5：先按到要測的狀態再起飛。v4 起飛時會把狀態重設回 `S1_SEARCH_FACE`（見 3.5）。單測結束後先按 `r`，再飛完整賽道。
5. 測試時請同學離開飛行範圍。2202 有人被認成人臉，2207 和 2209 則是飛向人群。
6. 手動介入要寫進紀錄，作法見第 6 節。

建議順序：2.1 → 2.2 → 2.3 → 3.3 → 3.2 → 3.1 → 3.4 → 3.5。

## 6. 把手動介入寫進紀錄

**為什麼需要**：只看現在的紀錄，分不出是程式飛的，還是現場覺得飛不好才手動調整。

- 2207、2209 是手動翻轉機身停止的，但紀錄看起來就像墜機。
- 2202 的高度和指令方向相反，也只能推測有人按了上升鍵。

**目前缺什麼**：

- 移動鍵（`w/a/s/d/x/z/c/v`）按下時，log 和 CSV 都沒有記錄。
- CSV 的 `lr/fb/ud/yaw` 是程式算出來的值，不是真正送給無人機的值。手動操作時兩者不同，進入 `MISSION_DONE` 後也不同。
- 翻轉、用手接住這類動作，程式不會知道，要有人按鍵標記。

**要記錄的內容**：

| 欄位 | 內容 |
|---|---|
| `key` | 這一幀之前按下的鍵，沒有就留空 |
| `rc_src` | `auto`、`manual`（按移動鍵）或 `hold`（急停） |
| `sent_lr/fb/ud/yaw` | 最後一次真正送給無人機的 RC |

**步驟 1**：在 `final_v5_rec.py` 的 `handle_keyboard` 前面加上：

```python
MOVE_KEYS = {"w": "前進", "s": "後退", "a": "左移", "d": "右移",
             "x": "上升", "z": "下降", "c": "右轉", "v": "左轉"}
OTHER_KEYS = {"1": "起飛", "2": "降落", "3": "急停懸停", "g": "恢復自動",
              "n": "下一個狀態", "b": "上一個狀態", "o": "指定卡比獸", "p": "指定薑餅人",
              "m": "人工介入(翻轉/接住)", "\x1b": "ESC 緊急降落"}


def log_key(ctx, recorder, key):
    """記錄手動按鍵；按住移動鍵不放時，0.5 秒內只印一次。"""
    ch = chr(key).lower()
    now = time.time()
    ctx.last_key = ch if ch.isprintable() else "ESC"
    repeated = ch in MOVE_KEYS and ch == ctx.prev_key and now - ctx.prev_key_t < 0.5
    ctx.prev_key, ctx.prev_key_t = ch, now
    if repeated:
        return
    name = MOVE_KEYS.get(ch) or OTHER_KEYS.get(ch) or "其他"
    print(f"[KEY] F:{recorder.frame_idx} {ctx.last_key} = {name} | 狀態 {STATE_NAMES[ctx.state]}")
    recorder.manual_events.append((recorder.frame_idx, ctx.last_key, name, STATE_NAMES[ctx.state]))


def track_sent_rc(drone, ctx):
    """包住 send_rc_control，記下真正送出的 RC。"""
    original = drone.send_rc_control

    def send(lr, fb, ud, yaw):
        ctx.sent_rc = (lr, fb, ud, yaw)
        return original(lr, fb, ud, yaw)

    drone.send_rc_control = send
```

**步驟 2**：在 `MissionContext.__init__` 加上初始值：

```python
self.last_key, self.prev_key, self.prev_key_t = "", "", 0.0
self.sent_rc = (0, 0, 0, 0)
```

**步驟 3**：在主程式呼叫。

- 建立 `ctx` 並連上無人機後，呼叫一次 `track_sent_rc(drone, ctx)`。
- 兩個讀取按鍵的地方（`:920`、`:1920`），都在判斷 ESC 之前呼叫 `log_key(ctx, recorder, key)`。
- `recorder.record(...)` 的字典加上下面幾項，呼叫完再把 `ctx.last_key` 清成 `""`：

```python
"key": ctx.last_key,
"rc_src": "hold" if ctx.manual_hold else ("manual" if time.time() <= ctx.manual_cmd_until else "auto"),
"sent_lr": ctx.sent_rc[0], "sent_fb": ctx.sent_rc[1],
"sent_ud": ctx.sent_rc[2], "sent_yaw": ctx.sent_rc[3],
```

**步驟 4**：修改 `final_recorder.py`。

- 在開啟 CSV 之前加上 `self.manual_events = []`。
- `_csv_fields` 最後加上 `"key", "rc_src", "sent_lr", "sent_fb", "sent_ud", "sent_yaw"`，`row` 最後也依同樣順序加上 `telemetry.get(...)`。
- `_write_fix_md_summary` 在狀態時間軸後面列出手動操作，之後看 `fix.md` 就知道哪裡有人介入：

```python
lines += ["", "### 手動操作", "", "| 幀號 | 按鍵 | 動作 | 當時狀態 |", "|---|---|---|---|"]
lines += [f"| `F:{f}` | `{k}` | {n} | `{st}` |" for f, k, n, st in self.manual_events] or ["| - | - | 無 | - |"]
```

**現場使用**：

- 只要用手翻轉或接住無人機，就按一下 `m`，再按 ESC 結束。
- 飛完後在 `fix.md` 補一句為什麼介入，例如「往人群飛，手動翻轉停止」。
