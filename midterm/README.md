## `execute_maneuver(drone, actions, next_state=None)`

這個 function 的核心本質是「開迴路（Open-loop）盲飛動作執行器」，專門處理那些「無法靠看 Marker 即時對準，必須照固定距離或角度硬走」的過渡動作（例如：繞過板子、鑽桌底向前衝、旋轉 90 度等）。

它的執行流程與細節如下：

1. **搶佔控制權與煞車**
* 將全域旗標 `is_executing_maneuver = True`，通知 `main()` 迴圈暫停發送 PID 的 RC 速度指令，避免自主追蹤與實體距離指令互相打架。


* 發送 `drone.send_rc_control(0, 0, 0, 0)` 並暫停 0.25 秒，確保無人機先完全停懸、煞住慣性。




2. **循序解析並執行動作清單 (`actions`)**
* 傳入的 `actions` 是一串 Tuple 清單（例如 `[("down", 55), ("forward", 155), ("cw", 90)]`）。


* 每次執行前先確認 `is_flying`，若無人機中途降落或墜落會立刻跳出。


* 根據指令呼叫 Tello SDK 的阻塞式 API（如 `move_right()`、`move_forward()`、`rotate_clockwise()` 等），執行完一個動作後硬性停頓 0.25 秒以穩定姿態。


* 外層包覆 `try-except`，即使單一動作因超距或指令超時報錯，也不會導致整支程式崩潰。




3. **交還控制權並切換狀態機**
* 動作全部完成後，再次歸零 RC 速度懸停。


* 若有指定 `next_state` 則切換到該狀態，否則預設跳至下一狀態（`current_state += 1`）。


* 將 `is_executing_maneuver` 設回 `False`，讓 `main()` 迴圈恢復影像辨識與 PID 控制。


---


## `get_marker_pose(corners, ids, target_id, marker_length, intrinsic, distortion)`
這個函式的核心目的就是「從畫面中多個 ArUco Marker 裡挑出目標 Marker，並算出無人機相對於它的 3D 空間位置偏差與水平旋轉角度」。

每一行程式碼的拆解如下：

**1. 條件檢查與目標過濾**

```python
if ids is None or len(corners) == 0:
    return False, None, None, 0.0, 0.0, 0.0, 0.0

flat_ids = ids.flatten()
if target_id not in flat_ids:
    return False, None, None, 0.0, 0.0, 0.0, 0.0

idx = list(flat_ids).index(target_id)

```

* **防呆回傳**：若當前畫面沒看到任何 Marker，直接回傳 `False`。


* **展平 ID 陣列**：OpenCV 偵測到的 `ids` 結構通常是二維陣列（例如 `[[1], [2]]`），透過 `.flatten()` 拍平為 `[1, 2]`。


* **指定目標鎖定**：賽道上常會同時看到多個 Marker（例如在 State 1 會同時看到 ID 1 與 ID 2，或在 State 5 看到 ID 0 與 ID 3）。這裡用 `index(target_id)` 抓出該階段真正要追蹤的 Marker 索引位置 `idx`。



---

**2. 3D 空間姿態估算 (PnP 求解)**

```python
rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(
    corners, marker_length, intrinsic, distortion
)
rvec = rvecs[idx][0]
tvec = tvecs[idx][0]

```

* 利用四個角點的像素座標、Marker 的實際物理尺寸（15 cm）、相機內參矩陣（`intrinsic`）與畸變係數（`distortion`），解出相對於相機座標系的姿態：


* **`tvec` (平移向量 Translation Vector)**：$[X, Y, Z]$，代表 Marker 相對於無人機鏡頭的 3D 座標（單位：cm）。


* **`rvec` (旋轉向量 Rotation Vector)**：以 Rodrigues 旋轉向量形式記錄 Marker 相對相機的三軸旋轉。





---

**3. 將相機座標轉換成無人機控制誤差**

```python
x_err = tvec[0]
y_err = -tvec[1]
dist = tvec[2]

```

相機座標系標準定義為：$X$ 軸朝右、$Y$ 軸朝下、$Z$ 軸朝前（光軸深處）。

* **`x_err = tvec[0]`**：水平偏差（cm）。數值大於 0 代表 Marker 偏右，無人機需向右平移修正。


* **`y_err = -tvec[1]`**：垂直高度偏差（cm）。因為相機座標 $Y$ 朝下，轉成無人機常理座標（上為正）所以加上負號。數值大於 0 代表 Marker 在上方，無人機需往上升高。


* **`dist = tvec[2]`**：直線深度距離（cm），即無人機正前方與 Marker 的物理距離。



---

**4. 計算平面旋轉角度 (Yaw Degree)**

```python
R, _ = cv2.Rodrigues(rvec)
Z_prime = np.dot(R, np.array([0, 0, 1]))
yaw_deg = math.degrees(math.atan2(Z_prime[0], Z_prime[2]))

```

* **`cv2.Rodrigues(rvec)`**：將 3×1 的旋轉向量展開為 3×3 的旋轉矩陣 $R$。


* **`Z_prime = np.dot(R, [0, 0, 1])`**：取得 Marker 表面法向量（垂直朝向外面的向量）在無人機視野中的投影方向。


* **`math.atan2(Z_prime[0], Z_prime[2])`**：計算此法向量在水平 $X$-$Z$ 平面上的夾角，換算成角度（度數）。


* 若 `yaw_deg` 不為 0，表示無人機鏡頭沒有正對著 Marker 平面（有斜角）。這個角度可以直接丟給 `yaw_pid` 控制無人機原地自轉（Yaw），直到鏡頭垂直正對 Marker。





---

**回傳值**

```python
return True, rvec, tvec, x_err, y_err, dist, yaw_deg

```

回傳是否找到目標（`True/False`），以及繪圖與 PID 所需的 4 個直接控制變數：**水平偏量 (`x_err`)、高度偏量 (`y_err`)、前方距離 (`dist`)、偏航角度 (`yaw_deg`)**。

---

## `class SimplePID`

這個類別是一個專門為 Tello 馬達特性設計的 **PID 閉迴路控制器**，用來把畫面上看到的偏差（例如離 Marker 太遠、太偏左）平滑且精確地轉成無人機的速度數值（-100 到 100）。

整體運作拆解如下：


### 1. `__init__` 與 `reset`：初始化與狀態清空

* **記錄參數**：保存比例（$K_p$）、積分（$K_i$）、微分（$K_d$）增益，以及速度上下限（預設最小輸出 `min_output=12`、最大速度 `max_output=28`）。


* **重置狀態（`reset`）**：在切換賽道狀態（如從跟隨 ID 0 換到鎖定 ID 3）時呼叫，把累積的積分 `integral` 和前次誤差 `prev_error` 歸零，防止上一關的殘留動量影響新關卡的控制。



---

### 2. `update(error, custom_max=None)`：核心計算步驟

#### ① 計算時間差（$dt$）

```python
dt = current_time - self.prev_time
if dt <= 0.001:
    dt = 0.001

```

* 計算兩幀影像間隔的真實秒數 $dt$。


* 加上 `dt <= 0.001` 的防呆機制，避免迴圈跑太快時發生**除以零**的錯誤。



#### ② 標準 PID 三項疊加

$$Output = K_p \times e(t) + K_i \int e(t)\,dt + K_d \frac{de(t)}{dt}$$

* **比例項（P，當前誤差）**：`kp * error`。誤差越大推力越大。


* **積分項（I，抗穩態誤差）**：`integral += error * dt`。若無人機受冷氣風吹偏、一直差一點點對不準，隨時間累積推力來消除殘餘誤差。


* `max(-50.0, min(50.0, self.integral))`：**抗積分飽和（Anti-windup）**，把累積總量鎖在 $\pm 50$ 內，防止長久卡關時積分無限飆高造成超調暴衝。




* **微分項（D，阻尼煞車）**：`derivative = (error - prev_error) / dt`。預測誤差變化的趨勢，當無人機快速逼近目標時提前施加反向力道煞車，防止衝過頭振盪。



---

### 3. 本類別最重要的兩個特殊工程處理

#### ① 死區補償（Deadband Compensation）

```python
if abs(error) > 3.0:
    if 0 < output < self.min_output:
        output = self.min_output
    elif -self.min_output < output < 0:
        output = -self.min_output

```

* **解決硬體缺陷**：Tello 的馬達有「物理死區」，通常給小於 10~12 的速度指令時，螺旋槳推力不足以克服機身摩擦與慣性，無人機會停滯不動。


* **邏輯運作**：只要當前誤差還大於 3 cm/度，只要算出來的輸出介於 0 到 12 之間，就強制拉高到最低門檻 `min_output=12`，保證無人機一定會動；而當誤差小於 3 進入死區內時則不補償，讓它自然停止避免原地抖動。



#### ② 輸出限幅（Clamping）與型別轉換

```python
max_lim = custom_max if custom_max is not None else self.max_output
return int(max(-max_lim, min(max_lim, output)))

```

* **動態限速**：預設限制在 $\pm 28$ 內確保飛行平穩安全；若傳入 `custom_max`（例如手持跟隨 State 5 需要跟上人走路時傳入 35~38），則允許更大的速度上限。


* **轉型整數**：Tello SDK 的 `send_rc_control` 只接受整數（int），最後轉為 `int` 避免 API 報錯。


---

你的理解**完全正確**。被省略的區塊就是整支程式的核心大腦——**賽道狀態機（State Machine 0～11）**，負責判斷當前看到哪個 Marker、計算該往哪裡飛，以及何時觸發換關動作。

你在最後加上印出電池電量也是很實用的做法，能在結束飛行時確認耗電狀況。

---

### 主迴圈框架架構解析

整個 `main()` 內部是一個典型的 **感測（Sense）$\rightarrow$ 思考（Plan）$\rightarrow$ 執行（Act）** 即時控制迴圈，每一幀影像跑一次：

#### 1. 影像擷取與前處理（Sense）

* **防呆讀取**：確認 `frame_read.frame` 是否有收到畫面；若無畫面則等待並略過。


* **色彩空間轉換**：Tello 傳回的是 RGB，OpenCV 視窗顯示需要轉成 BGR，而 Marker 偵測則需要灰階圖 `gray`。


* **標籤偵測**：呼叫 `aruco.detectMarkers()` 抓出畫面中所有 Marker 的角點座標與 ID，並在畫面上框出標籤（`drawDetectedMarkers`）。



#### 2. 決策與狀態機運算（Plan，即省略區塊）

* **速度重置歸零**：每一幀一開始先把 `lr_speed, fwd_speed, up_speed, yaw_speed` 預設為 0。


* **執行權限防護**：檢查 `if not is_executing_maneuver:`。


* 若無人機正在執行鑽桌子或側移等固定開迴路動作（`is_executing_maneuver == True`），主迴圈就不做任何干涉。


* 只有在正常狀態下，才會根據目前的 `current_state`（0～10）尋找對應的 Marker、計算空間誤差，並透過 PID 賦予四軸速度。





#### 3. 抬頭顯示繪製（HUD Display）

* 將當前**賽道狀態編號**、**動作旗標**、**距離/追蹤資訊**以及**四軸實際發送的 RC 速度數值**，直接疊加繪製在 OpenCV 視窗畫面上。


* 呼叫 `cv2.imshow()` 即時呈現鏡頭視角畫面。



#### 4. 控制指令發送與鍵盤監聽（Act）

* 透過 `cv2.waitKey(1)` 偵測是否有鍵盤輸入：


* **有按鍵（手控介入）**：若按 `ESC` 則非同步觸發降落並跳出迴圈；其餘按鍵丟給 `keyboard(drone, key)` 處理手動位移或狀態切換（跳關/退關）。


* **無按鍵（自主飛行）**：只要無人機正在飛、且沒有在做 Maneuver、且尚未抵達終點降落（`current_state < 11`），就呼叫 `drone.send_rc_control(...)` 將算好的 PID 速度送給無人機。





#### 5. 安全釋放與資源清理（Safety & Cleanup）

* **`except KeyboardInterrupt`**：終端機按下 `Ctrl + C` 強制中斷時觸發 `drone.land()` 緊急著陸。


* **`finally`**：無論正常退出還是崩潰，保證一定會執行四軸煞車停懸、關閉影像串流（`streamoff`）、關閉視窗，並執行你加上去的電量查詢。



---

### 補充提醒：最後印電池量的安全寫法

因為跳出迴圈前若是按 ESC 或降落，Tello 可能剛好斷線或正在忙碌，直接呼叫 `drone.get_battery()` 偶爾會拋出逾時 Exception。建議在結尾加上簡單的保護：

```python
try:
    print(f"[SYSTEM] Remaining Battery: {drone.get_battery()}%")
except Exception as e:
    print(f"[SYSTEM] Could not read battery: {e}")

```