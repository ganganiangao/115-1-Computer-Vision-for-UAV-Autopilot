# UAV Lab8 筆記：HOG + Haar + solvePnP 距離估計
未使用 YOLO 或深度學習，純粹用「傳統 CV + 幾何公式」做偵測與測距：

1. 行人偵測 (HOG + SVM)

    - cv2.HOGDescriptor + 預設行人 SVM 分類器

    - 靠邊緣梯度方向判斷直立人體輪廓

    - 後處理：NMS 去重疊、分數門檻 (HOG_MIN_WEIGHT = 0.8)、高寬比 (1.5 ~ 3.5) 與最小高度過濾

2. 人臉偵測 (Haar-cascade)

    - haarcascade_frontalface_default.xml

    - 轉灰階並做 equalizeHist 增強對比

    - 靠五官明暗對比規律偵測正面人臉，用 minNeighbors = 8 與中心重疊檢查濾除誤判

3. 距離估計 (solvePnP)

    - 將偵測框視為已知真實尺寸的平面矩形：

      - 人臉：寬 15 cm × 高 26.5 cm

      - 人體：預設身高 175 cm（扣上下留白，人佔框高 80%）

    - 代入 calibration_result.xml 的內參 K 與畸變 D，呼叫 cv2.solvePnP(SOLVEPNP_IPPE)，取 tvec[2] 當作距離 (cm)

4. 平滑與防誤判

    - 用 IoU 配對前後幀，連續出現 3 幀 (MIN_HITS = 3) 才畫框

    - 距離做 EMA 平滑 (EMA_ALPHA = 0.3)

操作按鍵：
```
    - f / p：依 --ref-face / --ref-person 距離校正倍率係數
    - r：清除校正係數
    - q / ESC：離開
```
備註：--image 模式下因 MIN_HITS = 3，需多按幾次 r/f/p 才會累積滿 3 幀顯示框；傳統 HOG/Haar 對低對比白底、側臉或眼鏡較容易漏抓。