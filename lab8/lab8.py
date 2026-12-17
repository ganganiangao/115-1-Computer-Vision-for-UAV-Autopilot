"""
Lab8 - HOG 行人偵測 + Haar-cascade 人臉偵測 + 距離估計 (solvePnP)

用法:
    python lab8.py                      # 筆電 webcam (camera 0)
    python lab8.py --source 1           # 其他 webcam
    python lab8.py --tello              # Tello 鏡頭 (需 djitellopy, 且 calib 要是 Tello 的)
    python lab8.py --image test.jpg     # 單張圖片測試

按鍵:
    q / ESC : 離開
    f       : 人臉距離校正 (人臉站在 --ref-face 公分處時按)
    p       : 人距離校正   (人站在 --ref-person 公分處時按)
    r       : 清除校正係數

距離計算方式:
    把偵測框視為一個「已知真實尺寸的平面矩形」(人臉 / 人體),
    4 個角點的真實座標 (cm) 當 objp, 影像中框的 4 個角當 imgPoints,
    cv2.solvePnP(objp, imgPoints, intrinsic, distortion) -> tvec,
    tvec[2] (Z) 就是相機到目標的距離 (cm)。
"""
import argparse
import os
import sys

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 可調參數 (demo 前依實際量測微調)
# ---------------------------------------------------------------------------
# Haar 人臉框 (大約額頭~下巴 兩頰之間) 對應的真實寬高, 單位 cm
FACE_W_CM = 15
FACE_H_CM = 26.5

# 人的真實身高 (cm)。demo 時換成被量測者的身高
PERSON_H_CM = 175.0
# HOG 預設偵測器 (64x128 視窗) 的框上下會留白, 人大約只佔框高的這個比例
PERSON_IN_BOX_RATIO = 0.80

# HOG 參數
HOG_WIN_STRIDE = (8, 8)
HOG_PADDING = (8, 8)
HOG_SCALE = 1.05
HOG_MIN_WEIGHT = 0.8     # SVM 分數門檻, 濾掉誤判 (誤判多就往 1.0 調)
HOG_PROC_WIDTH = 640     # HOG 處理時把影像縮到這個寬度以加速

# Haar 參數
FACE_SCALE_FACTOR = 1.1
FACE_MIN_NEIGHBORS = 8   # 越大越嚴, 誤判越少
FACE_MIN_SIZE = (60, 60)

# 距離平滑 (指數移動平均), 0~1, 越小越平滑
EMA_ALPHA = 0.3

# 防誤判
MIN_HITS = 3                      # 框要連續出現幾幀才顯示
PERSON_ASPECT = (1.5, 3.5)        # 人框 高/寬 的合理範圍
PERSON_MIN_H = 120                # 人框最小高度 (px)
FACE_RANGE_CM = (20, 200)         # 臉距離合理範圍
PERSON_RANGE_CM = (150, 1000)     # 人距離合理範圍


# ---------------------------------------------------------------------------
# 相機參數
# ---------------------------------------------------------------------------
def load_calibration(path, frame_shape):
    """讀取 Lab4 1.py 存的 calibration_result.xml (節點 intrinsic / distortion)。
    找不到時用約 60 度水平視角估一個內參, 並提示要校正。"""
    if path and os.path.exists(path):
        fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
        K = fs.getNode("intrinsic").mat()
        D = fs.getNode("distortion").mat()
        fs.release()
        if K is not None and K.shape == (3, 3):
            if D is None:
                D = np.zeros((1, 5))
            print(f"[calib] loaded {path}\n{K}")
            return K.astype(np.float64), D.astype(np.float64), True

    h, w = frame_shape[:2]
    f = w / (2 * np.tan(np.deg2rad(60) / 2))
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)
    D = np.zeros((1, 5))
    print(f"[calib] WARNING: '{path}' 找不到, 用估計內參 f={f:.1f}。"
          "請用 Lab4 的 1.py 對這顆鏡頭重新校正, 距離才會準。")
    
    return K, D, False


# ---------------------------------------------------------------------------
# 距離: solvePnP
# ---------------------------------------------------------------------------
def rect_distance(box, real_w, real_h, K, D):
    """box = (x, y, w, h) 是「目標本身」在影像中的範圍 (已去掉留白)。
    回傳相機到該平面目標的距離 (cm)。"""
    x, y, w, h = box
    objp = np.array([[-real_w / 2, -real_h / 2, 0],
                     [ real_w / 2, -real_h / 2, 0],
                     [ real_w / 2,  real_h / 2, 0],
                     [-real_w / 2,  real_h / 2, 0]], dtype=np.float64)
    imgp = np.array([[x, y],
                     [x + w, y],
                     [x + w, y + h],
                     [x, y + h]], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(objp, imgp, K, D,
                                  flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    return float(tvec[2][0])


def face_distance(box, K, D):
    return rect_distance(box, FACE_W_CM, FACE_H_CM, K, D)


def person_distance(box, K, D):
    x, y, w, h = box
    # 去掉 HOG 框上下的留白, 只留下人實際佔的高度
    ph = h * PERSON_IN_BOX_RATIO
    py = y + (h - ph) / 2
    # 人的寬度不固定, 讓真實寬度跟框的長寬比一致 -> 距離主要由身高決定
    real_w = PERSON_H_CM * (w / ph)
    return rect_distance((x, py, w, ph), real_w, PERSON_H_CM, K, D)


# ---------------------------------------------------------------------------
# 偵測
# ---------------------------------------------------------------------------
class Detector:
    def __init__(self, cascade_path):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            sys.exit(f"讀不到 Haar cascade: {cascade_path}")

    def people(self, frame):
        h, w = frame.shape[:2]
        s = min(1.0, HOG_PROC_WIDTH / w)
        small = cv2.resize(frame, None, fx=s, fy=s) if s < 1.0 else frame
        rects, weights = self.hog.detectMultiScale(
            small,
            winStride=HOG_WIN_STRIDE,
            padding=HOG_PADDING,
            scale=HOG_SCALE,
            useMeanshiftGrouping=False)
        if len(rects) == 0:
            return []
        weights = np.array(weights).reshape(-1)
        boxes = [tuple(int(v / s) for v in r) for r in rects]
        # 非極大值抑制, 去掉重疊框
        idx = cv2.dnn.NMSBoxes(boxes, weights.tolist(), HOG_MIN_WEIGHT, 0.4)
        idx = np.array(idx).reshape(-1)
        out = []
        for i in idx:
            x, y, bw, bh = boxes[i]
            # 長寬比要像站著的人, 而且不能太小
            if PERSON_ASPECT[0] < bh / bw < PERSON_ASPECT[1] and bh > PERSON_MIN_H:
                out.append(boxes[i])
        return out

    def faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        rects = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=FACE_SCALE_FACTOR,
            minNeighbors=FACE_MIN_NEIGHBORS,
            minSize=FACE_MIN_SIZE)
        rects = [tuple(int(v) for v in r) for r in rects]
        # 由大到小, 中心落在已保留框內的小框 (重複偵測) 丟掉
        rects.sort(key=lambda r: r[2] * r[3], reverse=True)
        keep = []
        for (x, y, w, h) in rects:
            cx, cy = x + w / 2, y + h / 2
            if any(kx < cx < kx + kw and ky < cy < ky + kh
                   for kx, ky, kw, kh in keep):
                continue
            keep.append((x, y, w, h))
        return keep


# ---------------------------------------------------------------------------
# 簡單平滑: 用 IoU 把這一幀的框跟上一幀配對, 對距離做 EMA
# ---------------------------------------------------------------------------
def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class Smoother:
    def __init__(self, min_hits=MIN_HITS):
        self.prev = []          # [(box, dist, hits)]
        self.min_hits = min_hits

    def update(self, items):
        out = []
        for box, d in items:
            if d is None:
                continue
            hits = 1
            best = max(self.prev, key=lambda p: iou(p[0], box), default=None)
            if best is not None and iou(best[0], box) > 0.3:
                d = EMA_ALPHA * d + (1 - EMA_ALPHA) * best[1]
                hits = best[2] + 1
            out.append((box, d, hits))
        self.prev = out
        # 連續出現 min_hits 幀以上才回傳 (誤判通常只閃一兩幀)
        return [(b, d) for b, d, h in out if h >= self.min_hits]


# ---------------------------------------------------------------------------
# 影像來源
# ---------------------------------------------------------------------------
class Source:
    def __init__(self, args):
        self.tello = None
        self.cap = None
        self.image = None
        if args.image:
            self.image = cv2.imread(args.image)
            if self.image is None:
                sys.exit(f"讀不到圖片 {args.image}")
        elif args.tello:
            from djitellopy import Tello
            self.tello = Tello()
            self.tello.connect()
            print("battery:", self.tello.get_battery())
            self.tello.streamon()
            self.reader = self.tello.get_frame_read()
        else:
            self.cap = cv2.VideoCapture(args.source)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            if not self.cap.isOpened():
                sys.exit(f"開不了攝影機 {args.source}")

    def read(self):
        if self.image is not None:
            return self.image.copy()
        if self.tello is not None:
            f = self.reader.frame
            # djitellopy 給的是 RGB
            return None if f is None else cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
        ok, f = self.cap.read()
        return f if ok else None

    def release(self):
        if self.cap is not None:
            self.cap.release()
        if self.tello is not None:
            self.tello.streamoff()
            self.tello.end()


# ---------------------------------------------------------------------------
def put_text(img, text, org, color, scale=0.7):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, 2, cv2.LINE_AA)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=int, default=0)
    ap.add_argument("--tello", action="store_true")
    ap.add_argument("--image", type=str, default=None)
    ap.add_argument("--calib", type=str,
                    default=os.path.join(here, "calibration_result.xml"))
    ap.add_argument("--cascade", type=str,
                    default=os.path.join(here, "haarcascade_frontalface_default.xml"))
    ap.add_argument("--height", type=float, default=None,
                    help="被量測者身高 cm (預設 175)")
    ap.add_argument("--ref-face", type=float, default=50.0,
                    help="按 f 校正時臉到鏡頭的實際距離 cm")
    ap.add_argument("--ref-person", type=float, default=300.0,
                    help="按 p 校正時人到鏡頭的實際距離 cm")
    ap.add_argument("--no-face", action="store_true")
    ap.add_argument("--no-person", action="store_true")
    args = ap.parse_args()

    global PERSON_H_CM
    if args.height:
        PERSON_H_CM = args.height

    src = Source(args)
    det = Detector(args.cascade)

    frame = None
    while frame is None:
        frame = src.read()
    K, D, _ = load_calibration(args.calib, frame.shape)

    print("frame size:", frame.shape[1], "x", frame.shape[0])

    face_k, person_k = 1.0, 1.0   # 校正係數 (按 f / p 設定)
    face_sm, person_sm = Smoother(), Smoother()

    while True:
        frame = src.read()
        if frame is None:
            continue
        vis = frame.copy()

        # ---- 人 (HOG) ----
        people = []
        if not args.no_person:
            boxes = det.people(frame)
            people = person_sm.update(
                [(b, person_distance(b, K, D)) for b in boxes])
            people = [(b, d) for b, d in people
                      if PERSON_RANGE_CM[0] < d * person_k < PERSON_RANGE_CM[1]]
            for (x, y, w, h), d in people:
                d *= person_k
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 255), 2)
                put_text(vis, f"person {d / 100:.2f} m", (x, max(20, y - 8)),
                         (0, 255, 255))

        # ---- 人臉 (Haar) ----
        faces = []
        if not args.no_face:
            boxes = det.faces(frame)
            faces = face_sm.update(
                [(b, face_distance(b, K, D)) for b in boxes])
            faces = [(b, d) for b, d in faces
                     if FACE_RANGE_CM[0] < d * face_k < FACE_RANGE_CM[1]]
            for (x, y, w, h), d in faces:
                d *= face_k
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
                put_text(vis, f"face {d:.1f} cm", (x, max(20, y - 8)),
                         (0, 255, 0))

        put_text(vis, f"k_face={face_k:.3f} k_person={person_k:.3f}  "
                      "[f]/[p] calib  [r] reset  [q] quit",
                 (10, vis.shape[0] - 10), (255, 255, 255), 0.5)
        cv2.imshow("Lab8", vis)

        key = cv2.waitKey(0 if args.image else 1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("f") and faces:
            raw = max(faces, key=lambda t: t[0][2] * t[0][3])[1]
            face_k = args.ref_face / raw
            print(f"[calib] face raw={raw:.1f}cm -> k_face={face_k:.3f}")
        elif key == ord("p") and people:
            raw = max(people, key=lambda t: t[0][2] * t[0][3])[1]
            person_k = args.ref_person / raw
            print(f"[calib] person raw={raw:.1f}cm -> k_person={person_k:.3f}")
        elif key == ord("r"):
            face_k, person_k = 1.0, 1.0
        if args.image and key not in (ord("f"), ord("p"), ord("r")):
            break

    src.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()