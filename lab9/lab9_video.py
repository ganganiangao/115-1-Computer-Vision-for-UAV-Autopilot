import argparse
import time

import cv2
import numpy as np
import torch
from numpy import random
from torchvision import transforms

from models.experimental import attempt_load
from utils.datasets import letterbox
from utils.general import non_max_suppression_kpt, scale_coords
from utils.plots import plot_one_box

parser = argparse.ArgumentParser()
parser.add_argument('--weights', default='runs/train/yolov7-lab09/weights/best.pt')
parser.add_argument('--source', required=True, help='輸入影片路徑')
parser.add_argument('--output', default='output.mp4', help='輸出影片路徑')
parser.add_argument('--conf', type=float, default=0.25)
parser.add_argument('--iou', type=float, default=0.65)
parser.add_argument('--img-size', type=int, default=640)
parser.add_argument('--show', action='store_true', help='同時開視窗顯示 (需要有螢幕)')
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
model = attempt_load(args.weights, map_location=device)
model = model.half().to(device) if device == "cuda" else model.float().to(device)
model.eval()
names = model.module.names if hasattr(model, 'module') else model.names
random.seed(0)
colors = [[random.randint(0, 255) for _ in range(3)] for _ in names]

cap = cv2.VideoCapture(args.source)
if not cap.isOpened():
    raise SystemExit(f'無法開啟影片: {args.source}')
fps = cap.get(cv2.CAP_PROP_FPS) or 30
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
writer = None

n = 0
t0 = time.time()
while True:
    ret, frame = cap.read()
    if not ret:
        break
    if writer is None:  # 用第一幀的實際尺寸建立輸出 (手機直式影片會自動轉正)
        h, w = frame.shape[:2]
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    img = letterbox(frame, (args.img_size, args.img_size), stride=64, auto=True)[0]
    img = np.ascontiguousarray(img[:, :, ::-1])  # BGR -> RGB (訓練時用的是 RGB)
    img = transforms.ToTensor()(img).to(device).unsqueeze(0)
    img = img.half() if device == "cuda" else img.float()

    with torch.no_grad():
        pred = model(img)[0]
    det = non_max_suppression_kpt(pred, args.conf, args.iou)[0]

    if len(det):
        det[:, :4] = scale_coords(img.shape[2:], det[:, :4], frame.shape).round()
        for *xyxy, conf, cls in det:
            label = f'{names[int(cls)]} {conf:.2f}'
            plot_one_box(xyxy, frame, label=label, color=colors[int(cls)], line_thickness=2)

    writer.write(frame)
    n += 1
    if n % 30 == 0:
        print(f'{n}/{total} frames, {n / (time.time() - t0):.1f} FPS')
    if args.show:
        cv2.imshow("Detected", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
if writer is not None:
    writer.release()
cv2.destroyAllWindows()
print(f'完成: {n} frames -> {args.output}')

