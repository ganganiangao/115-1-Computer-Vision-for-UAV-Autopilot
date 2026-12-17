"""把 lab9 訓練好的 YOLOv7 權重匯出成 ONNX，讓飛行程式只靠 OpenCV (cv2.dnn) 就能推論。

飛行筆電不需要執行這支程式，也不需要安裝 PyTorch；只有重新訓練權重後才要重跑。
在有 PyTorch 的環境執行：
    conda activate lab9
    python final/export_doll_onnx.py
輸入固定為 1x3x480x640 (Tello 960x720 等比例縮小，不需要補邊)，RGB、0~1。
只匯出三個輸出頭的原始卷積結果 (1x21x60x80、1x21x30x40、1x21x15x20)：
舊版 cv2.dnn 無法解析 YOLOv7 的解碼層，所以解碼改由 vision.py 的 DollDetector 用 numpy 完成。
"""
import functools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LAB9 = os.path.join(os.path.dirname(HERE), "lab9")
sys.path.insert(0, LAB9)

import torch  # noqa: E402

# best.pt 是自己訓練的檔案；torch >= 2.6 預設 weights_only=True 會拒絕載入整個模型
torch.load = functools.partial(torch.load, weights_only=False)

from models.experimental import attempt_load  # noqa: E402

# yolov7 的 attempt_load 會把路徑轉成小寫，所以切到 lab9/ 用全小寫的相對路徑
WEIGHTS = "runs/train/yolov7-lab09/weights/best.pt"
OUTPUT = os.path.join(HERE, "models", "doll_yolov7_tiny_640x480.onnx")


def nearest_upsample_as_deconv(model):
    """把最近鄰 Upsample 換成等價的反卷積；舊版 cv2.dnn 讀不懂 Resize 的動態尺寸。"""
    channels = {}

    def remember(module, inputs):
        channels[module] = inputs[0].shape[1]

    ups = [(parent, name, child) for parent in model.modules()
           for name, child in parent.named_children() if isinstance(child, torch.nn.Upsample)]
    hooks = [child.register_forward_pre_hook(remember) for _, _, child in ups]
    with torch.no_grad():
        model(torch.zeros(1, 3, 480, 640))
    for hook in hooks:
        hook.remove()
    for parent, name, child in ups:
        n, k = channels[child], int(child.scale_factor)
        deconv = torch.nn.ConvTranspose2d(n, n, k, stride=k, groups=n, bias=False)
        torch.nn.init.ones_(deconv.weight)
        for attr in ("f", "i", "type", "np"):      # yolov7 的 forward_once 需要這些欄位
            if hasattr(child, attr):
                setattr(deconv, attr, getattr(child, attr))
        setattr(parent, name, deconv.eval())
    print("replaced upsample layers:", len(ups))


def main():
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    os.chdir(LAB9)
    model = attempt_load(WEIGHTS, map_location="cpu").float().eval()
    print("classes:", model.names)
    dummy = torch.zeros(1, 3, 480, 640)

    nearest_upsample_as_deconv(model)
    detect = model.model[-1]
    # anchor 與 stride 要和 vision.py 的 DollDetector 相同
    print("strides:", detect.stride.tolist())
    print("anchors:", detect.anchor_grid.view(detect.nl, -1, 2).tolist())
    detect.forward = lambda feats: tuple(detect.m[i](feats[i]) for i in range(detect.nl))

    with torch.no_grad():
        torch.onnx.export(model, dummy, OUTPUT, opset_version=12,
                          input_names=["image"], output_names=["p3", "p4", "p5"],
                          do_constant_folding=True, dynamo=False)
    print("saved:", os.path.normpath(OUTPUT), os.path.getsize(OUTPUT) // 1024, "KB")


if __name__ == "__main__":
    main()
