"""第二段：沿牆上黑線飛行。

兩條路線都是固定的，所以把路線拆成「有順序、有方向的線段」(leg)，一次只飛一段：
  1. 把影像旋轉成「目前這段的前進方向朝右」，只追蹤大致水平的黑線。
     方向相反的線或支線在這個座標裡不會被選中，因此不會倒飛。
  2. 在這條線上尋找「往下一段方向分出去的黑線」，那就是要轉彎的位置 (joint)。
     不是下一段方向的岔路會被忽略，等於直接通過。
  3. 畫面中心到達 joint 就換下一段。最後一段看到 Marker 2 即結束。

角度是影像座標：右 0、下 90、左 180、上 -90。
"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

import config as cfg

SCALE = 0.5                             # 追線用半解析度 480x360
W, H = int(cfg.FRAME_W * SCALE), int(cfg.FRAME_H * SCALE)
CENTER = np.array([W / 2.0, H / 2.0])

ROUTES = {                              # (名稱, 方向)；最後一段接到 Marker 2
    # 斜線角度：PDF 牆面圖與 Lab11 實飛影像量到的值有差異，取中間並給容許範圍
    "gingerbread": [("up from M1", -90), ("base left", 180), ("diag up-left", -126), ("short right", 0),
                    ("diag to peak", -145), ("trunk down", 90), ("left to M2", 180)],
    "snorlax": [("up from M1", -90), ("base left", 180), ("trunk up", -90), ("diag from peak", 145),
                ("short right", 0), ("diag down-left", 128), ("left to M2", 180)],
}
LEG_TOL = 20                            # 線段方向容許誤差
TURN_TOL = 16                           # 找下一段方向時的容許誤差

U0, U1, VR = -110, 220, 135             # 旋轉後影像的範圍：u 沿前進方向，v 為其右手側
COL_STEP = 2
RAY_LEN = 68                            # 夠長才能分辨只差 34 度的兩條支線 (樹幹與斜線)


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def unit(deg):
    r = math.radians(deg)
    return np.array([math.cos(r), math.sin(r)])


def to_leg(p, deg):
    """影像點 -> (u, v)"""
    d, e = unit(deg), np.asarray(p, float) - CENTER
    return float(e @ d), float(e @ np.array([-d[1], d[0]]))


def to_image(u, v, deg):
    d = unit(deg)
    return CENTER + u * d + v * np.array([-d[1], d[0]])


def line_mask(gray, markers, thresh):
    """黑線遮罩 (半解析度)。marker 與固定它的膠帶先塗掉。"""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blur, thresh, 255, cv2.THRESH_BINARY_INV)
    for m in markers:
        pad = cfg.MARKER_PAD * m.size
        (x0, y0), (x1, y1) = m.corners.min(0) - pad, m.corners.max(0) + pad
        if m.id == cfg.ID_WALL_START:       # 下方的娃娃有深色部分 (卡比獸)，不能當成黑線
            x0, x1, y1 = x0 - 0.8 * m.size, x1 + 0.8 * m.size, mask.shape[0]
        cv2.rectangle(mask, (int(x0), int(y0)), (int(x1), int(y1)), 0, -1)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.MORPH_KERNEL, cfg.MORPH_KERNEL))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)        # 去掉木板接縫
    mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_AREA)
    return cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)[1]


def rotate(mask, deg):
    d = unit(deg)
    n = np.array([-d[1], d[0]])
    # 輸出像素 (x, y) = (u - U0, v + VR) 對應到原圖 CENTER + u*d + v*n
    o = CENTER + U0 * d - VR * n
    m = np.array([[d[0], n[0], o[0]], [d[1], n[1], o[1]]])
    return cv2.warpAffine(mask, m, (U1 - U0, 2 * VR), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)


@dataclass
class Trace:
    v0: float           # 線在 u=0 的 v
    slope: float
    u_start: float
    u_end: float
    width: float        # 平均線寬 (半解析度 px)
    n: int


def column_runs(rot):
    """每隔 COL_STEP 欄，列出黑色區段的 (中心 v, 寬度)。"""
    runs = {}
    cols = range(0, rot.shape[1], COL_STEP)
    padded = np.zeros((rot.shape[0] + 2, rot.shape[1]), np.int8)
    padded[1:-1] = rot > 0
    edge = np.diff(padded, axis=0)
    for c in cols:
        col = edge[:, c]
        a, b = np.flatnonzero(col == 1), np.flatnonzero(col == -1)
        runs[c + U0] = [((i + j - 1) / 2.0 - VR, float(j - i)) for i, j in zip(a, b)]
    return runs


def grow(runs, u, v, step, width, max_slope):
    """從種子往單一方向延伸。遇到較寬的區段 (岔路、轉角) 只要仍蓋住預測位置就通過。"""
    pts, last_u, slope, reach, thick = [], u, 0.0, u, 0
    pv = v
    while True:
        u += step
        if u not in runs:
            break
        pred = pv + slope * (u - last_u)
        best = min(runs[u], key=lambda r: abs(r[0] - pred), default=None)
        if best is not None and best[1] <= 1.4 * width and abs(best[0] - pred) <= 2.2 + 0.1 * abs(u - last_u):
            pts.append((u, best[0], best[1]))
            pv, last_u, reach, thick = best[0], u, u, 0
            if len(pts) >= 8:
                seg = pts[-20:]
                slope = float(np.clip((seg[-1][1] - seg[0][1]) / (seg[-1][0] - seg[0][0]), -max_slope, max_slope))
            continue
        if any(abs(c - pred) <= w / 2 + 1 and w > 1.2 * width for c, w in runs[u]):
            thick += COL_STEP
            reach = u
            if thick > 60:
                break
            continue
        if abs(u - reach) > 8:          # 真的沒有線了
            break
    return pts, reach


def trace_line(runs, v_pred, width, max_jump=85.0):
    """在旋轉後的影像中，找出最接近預測位置、方向符合目前線段的黑線。"""
    max_slope = math.tan(math.radians(LEG_TOL))
    best, best_cost = None, 1e9
    tried = []
    for seed in (20, 40, 60, 80, 100, 0, -20, -40):        # 較遠的種子：線的前段可能被 marker 遮住
        for v, w in runs.get(seed, ()):
            if w > 1.45 * width or w < 0.4 * width or any(abs(v - t.v0 - t.slope * seed) < 4 for t in tried):
                continue
            fp, u_end = grow(runs, seed, v, COL_STEP, width, max_slope)
            bp, u_start = grow(runs, seed, v, -COL_STEP, width, max_slope)
            pts = np.array(bp[::-1] + [(seed, v, w)] + fp)
            if len(pts) * COL_STEP < 24:
                continue
            near = pts[(pts[:, 0] > -60) & (pts[:, 0] < 110)]
            if len(near) < 8:
                near = pts
            slope, v0 = np.polyfit(near[:, 0], near[:, 1], 1)
            if abs(slope) > max_slope or np.abs(near[:, 1] - v0 - slope * near[:, 0]).mean() > 3.0:
                continue
            t = Trace(float(v0), float(slope), u_start, u_end,
                      float(near[:, 2].mean() * math.cos(math.atan(slope))), len(pts))
            tried.append(t)
            cost = abs(v0 - v_pred) + 50 * abs(slope) + max(0, 60 - (u_end - u_start)) * 0.5
            if cost < best_cost:
                best, best_cost = t, cost
    return best if best is not None and abs(best.v0 - v_pred) < max_jump else None


def find_joints(rot, tr, turn):
    """沿著目前的線，找往 turn (相對角度) 方向分出去的黑線。回傳分岔點的 u。"""
    us = np.arange(max(-60, tr.u_start), min(U1 - 5, tr.u_end + 3), 3.0)
    if not len(us):
        return []
    angles = np.radians(turn + np.arange(-TURN_TOL, TURN_TOL + 1, 4))
    r0 = min(48.0, (tr.width / 2 + 4) / max(0.2, abs(math.sin(math.radians(turn)))))
    r = r0 + np.arange(0, RAY_LEN, 3.0)
    uu = us[:, None, None] + r[None, None, :] * np.cos(angles)[None, :, None]
    vv = (tr.v0 + tr.slope * us)[:, None, None] + r[None, None, :] * np.sin(angles)[None, :, None]
    x, y = np.rint(uu - U0).astype(int), np.rint(vv + VR).astype(int)
    ok = (x >= 0) & (x < rot.shape[1]) & (y >= 0) & (y < rot.shape[0])
    hit = np.zeros(x.shape, bool)
    hit[ok] = rot[y[ok], x[ok]] > 0
    fill = hit.mean(axis=2)                                 # [u, 角度]
    good = fill >= 0.92
    joints = []
    idx = np.flatnonzero(good.any(axis=1))
    for group in np.split(idx, np.flatnonzero(np.diff(idx) > 4) + 1) if len(idx) else []:
        a = int(good[group].sum(axis=0).argmax())           # 最吻合支線方向的那個角度
        joints.append(float(us[group[good[group, a]]].mean()))
    return joints


@dataclass
class LineCmd:
    status: str
    lr: float = 0.0
    ud: float = 0.0
    lost: bool = False
    cross_cm: float = 0.0
    joint_u: float = None
    dist: float = None          # 由線寬估計的離牆距離
    last_leg: bool = False
    draw: dict = field(default_factory=dict)


class WallLineFollower:
    def __init__(self, route, focal):
        self.route_name, self.legs = route, ROUTES[route]
        self.focal = focal * SCALE
        self.k_width = cfg.TAPE_CM * self.focal             # 線寬(px) x 距離(cm)
        self._k_samples = []
        self.dist = cfg.WALL_DIST
        self.width = self.k_width / self.dist
        self.leg = 0
        self.log = []                                       # 給 mission 印出的事件
        self._enter_leg(0, 0.0, None)

    # ---- 線段管理
    def _enter_leg(self, i, v_pred, t):
        self.leg, self.v = i, v_pred
        self.t_leg, self.t_seen = t, t
        self.joint, self.joint_n, self.joint_t = None, 0, -1e9
        self.ignore, self.ignore_miss, self.frames = None, 0, 0
        self.rate, self.prev = 0.0, None

    def jump(self, step, t):
        self._enter_leg(int(np.clip(self.leg + step, 0, len(self.legs) - 1)), 0.0, t)

    @property
    def last_leg(self):
        return self.leg == len(self.legs) - 1

    # ---- 距離
    def calibrate(self, marker_dist):
        """剛離開 Marker 1、還看得到它的時候，用 marker 測距校正線寬。"""
        if marker_dist and self.width and len(self._k_samples) < 40:
            self._k_samples.append(marker_dist * self.width)
            if len(self._k_samples) >= 8:
                self.k_width = float(np.median(self._k_samples))

    # ---- joint 追蹤
    def _update_joint(self, joints, t):
        """剛轉進新線段時，起點附近可能就有一條與下一個方向相同的線，那不是要轉彎的地方。"""
        self.frames += 1
        joints = [u for u in joints if u > -45]
        if self.frames <= 6 and self.ignore is None:
            near = [u for u in joints if u < 60]
            if near:
                self.ignore = min(near, key=abs)
        if self.ignore is not None:
            same = [u for u in joints if abs(u - self.ignore) < 22]
            if same:
                self.ignore = min(same, key=lambda u: abs(u - self.ignore))
                joints.remove(self.ignore)
                self.ignore_miss = 0
            else:
                self.ignore_miss += 1
                if self.ignore_miss > 8 or self.ignore < -35:
                    self.ignore = None
        if self.joint is not None and t - self.joint_t < 0.7:
            same = [u for u in joints if abs(u - self.joint) < 35]
            if same:
                self.joint = min(same, key=lambda u: abs(u - self.joint))
                self.joint_n, self.joint_t = self.joint_n + 1, t
            return
        self.joint, self.joint_n = None, 0
        # 第一次看到的 joint 必須在前方；只有離開起點夠久才接受突然出現在腳下的
        fresh = [u for u in joints if u > 20 or (self.ignore is None and t - self.t_leg > 2.0)]
        if fresh:
            self.joint, self.joint_n, self.joint_t = min(fresh), 1, t

    # ---- 每幀更新
    def update(self, mask, t, marker_dist=None):
        if marker_dist:                                     # 看得到 marker 時以它的測距為準
            self.width = float(np.clip(self.width, 0.7 * self.k_width / marker_dist, 1.4 * self.k_width / marker_dist))
        if self.t_leg is None:
            self.t_leg = self.t_seen = t
        name, deg = self.legs[self.leg]
        rot = rotate(mask, deg)
        # 剛剛還看得到線時，位置不會突然跳走；丟線越久，允許的範圍越大
        tr = trace_line(column_runs(rot), self.v, self.width, min(95.0, 30.0 + 90.0 * (t - self.t_seen)))
        tag = f"leg{self.leg + 1}/{len(self.legs)} {name}"
        if tr is None:
            return self._lost(tag, deg, t)
        self.t_seen = t
        self.v = tr.v0
        if tr.n >= 12:
            w0 = cfg.TAPE_CM * self.focal / cfg.WALL_DIST
            self.width += 0.25 * (float(np.clip(tr.width, 0.5 * w0, 2.2 * w0)) - self.width)
        self.dist = float(np.clip(self.k_width / self.width, 35, 200))
        px_cm = self.focal / self.dist

        turn = None
        if not self.last_leg:
            turn = wrap(self.legs[self.leg + 1][1] - deg)
            self._update_joint(find_joints(rot, tr, turn), t)
            arrived = self.joint is not None and self.joint_n >= 2 and self.joint <= 10 and abs(tr.v0) < 45
            if arrived:
                p = to_image(self.joint, tr.v0 + tr.slope * self.joint, deg)
                new = self.legs[self.leg + 1]
                self.log.append(f"轉彎 {name} -> {new[0]} (joint {self.joint:+.0f}px, 本段 {t - self.t_leg:.1f}s)")
                self._enter_leg(self.leg + 1, to_leg(p, new[1])[1], t)
                return LineCmd(f"TURN -> {new[0]}", dist=self.dist, last_leg=self.last_leg,
                               draw=dict(deg=new[1], joint=p))

        # 垂直於線的修正 (cm)，微分項負責煞車
        cross = tr.v0 / px_cm
        if self.prev is not None and 0.005 < t - self.prev[0] < 0.4:
            dt = t - self.prev[0]
            a = dt / (0.15 + dt)
            self.rate += a * ((cross - self.prev[1]) / dt - self.rate)
        self.prev = (t, cross)
        p = math.copysign(max(0.0, abs(cross) - 1.0), cross)
        corr = float(np.clip(cfg.LINE_KP * p + cfg.LINE_KD * self.rate, -cfg.LINE_CORR_MAX, cfg.LINE_CORR_MAX))

        # 沿線速度：離轉角或線尾越近越慢，偏離越多越慢
        ahead = (tr.u_end - tr.width / 2) if self.joint is None else self.joint
        ahead_cm = ahead / px_cm
        speed = float(np.clip(cfg.LINE_SLOW + 1.1 * (ahead_cm - 8.0), cfg.LINE_SLOW, cfg.LINE_CRUISE))
        speed *= float(np.clip(1.25 - abs(cross) / 14.0, 0.0, 1.0))
        status = f"{tag} | TRACE"
        if self.joint is None and ahead < 6 and not self.last_leg:
            speed, status = 0.0, f"{tag} | LINE END"        # 到線尾卻沒看到下一段：停住等辨識
            self.t_seen = min(self.t_seen, self.joint_t if self.joint_t > 0 else self.t_seen)
        along = unit(deg + math.degrees(math.atan(tr.slope)))
        vel = speed * along + corr * np.array([-along[1], along[0]])
        a0, a1 = to_image(tr.u_start, tr.v0 + tr.slope * tr.u_start, deg), to_image(tr.u_end, tr.v0 + tr.slope * tr.u_end, deg)
        joint_p = None if self.joint is None else to_image(self.joint, tr.v0 + tr.slope * self.joint, deg)
        return LineCmd(status, float(vel[0]), float(-vel[1]), False, cross, self.joint, self.dist, self.last_leg,
                       dict(deg=deg, line=(a0, a1), joint=joint_p, vel=vel, turn=turn))

    def _lost(self, tag, deg, t):
        """看不到線：先往最後看到線的那一側回去，再沿原方向倒退一點，之後停住。"""
        gone = t - self.t_seen
        self.prev, self.rate = None, 0.0
        n = unit(deg + 90)
        vel = np.zeros(2)
        if gone < 1.5 and abs(self.v) > 12:
            vel = math.copysign(11, self.v) * n
        elif 1.0 < gone < 3.0:
            vel = -10 * unit(deg)
        return LineCmd(f"{tag} | LOST {gone:.1f}s", float(vel[0]), float(-vel[1]), True, self.v, None,
                       self.dist, self.last_leg, dict(deg=deg, vel=vel))


def draw_overlay(mask, cmd):
    """把追線結果畫在遮罩上，給錄影右半邊使用。"""
    img = cv2.cvtColor(mask // 2, cv2.COLOR_GRAY2BGR)
    c = tuple(int(v) for v in CENTER)
    pt = lambda p: (int(round(p[0])), int(round(p[1])))
    d = cmd.draw
    if "line" in d:
        cv2.line(img, pt(d["line"][0]), pt(d["line"][1]), (0, 255, 0), 2)
    if d.get("joint") is not None:
        cv2.circle(img, pt(d["joint"]), 8, (0, 0, 255), 2)
        if d.get("turn") is not None:
            cv2.arrowedLine(img, pt(d["joint"]), pt(d["joint"] + 40 * unit(d["deg"] + d["turn"])), (0, 0, 255), 2)
    if "vel" in d:
        cv2.arrowedLine(img, c, pt(CENTER + 2.5 * np.asarray(d["vel"])), (255, 0, 255), 2)
    cv2.drawMarker(img, c, (0, 255, 255), cv2.MARKER_CROSS, 16, 1)
    return img
