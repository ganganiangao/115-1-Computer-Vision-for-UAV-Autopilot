"""牆上黑線骨架追蹤模組（升級自 Lab11 v3，支援卡比獸 / 薑餅人雙路線）。

相較 lab11_3_rec.py 之核心改進（詳見 results/.../fix.md）：
1. 支援雙路線三岔口表：
   - 薑餅人 (gingerbread)：RIGHT->UP-LEFT -> 右側鋸齒 -> PEAK->DOWN -> BASE->LEFT -> LEFT->STRAIGHT
   - 卡比獸 (snorlax)：RIGHT->STRAIGHT -> BASE->UP -> PEAK->DOWN-LEFT -> 左側鋸齒 -> LEFT-DIAG->LEFT
2. 根除銳角實心黑三角突刺（`>` 與 `<`）：
   - SPUR_LENGTH 24 -> 38px，MIN_FORK_ARM_LEN 26 -> 40px，並強化迭代端點剪枝
   - 消除 run_lab11_v3_20261215_215114 F:923..997 的 UNKNOWN FORK / 假岔口停頓
3. 加入 Anti-Reverse Guard（防直線 180° 倒飛鎖錯反向軌跡，同時放行 150° 銳角）
4. 提速並消除 215114 垂直下降 30 秒龜速瓶頸（提高巡航/彎道速度、MIN_MOVE_RC 與微積分消靜差）
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations
import math
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from . import config_v7 as cfg
except ImportError:
    import config_v7 as cfg

MATCH_OFFSETS_ARR = np.array(cfg.MATCH_OFFSETS)


@dataclass
class Marker2D:
    center: np.ndarray
    size: float


@dataclass
class Plan:
    status: str
    rc: tuple = cfg.HOVER
    path: Optional[np.ndarray] = None
    anchor: Optional[np.ndarray] = None
    target: Optional[np.ndarray] = None
    land: bool = False
    junction: Optional[np.ndarray] = None
    cross_error: float = 0.0
    correction: float = 0.0


@dataclass
class Track:
    points: np.ndarray
    forks: list                  # [(路徑索引, 出口名稱)]
    blocked_start: bool = False
    blocked_end: bool = False


class CrossTrackPID:
    """強阻尼法向控制器：P 項具平順死區、微 I 項消長段靜差、D 項用原始誤差低通微分防震盪。"""

    def __init__(self):
        self.gains = (cfg.LINE_KP, cfg.LINE_KI, cfg.LINE_KD)
        self.reset()

    def reset(self):
        self.last_time = None
        self.last_normal = None
        self.last_error = 0.0
        self.integral = 0.0
        self.rate = 0.0

    def update(self, error: float, normal: np.ndarray, now: float) -> float:
        kp, ki, kd = self.gains
        if self.last_time is not None:
            dt = now - self.last_time
            if not 0 < dt < cfg.FRAME_TIMEOUT or float(np.dot(self.last_normal, normal)) < 0.75:
                self.reset()
            else:
                rate = (error - self.last_error) / max(dt, 0.01)
                self.rate += dt / (0.08 + dt) * (rate - self.rate)
                if ki > 0.0:
                    # 僅在超出死區且未達輸出飽和時緩慢累積積分，限幅避免積分暴走
                    if abs(error) > cfg.CROSS_DEADBAND:
                        max_int = 4.0 / max(ki, 1e-4)
                        candidate = float(np.clip(self.integral + error * dt, -max_int, max_int))
                        cand_out = kp * error + ki * candidate + kd * self.rate
                        if abs(cand_out) <= cfg.CORRECTION_LIMIT or cand_out * error < 0:
                            self.integral = candidate
                    else:
                        self.integral *= 0.85
        self.last_time, self.last_error, self.last_normal = now, error, normal

        if abs(error) <= cfg.CROSS_DEADBAND:
            p_err = 0.0
        else:
            p_err = math.copysign(abs(error) - cfg.CROSS_DEADBAND, error)

        output = kp * p_err + ki * self.integral + kd * self.rate
        return float(np.clip(output, -cfg.CORRECTION_LIMIT, cfg.CORRECTION_LIMIT))


def get_fork_arms_for_route(route: str) -> Dict[str, Tuple[float, float, float]]:
    if route == "snorlax":
        return cfg.FORK_ARMS_SNORLAX
    return cfg.FORK_ARMS_GINGERBREAD


def extract_markers_2d(corners, ids, scale: float) -> Dict[int, Marker2D]:
    """整理 2D 縮圖座標下的 ArUco Marker（同 ID 多個時取最大/最近者）。"""
    markers: Dict[int, Marker2D] = {}
    if ids is None or len(corners) == 0:
        return markers
    for number, quad in zip(ids.ravel(), corners):
        pts = quad.reshape(4, 2)
        center = pts.mean(axis=0)
        side = float(np.linalg.norm(pts - np.roll(pts, 1, axis=0), axis=1).mean())
        num = int(number)
        cand = Marker2D(center * scale, side * scale)
        if num not in markers or cand.size > markers[num].size:
            markers[num] = cand
    return markers


def preprocess_wall_line(
    gray: np.ndarray,
    corners,
    thresh_val: int,
    morph_size: int,
    adapt_mode: int = 0,
    aruco_pad_pct: int = cfg.ARUCO_PAD_PCT,
) -> np.ndarray:
    """全解析度二值化與形態學降噪，並遮罩所有偵測到的 ArUco（處理多 marker 共現）。"""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    if adapt_mode == 1:
        adapt = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 61, 22,
        )
        gate_t = 108 if thresh_val == 0 else min(255, thresh_val + 45)
        _, dark_gate = cv2.threshold(blur, gate_t, 255, cv2.THRESH_BINARY_INV)
        mask = cv2.bitwise_and(adapt, dark_gate)
    elif thresh_val == 0:
        otsu, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        t_auto = min(otsu, 0.68 * float(blur.mean()))
        _, mask = cv2.threshold(blur, t_auto, 255, cv2.THRESH_BINARY_INV)
    else:
        _, mask = cv2.threshold(blur, thresh_val, 255, cv2.THRESH_BINARY_INV)

    if corners is not None:
        pad_ratio = max(0.05, aruco_pad_pct / 100.0)
        for c in corners:
            pts = c[0].astype(np.int32)
            x, y, w, h = cv2.boundingRect(pts)
            pad = max(15, int(round(max(w, h) * pad_ratio)))
            cv2.rectangle(
                mask,
                (max(0, x - pad), max(0, y - pad)),
                (min(mask.shape[1], x + w + pad), min(mask.shape[0], y + h + pad)),
                0,
                -1,
            )

    k = max(3, morph_size | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)
    return mask


def make_work_mask(full_mask: np.ndarray) -> Tuple[np.ndarray, float]:
    """縮放至 WORK_HEIGHT 並濾除小面積木紋/雜訊斑點。"""
    scale = cfg.WORK_HEIGHT / float(full_mask.shape[0])
    work_w = round(full_mask.shape[1] * scale)
    small = cv2.resize(full_mask, (work_w, cfg.WORK_HEIGHT), interpolation=cv2.INTER_NEAREST)
    _, small = cv2.threshold(small, 127, 255, cv2.THRESH_BINARY)

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(small, connectivity=8)
    clean = np.zeros_like(small)
    for lbl in range(1, n_cc):
        if stats[lbl, cv2.CC_STAT_AREA] >= cfg.MIN_BLOB_AREA_WORK:
            clean[labels == lbl] = 255
    return clean, scale


def estimate_line_width(work_mask: np.ndarray, anchor: Optional[np.ndarray] = None) -> Optional[float]:
    """用 distanceTransform 量測黑線在 anchor 附近（或整體）的像素寬度。"""
    if cv2.countNonZero(work_mask) < 40:
        return None
    dist_map = cv2.distanceTransform(work_mask, cv2.DIST_L2, 5)
    h, w = work_mask.shape[:2]
    if anchor is not None:
        cx, cy = int(round(anchor[0])), int(round(anchor[1]))
        x0, x1 = max(0, cx - 18), min(w, cx + 19)
        y0, y1 = max(0, cy - 18), min(h, cy + 19)
        patch = dist_map[y0:y1, x0:x1]
        vals = patch[patch > 1.5]
        if len(vals) >= 8:
            return float(np.percentile(vals, 85) * 2.0)
    vals = dist_map[dist_map > 1.5]
    if len(vals) < 12:
        return None
    return float(np.percentile(vals, 85) * 2.0)


def is_near_border(pt, mask_shape, margin: int = cfg.BORDER_MARGIN_PX) -> bool:
    h, w = mask_shape[:2]
    return (
        pt[0] <= margin or pt[0] >= w - 1 - margin
        or pt[1] <= margin or pt[1] >= h - 1 - margin
    )


def thin_binary(padded: np.ndarray) -> np.ndarray:
    """優先使用 cv2.ximgproc.thinning (GUOHALL)；若環境無 contrib 則備援純 OpenCV 骨架化。"""
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
        return cv2.ximgproc.thinning(padded, thinningType=cv2.ximgproc.THINNING_GUOHALL)

    img = padded.copy()
    skel = np.zeros_like(img)
    elem = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        eroded = cv2.erode(img, elem)
        temp = cv2.dilate(eroded, elem)
        temp = cv2.subtract(img, temp)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded
        if cv2.countNonZero(img) == 0:
            break
    return skel


def skeleton_edges(mask: np.ndarray):
    """將骨架拆成端點／岔點間的線段，濾除細木櫃縫並對非邊界短毛刺與銳角突刺做迭代剪枝。"""
    edges, arms = {}, defaultdict(list)
    if not 0 < cv2.countNonZero(mask) < 0.45 * mask.size:
        return edges, arms

    # 預先計算距離場，用以辨識並剔除寬度遠小於主黑線膠帶的牆面木板/櫃門細縫，
    # 同時只統計合理膠帶寬度區間 (1.5 < d <= 12.0)，兼顧貼牆時較粗膠帶並防止高空天花板/櫃頂大片暗影拉爆門檻！
    dist_map = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    tape_vals = dist_map[(dist_map > 1.5) & (dist_map <= 12.0)]
    ref_half_w = float(np.percentile(tape_vals, 85)) if len(tape_vals) >= 12 else 0.0
    seam_half_w_thresh = min(2.45, max(2.1, 0.42 * ref_half_w)) if ref_half_w >= 4.2 else 0.0

    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
    sk = thin_binary(padded)
    w = sk.shape[1]
    mh, mw = mask.shape[:2]
    pixels = set(np.flatnonzero(sk).tolist())
    neighbors = {}
    for p in pixels:
        adjacent = [p + d for d in (-1, 1, -w, w) if p + d in pixels]
        for dx, dy in ((-1, -w), (1, -w), (-1, w), (1, w)):
            if p + dx + dy in pixels and p + dx not in pixels and p + dy not in pixels:
                adjacent.append(p + dx + dy)
        neighbors[p] = adjacent

    nodes = [p for p in pixels if len(neighbors[p]) != 2]
    hubs = np.zeros_like(sk)
    for p in nodes:
        if len(neighbors[p]) >= 3:
            hubs.flat[p] = 255
    _, labels = cv2.connectedComponents(cv2.dilate(hubs, np.ones((7, 7), np.uint8)))
    node = {p: int(labels.flat[p]) if hubs.flat[p] else -p for p in nodes}
    seen = set()
    edge_endpoints = {}
    for start in nodes:
        for nxt in neighbors[start]:
            if (start, nxt) in seen:
                continue
            chain = [start, nxt]
            while chain[-1] not in node:
                a, b = neighbors[chain[-1]]
                chain.append(b if a == chain[-2] else a)
            end = chain[-1]
            seen.add((end, chain[-2]))
            src, dst = node[start], node[end]
            line = np.array([(p % w - 1, p // w - 1) for p in chain], np.float32)
            arc_len = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
            if src == dst and arc_len < cfg.SPUR_LENGTH:
                continue
            if arc_len < cfg.MIN_BORDER_SPUR and (src < 0 or dst < 0):
                continue
            if arc_len < cfg.SPUR_LENGTH:
                if src < 0 and not is_near_border(line[0], mask.shape):
                    continue
                if dst < 0 and not is_near_border(line[-1], mask.shape):
                    continue
            # 寬度濾除：(1) 剔除細於膠帶的木櫃門縫；(2) 剔除高空天花板/櫃頂大片黑影 (如 2059 F:1879 H=240cm 頂部暗帶)
            if len(line) >= 10:
                trim = min(8, len(line) // 4)
                mid_pts = line[trim : len(line) - trim] if len(line) - 2 * trim >= 3 else line
                xs = np.clip(np.rint(mid_pts[:, 0]).astype(np.int32), 0, mw - 1)
                ys = np.clip(np.rint(mid_pts[:, 1]).astype(np.int32), 0, mh - 1)
                med_hw = float(np.median(dist_map[ys, xs]))
                med_y = float(np.median(mid_pts[:, 1]))
                if seam_half_w_thresh > 0.0 and med_hw < seam_half_w_thresh:
                    continue
                # v7: 放寬大片暗影半寬門檻 (10.5->22.0px，頂部暗帶仍限 10.5px)，避免貼牆時寬 20~35px 的真黑膠帶被誤刪成 Trk=0 (見 1843 F:2350/3409/3601)
                if med_hw > 22.0 or (med_y <= 22.0 and med_hw > 10.5):
                    continue
            key = len(edges) // 2 + 1
            edges[key], edges[-key] = line, line[::-1]
            arms[src].append(key)
            arms[dst].append(-key)
            edge_endpoints[key] = (src, dst)
            edge_endpoints[-key] = (dst, src)

    # 迭代剪枝：剪除連到內部自由端點的短毛刺 / 尖角突刺 (< SPUR_LENGTH)
    changed = True
    while changed:
        changed = False
        for k in list(edges.keys()):
            if k <= 0 or k not in edges:
                continue
            src, dst = edge_endpoints[k]
            line = edges[k]
            arc_len = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
            if arc_len >= cfg.SPUR_LENGTH:
                continue
            src_leaf = (len(arms[src]) == 1) and (
                arc_len < cfg.MIN_BORDER_SPUR or not is_near_border(line[0], mask.shape)
            )
            dst_leaf = (len(arms[dst]) == 1) and (
                arc_len < cfg.MIN_BORDER_SPUR or not is_near_border(line[-1], mask.shape)
            )
            if src_leaf or dst_leaf:
                edges.pop(k, None)
                edges.pop(-k, None)
                if k in arms[src]:
                    arms[src].remove(k)
                if -k in arms[dst]:
                    arms[dst].remove(-k)
                changed = True

    return edges, arms


def choose_fork(edges, arms, mask_shape, fork_arms_table):
    """用三條實測出射角與臂長辨別真路口（依目前娃娃路線的 fork_arms_table 判斷）。"""
    if len(arms) != 3:
        return None
    angles = {}
    for arm in arms:
        line = edges[arm]
        arc_len = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
        if arc_len < cfg.MIN_FORK_ARM_LEN and not is_near_border(line[-1], mask_shape):
            return None
        delta = line[min(cfg.ARM_PROBE, len(line) - 1)] - line[0]
        if float(np.linalg.norm(delta)) < 10.0:
            return None
        angles[arm] = float(np.degrees(np.arctan2(delta[1], delta[0])))

    candidates = []
    for order in permutations(arms):
        observed = np.array([angles[k] for k in order])
        for name, expected in fork_arms_table.items():
            diff = np.abs((observed - expected + 180.0) % 360.0 - 180.0)
            if diff.max() <= cfg.FORK_TOLERANCE:
                candidates.append((float(np.linalg.norm(diff)), name, order))
    candidates.sort()
    if not candidates or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 5.0):
        return None
    _, name, (entry, exit_arm, unused) = candidates[0]
    return name, entry, exit_arm, unused


def resample(line: np.ndarray) -> np.ndarray:
    points = cv2.approxPolyDP(line, 1.6, False).reshape(-1, 2)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    arc = np.r_[0, np.cumsum(lengths)]
    s = np.linspace(0, arc[-1], max(2, round(float(arc[-1])) + 1))
    return np.column_stack([np.interp(s, arc, axis) for axis in points.T])


def centerlines(mask: np.ndarray, fork_arms_table=None) -> List[Track]:
    """依路線對應的三岔口規則組裝合法前進中心線。"""
    if fork_arms_table is None:
        fork_arms_table = cfg.FORK_ARMS_GINGERBREAD
    edges, nodes = skeleton_edges(mask)
    links, decisions = {}, {}
    rejected, blocked = set(), set()
    for node, arms in nodes.items():
        if node < 0 or len(arms) < 2:
            continue
        joint = np.mean([edges[arm][0] for arm in arms], axis=0)
        for arm in arms:
            edges[arm][0] = joint
        if len(arms) == 2:
            a, b = arms
            links[-a], links[-b] = b, a
            continue
        choice = choose_fork(edges, arms, mask.shape, fork_arms_table)
        if choice is None:
            blocked.update(-arm for arm in arms)
            continue
        name, entry, exit_arm, unused = choice
        links[-entry] = exit_arm
        decisions[-entry] = name
        rejected.update((entry, -exit_arm, unused, -unused))

    starts = set(edges) - set(links.values()) - rejected
    tracks: List[Track] = []
    for edge in starts:
        parts, forks, visited = [], [], set()
        count = 0
        blocked_start = -edge in blocked
        while edge not in visited and edge not in rejected:
            visited.add(edge)
            part = resample(edges[edge])
            if parts:
                part = part[1:]
            parts.append(part)
            count += len(part)
            if edge in decisions:
                forks.append((count - 1, decisions[edge]))
            if edge not in links:
                if count >= cfg.LOOKAHEAD:
                    tracks.append(Track(np.vstack(parts), forks, blocked_start, edge in blocked))
                break
            edge = links[edge]
    return tracks


def entry_path(tracks: List[Track], marker: Optional[Marker2D], center: np.ndarray) -> Optional[Track]:
    """從起點 Marker 1 接上牆上賽道（先往上、再往左）。"""
    if not tracks:
        return None

    if marker is not None:
        best, distance = None, float("inf")
        for track in tracks:
            path = track.points
            dx, dy = path[0] - marker.center
            gap = -dy - marker.size / 2.0
            if track.blocked_start:
                continue
            if abs(dx) <= 1.35 * marker.size and -0.25 * marker.size <= gap <= 2.6 * marker.size:
                probe = path[min(14, len(path) - 1)] - path[0]
                if probe[1] < -3.0 or probe[0] < -4.0:
                    d = float(np.hypot(dx, max(0.0, gap)))
                    if d < distance:
                        best, distance = track, d
        if best is not None:
            return best

        best, distance = None, float("inf")
        for track in tracks:
            path = track.points
            if track.blocked_start:
                continue
            v_start = path[0] - marker.center
            dist_m = float(np.linalg.norm(v_start))
            if dist_m > 3.2 * marker.size:
                continue
            probe = path[min(14, len(path) - 1)] - path[0]
            if float(np.dot(probe, v_start)) > -2.0:
                if dist_m < distance:
                    best, distance = track, dist_m
        if best is not None:
            return best

    best, best_score = None, float("inf")
    for track in tracks:
        path = track.points
        dists = np.linalg.norm(path - center, axis=1)
        idx = int(dists.argmin())
        min_d = float(dists[idx])
        if min_d > 130.0:
            continue
        p_next = path[min(len(path) - 1, idx + 14)] - path[idx]
        dir_bonus = -15.0 if (p_next[0] < -3.0 or p_next[1] < -3.0) else 15.0
        score = min_d + dir_bonus
        if score < best_score:
            best, best_score = track, score
    return best


def signature(path: np.ndarray, index):
    return path[np.clip(index + MATCH_OFFSETS_ARR, 0, len(path) - 1)]


def local_tangent(path: np.ndarray, index: int, step: int = 14) -> Optional[np.ndarray]:
    n = len(path)
    i1 = min(n - 1, index + step)
    i0 = max(0, i1 - step)
    delta = path[i1] - path[i0]
    norm = float(np.linalg.norm(delta))
    if norm < 1e-4:
        return None
    return delta / norm


def _is_straight_reverse(path: np.ndarray, idx: int, last_tangent: Optional[np.ndarray]) -> bool:
    """防直線段 180° 原路倒飛：僅在接近 180° 反向且局部為直線時拒絕，絕不誤擋 150° 尖角。"""
    if last_tangent is None:
        return False
    tan_here = local_tangent(path, idx, step=14)
    if tan_here is None:
        return False
    if float(np.dot(tan_here, last_tangent)) >= cfg.ANTI_REVERSE_DOT:
        return False
    # 檢查前後 14px 是否皆平直（若正好在銳角頂點上，前後切線夾角會很大，不視為直線倒飛）
    i_prev = max(0, idx - 14)
    tan_prev = local_tangent(path, i_prev, step=14)
    if tan_prev is not None and float(np.dot(tan_prev, tan_here)) < cfg.ANTI_REVERSE_STRAIGHT_DOT:
        return False
    return True


# 每條路線的 7 段有序線段定義（影像座標：右 0°、下 +90°、左 ±180°、上 -90°）
# 每項為 (段名, (lo_deg, hi_deg))：若 lo <= hi 表示閉區間 [lo, hi]；若 lo > hi 表示跨越 ±180° (deg >= lo 或 deg <= hi)。
# 以非對稱角帶精準區分「水平倒退 (±180°)」與「左上 (-166°..-110°)」/「左下 (+110°..+166°)」，徹底杜絕 2202 > 尖角倒飛！
ROUTE_SEGMENTS = {
    "gingerbread": [
        ("S1_UP", (-115.0, -65.0)),
        ("S2_LEFT", (160.0, -160.0)),
        ("S3_UP_LEFT_1", (-162.0, -105.0)),
        ("S4_RIGHT", (-30.0, 30.0)),
        ("S5_UP_LEFT_2", (-166.0, -110.0)),
        ("S6_DOWN", (65.0, 115.0)),
        ("S7_LEFT_END", (155.0, -155.0)),
    ],
    "snorlax": [
        ("S1_UP", (-115.0, -65.0)),
        ("S2_LEFT", (160.0, -160.0)),
        ("S3_UP_TRUNK", (-115.0, -65.0)),
        ("S4_DOWN_LEFT_1", (110.0, 166.0)),
        ("S5_RIGHT", (-30.0, 30.0)),
        ("S6_DOWN_LEFT_2", (105.0, 162.0)),
        ("S7_LEFT_END", (155.0, -155.0)),
    ],
}

FORK_MIN_SEGMENT = {
    "gingerbread": {
        "RIGHT -> UP-LEFT": 2,
        "PEAK -> DOWN": 5,
        "BASE -> LEFT": 6,
        "LEFT -> STRAIGHT": 6,
    },
    "snorlax": {
        "RIGHT -> STRAIGHT": 1,
        "BASE -> UP": 2,
        "PEAK -> DOWN-LEFT": 3,
        "LEFT-DIAG -> LEFT": 6,
    },
}


def _angle_in_band(deg: float, band: Tuple[float, float]) -> bool:
    lo, hi = band
    if lo <= hi:
        return lo <= deg <= hi
    return deg >= lo or deg <= hi


def _tan_matches_bands(path: np.ndarray, idx: int, bands: Optional[List[Tuple[float, float]]]) -> bool:
    """檢查當前錨點切線或前瞻切線是否符合允許的有序線段角帶（防止尖角倒飛回前一段）。"""
    if not bands:
        return True
    t1 = local_tangent(path, idx, step=14)
    if t1 is not None:
        d1 = float(math.degrees(math.atan2(float(t1[1]), float(t1[0]))))
        if any(_angle_in_band(d1, b) for b in bands):
            return True
    i_fwd = min(len(path) - 1, idx + 14)
    t2 = local_tangent(path, i_fwd, step=14)
    if t2 is not None:
        d2 = float(math.degrees(math.atan2(float(t2[1]), float(t2[0]))))
        if any(_angle_in_band(d2, b) for b in bands):
            return True
    return False


def match_path(
    tracks: List[Track],
    previous: np.ndarray,
    center: np.ndarray,
    last_tangent: Optional[np.ndarray] = None,
    max_offset: float = cfg.MAX_OFFSET,
    allowed_bands: Optional[List[Tuple[float, float]]] = None,
):
    """第一層：比對上一幀錨點前後的線形，並帶 Anti-Reverse Guard 與有序線段方向閘門。"""
    best, best_cost = None, float("inf")
    old_anchor = previous[len(previous) // 2]
    for track in tracks:
        path = track.points
        indices = np.flatnonzero(np.linalg.norm(path - old_anchor, axis=1) <= cfg.MAX_SHIFT)
        if not len(indices):
            continue
        samples = signature(path, indices[:, None])
        shift = path[indices] - old_anchor
        error = np.linalg.norm(samples - previous - shift[:, None, :], axis=2).mean(axis=1)
        cost = error + 0.30 * np.linalg.norm(shift, axis=1)
        j = int(cost.argmin())
        if error[j] > cfg.MATCH_ERR_MAX or cost[j] >= best_cost:
            continue
        i = int(indices[j])
        lo, hi = max(0, i - cfg.MAX_SHIFT), i + 2 * cfg.LOOKAHEAD + 1
        distances = np.linalg.norm(path[lo:hi] - center, axis=1)
        idx = lo + int(distances.argmin())
        if _is_straight_reverse(path, idx, last_tangent):
            continue
        if not _tan_matches_bands(path, idx, allowed_bands):
            continue
        if distances.min() <= max_offset or (idx == 0 and distances.min() <= max_offset + 35):
            best, best_cost = (track, idx), float(cost[j])
    return best


def fallback_match_by_heading(
    tracks: List[Track],
    last_anchor: Optional[np.ndarray],
    last_tangent: Optional[np.ndarray],
    center: np.ndarray,
    max_offset: float = cfg.MAX_OFFSET,
    allow_sharp_turn: bool = False,
    allowed_bands: Optional[List[Tuple[float, float]]] = None,
):
    """第二層方向連續性重鎖：結合有序線段角帶，轉過尖角後只允許往目前或下一段走，絕不倒飛。"""
    if not tracks or last_tangent is None:
        return None
    min_dot = -0.90 if allow_sharp_turn else math.cos(math.radians(cfg.FALLBACK_ANGLE_DEG))
    best, best_score = None, float("inf")
    for track in tracks:
        path = track.points
        if len(path) < 8:
            continue
        d_center = np.linalg.norm(path - center, axis=1)
        idx = int(d_center.argmin())
        dist_c = float(d_center[idx])
        if dist_c > max_offset + 20.0:
            continue
        if len(path) - 1 - idx < 6:
            continue
        tan = local_tangent(path, idx, step=14)
        if tan is None:
            continue
        if not _tan_matches_bands(path, idx, allowed_bands):
            continue
        dot = float(np.dot(tan, last_tangent))
        # 若已通過有序線段方向驗證且允許尖角重鎖，放寬對前一段切線的 dot 限制以順利接上 > / < 尖角下一段
        if not (allow_sharp_turn and allowed_bands):
            if dot < min_dot:
                continue
        dist_prev = float(np.linalg.norm(path[idx] - last_anchor)) if last_anchor is not None else dist_c
        if allow_sharp_turn and dist_prev > 65.0:
            continue
        score = dist_c * 0.65 + dist_prev * 0.35 + (1.0 - max(0.0, dot)) * 35.0
        if score < best_score:
            best, best_score = (track, idx), score
    return best


def at_finish(path: np.ndarray, index: int, marker: Optional[Marker2D]) -> bool:
    """檢查終點 Marker 2 是否在前方線尾左側。"""
    if marker is None or len(path) - 1 - index > 2 * cfg.LOOKAHEAD:
        return False
    dx, dy = path[-1] - marker.center
    if not 0.35 * marker.size <= dx <= 2.2 * marker.size or abs(dy) > 0.85 * marker.size:
        return False
    tail = path[max(0, index - 12):]
    if len(tail) < 3:
        return True
    return (
        tail[0, 0] - tail[-1, 0] > 0.80 * (len(tail) - 1)
        and np.ptp(tail[:, 1]) < max(12, 0.30 * len(tail))
    )


def apply_tello_deadzone(vx_img: float, vy_img: float, min_speed: float = cfg.MIN_MOVE_RC) -> tuple:
    """將影像速度 (vx_img: 右+, vy_img: 下+) 轉為 Tello RC (lr, 0, ud, 0)。"""
    mag = math.hypot(vx_img, vy_img)
    if mag < 1e-3:
        return cfg.HOVER
    if mag < min_speed:
        scale = min_speed / mag
        vx_img *= scale
        vy_img *= scale
    mag2 = math.hypot(vx_img, vy_img)
    if mag2 > cfg.MAX_TOTAL_RC:
        scale = cfg.MAX_TOTAL_RC / mag2
        vx_img *= scale
        vy_img *= scale

    lr = int(round(vx_img))
    ud = int(round(-vy_img))
    if ud > 0:
        ud = min(cfg.MAX_TOTAL_RC, ud + cfg.UP_BOOST_RC)
    lr = int(max(-cfg.MAX_TOTAL_RC, min(cfg.MAX_TOTAL_RC, lr)))
    ud = int(max(-cfg.MAX_TOTAL_RC, min(cfg.MAX_TOTAL_RC, ud)))
    return (lr, 0, ud, 0)


def steer(delta: np.ndarray, limit: float, min_speed: float = 10.0) -> tuple:
    length = float(np.linalg.norm(delta))
    if length < 3.0:
        return cfg.HOVER
    speed = min(float(limit), max(float(min_speed), length * 0.28))
    vel = (delta / length) * speed
    return apply_tello_deadzone(float(vel[0]), float(vel[1]), min_speed=min_speed)


def follow(
    path: np.ndarray,
    index: int,
    center: np.ndarray,
    pid: CrossTrackPID,
    near_fork: bool,
    cruise_rc: float,
    slow_rc: float,
    center_only_off: float,
    dist_scale: float = 1.0,
) -> Plan:
    """沿前視方向推進 + 強阻尼法向 PID 置中；高偏移時平順降速邊走邊修。"""
    anchor = path[index]
    remaining = len(path) - 1 - index
    if remaining < 6:
        pid.reset()
        return Plan("LINE END - HOVER", path=path, anchor=anchor)

    offset = float(np.linalg.norm(anchor - center))
    eff_slow = min(float(cruise_rc), float(slow_rc))

    if offset > center_only_off:
        return Plan("CENTER", steer(anchor - center, 13.0, min_speed=10.0), path, anchor, anchor)

    ahead = min(3 * cfg.LOOKAHEAD, remaining)
    bend = float(np.linalg.norm(path[index + ahead] - anchor)) < 0.92 * ahead
    reach = cfg.LOOKAHEAD // 2 if bend or near_fork else cfg.LOOKAHEAD
    target = path[index + min(reach, remaining)]
    chord = float(np.linalg.norm(target - anchor))
    if chord < 2.0:
        pid.reset()
        return Plan("UNCLEAR TURN - HOVER", path=path, anchor=anchor)

    tangent = (target - anchor) / chord
    normal = np.array([-tangent[1], tangent[0]])
    raw_error = float(np.dot(anchor - center, normal))
    scaled_error = raw_error * dist_scale
    correction = pid.update(scaled_error, normal, time.monotonic())

    slow = bend or near_fork or (offset > cfg.SLOW_OFFSET_THRESH) or (remaining < 2 * cfg.LOOKAHEAD)
    speed = eff_slow if slow else float(cruise_rc)

    if offset > cfg.SLOW_OFFSET_THRESH:
        span = max(20.0, float(center_only_off - cfg.SLOW_OFFSET_THRESH))
        ratio = max(0.65, 1.0 - (offset - cfg.SLOW_OFFSET_THRESH) / span * 0.35)
        speed = max(float(cfg.MIN_MOVE_RC), speed * ratio)

    along_spd = max(float(cfg.MIN_MOVE_RC) if chord >= 4.0 else 8.0, min(speed, 0.95 * chord))
    velocity = along_spd * tangent + correction * normal
    rc = apply_tello_deadzone(float(velocity[0]), float(velocity[1]), min_speed=cfg.MIN_MOVE_RC)
    return Plan(
        "TRACE SLOW" if slow else "TRACE",
        rc, path, anchor, target,
        cross_error=raw_error,
        correction=correction,
    )


class AstraLineFollower:
    """專責第二段牆上黑線追蹤、防倒飛、方向/尖角重鎖與雙路線岔路確認。"""

    def __init__(self, start_id: int = cfg.ARUCO_ID_WALL_START, end_id: int = cfg.ARUCO_ID_WALL_END):
        self.start_id = start_id
        self.end_id = end_id
        self.pid = CrossTrackPID()
        self.reset()

    def reset(self):
        self.previous = None
        self.last_anchor = None
        self.last_tangent = None
        self.pending_fork = None
        self.locked_fork = None
        self.fork_hits = 0
        self.lost_frames = 0
        self.unknown_fork_frames = 0
        self.bypass_blocked_until_frames = 0
        self.last_anchor_err = np.array([0.0, 0.0])
        self.seg_idx = 0
        self.next_seg_hits = 0
        self.pid.reset()

    def current_segment_label(self, route: Optional[str]) -> str:
        segs = ROUTE_SEGMENTS.get(route or "")
        if not segs:
            return ""
        idx = max(0, min(len(segs) - 1, self.seg_idx))
        return f"Seg{idx + 1}/7:{segs[idx][0]}"

    def _allowed_bands(self, route: Optional[str]) -> Optional[List[Tuple[float, float]]]:
        segs = ROUTE_SEGMENTS.get(route or "")
        if not segs:
            return None
        idx = max(0, min(len(segs) - 1, self.seg_idx))
        bands = [segs[idx][1]]
        if idx + 1 < len(segs):
            bands.append(segs[idx + 1][1])
        return bands

    def _advance_segment(self, route: Optional[str], tan: Optional[np.ndarray], fork_label: str = "") -> None:
        segs = ROUTE_SEGMENTS.get(route or "")
        if not segs:
            return
        # 若剛通過已知岔口，立即推進至該岔口對應的最低段數
        if fork_label:
            fmap = FORK_MIN_SEGMENT.get(route or "", {})
            min_seg = fmap.get(fork_label)
            if min_seg is not None and min_seg > self.seg_idx:
                self.seg_idx = min_seg
                self.next_seg_hits = 0
                return
        if tan is None or self.seg_idx >= len(segs) - 1:
            return
        deg = float(math.degrees(math.atan2(float(tan[1]), float(tan[0]))))
        cur_band = segs[self.seg_idx][1]
        nxt_band = segs[self.seg_idx + 1][1]
        in_cur = _angle_in_band(deg, cur_band)
        in_nxt = _angle_in_band(deg, nxt_band)
        if in_nxt and not in_cur:
            self.next_seg_hits += 1
            if self.next_seg_hits >= 4:
                self.seg_idx += 1
                self.next_seg_hits = 0
        else:
            self.next_seg_hits = 0

    def interrupt(self):
        self.fork_hits = 0
        self.pid.reset()

    def _select_unknown_fork_bypass(
        self,
        tracks: List[Track],
        joint: Optional[np.ndarray],
        allowed_bands: Optional[List[Tuple[float, float]]],
        route: Optional[str],
    ) -> Optional[Tuple[Track, int]]:
        """v7: 在假岔口（如 > 尖角或頂點小毛刺）停頓過久時，依有序線段角帶直接接上合法出射臂。"""
        if not tracks or joint is None or not allowed_bands:
            return None
        segs = ROUTE_SEGMENTS.get(route or "")
        next_band = segs[self.seg_idx + 1][1] if (segs and self.seg_idx + 1 < len(segs)) else None
        best, best_score = None, float("inf")
        for tr in tracks:
            path = tr.points
            if len(path) < cfg.LOOKAHEAD:
                continue
            d_joint = np.linalg.norm(path - joint, axis=1)
            idx = int(d_joint.argmin())
            dist_j = float(d_joint[idx])
            if dist_j > 30.0 or len(path) - 1 - idx < 12:
                continue
            tan = local_tangent(path, idx, step=14)
            if tan is None:
                continue
            deg = float(math.degrees(math.atan2(float(tan[1]), float(tan[0]))))
            if not any(_angle_in_band(deg, b) for b in allowed_bands):
                continue
            # 優先選擇能推進至下一段的出射臂（例如尖角/頂點轉折）
            nxt_bonus = -18.0 if (next_band is not None and _angle_in_band(deg, next_band)) else 0.0
            len_bonus = -min(30.0, float(len(path) - idx) * 0.15)
            score = dist_j + nxt_bonus + len_bonus
            if score < best_score:
                best, best_score = (tr, idx), score
        return best

    def check_fork(self, track: Track, index: int, allow_blocked_start: bool = False):
        path = track.points
        if self.locked_fork is not None:
            matches = [(i, name) for i, name in track.forks if name == self.locked_fork]
            if not matches:
                self.locked_fork = None
                return True, "", None
            i, name = min(matches, key=lambda pair: abs(pair[0] - index))
            if i - index > cfg.FORK_DISTANCE + cfg.MAX_SHIFT:
                self.locked_fork = None
                return True, "", None
            if index - i <= cfg.LOOKAHEAD:
                return True, name, path[i]
            self.locked_fork = None

        if track.blocked_end and len(path) - 1 - index <= cfg.FORK_DISTANCE:
            self.fork_hits = 0
            return False, "UNKNOWN FORK - HOVER", path[-1]
        if track.blocked_start and not allow_blocked_start and index <= cfg.LOOKAHEAD:
            self.fork_hits = 0
            return False, "UNKNOWN FORK - HOVER", path[0]

        for i, name in track.forks:
            limit = cfg.FORK_DISTANCE + (cfg.MAX_SHIFT if self.pending_fork == name else 0)
            if -cfg.LOOKAHEAD <= i - index <= limit:
                if name != self.pending_fork:
                    self.pending_fork, self.fork_hits = name, 0
                self.fork_hits += 1
                if self.fork_hits < cfg.FORK_FRAMES:
                    return False, f"CHECK {name} {self.fork_hits}/{cfg.FORK_FRAMES}", path[i]
                self.locked_fork = name
                self.pending_fork, self.fork_hits = None, 0
                return True, name, path[i]
        if self.pending_fork is not None:
            self.pending_fork = None
            self.fork_hits = 0
        return True, "", None

    def update(
        self,
        tracks: List[Track],
        mask_shape,
        markers_2d: Dict[int, Marker2D],
        cruise_rc: float,
        slow_rc: float,
        center_only_off: float,
        dist_scale: float = 1.0,
        route: Optional[str] = None,
    ) -> Tuple[Plan, bool]:
        center = np.array([mask_shape[1] / 2.0, mask_shape[0] / 2.0])
        finish_2d = markers_2d.get(self.end_id)
        relocked = False
        allowed_bands = self._allowed_bands(route)

        if self.previous is None:
            start_2d = markers_2d.get(self.start_id)
            track = entry_path(tracks, start_2d, center)
            if track is None:
                self.lost_frames += 1
                return Plan("SEARCHING ENTRY LINE - HOVER"), False
            dists = np.linalg.norm(track.points - center, axis=1)
            index = 0 if start_2d is not None else int(dists.argmin())
        else:
            match = match_path(
                tracks, self.previous, center,
                last_tangent=self.last_tangent,
                max_offset=cfg.MAX_OFFSET,
                allowed_bands=allowed_bands,
            )
            if match is None:
                eff_max_off = cfg.MAX_OFFSET + (35.0 if self.lost_frames >= 12 else 0.0)
                match = fallback_match_by_heading(
                    tracks, self.last_anchor, self.last_tangent, center,
                    max_offset=eff_max_off, allow_sharp_turn=False,
                    allowed_bands=allowed_bands,
                )
                if match is None and self.lost_frames >= cfg.SHARP_CORNER_LOST_FRAMES:
                    match = fallback_match_by_heading(
                        tracks, self.last_anchor, self.last_tangent, center,
                        max_offset=eff_max_off, allow_sharp_turn=True,
                        allowed_bands=allowed_bands,
                    )
                if match is not None:
                    relocked = True
                    self.pid.reset()
            if match is None:
                self.interrupt()
                self.unknown_fork_frames = 0
                self.lost_frames += 1
                if self.lost_frames <= cfg.LOST_LINE_RECOVER_FRAMES:
                    if float(np.linalg.norm(self.last_anchor_err)) > 8.0:
                        rec_rc = steer(self.last_anchor_err, 13.0, min_speed=10.0)
                    elif self.last_tangent is not None and self.lost_frames <= 18:
                        rec_rc = apply_tello_deadzone(
                            float(self.last_tangent[0] * 12.0),
                            float(self.last_tangent[1] * 12.0),
                            min_speed=11.0,
                        )
                    else:
                        rec_rc = cfg.HOVER
                    return Plan(f"LOST RECOVER ({self.lost_frames}/{cfg.LOST_LINE_RECOVER_FRAMES})", rec_rc), False
                return Plan("LOST LINE - HOVER"), False
            track, index = match

        self.lost_frames = 0
        if self.bypass_blocked_until_frames > 0:
            self.bypass_blocked_until_frames -= 1
        path = track.points
        self.last_anchor = path[index].copy()
        self.last_anchor_err = path[index] - center

        allowed, label, joint = self.check_fork(
            track, index, allow_blocked_start=(self.bypass_blocked_until_frames > 0)
        )
        if not allowed:
            if "UNKNOWN FORK" in label:
                self.unknown_fork_frames += 1
                if self.unknown_fork_frames >= cfg.UNKNOWN_FORK_BYPASS_FRAMES:
                    bypass = self._select_unknown_fork_bypass(tracks, joint, allowed_bands, route)
                    if bypass is not None:
                        track, index = bypass
                        path = track.points
                        self.last_anchor = path[index].copy()
                        self.last_anchor_err = path[index] - center
                        self.unknown_fork_frames = 0
                        self.bypass_blocked_until_frames = 24
                        self.pid.reset()
                        allowed, label, joint = True, "FORK BYPASS", None
            else:
                self.unknown_fork_frames = 0
            if not allowed:
                # 重要：在 UNKNOWN FORK / CHECK 停頓期間不覆寫 self.previous 與 last_tangent，
                # 避免毛刺或短突刺污染方向記憶造成倒飛
                self.pid.reset()
                return Plan(label, path=path, anchor=path[index], junction=joint), False
        else:
            self.unknown_fork_frames = 0

        tan = local_tangent(path, index, step=14)
        self._advance_segment(route, tan, fork_label=label if joint is not None else "")
        if tan is not None:
            if self.last_tangent is None or relocked:
                self.last_tangent = tan
            else:
                blended = 0.65 * self.last_tangent + 0.35 * tan
                bn = float(np.linalg.norm(blended))
                self.last_tangent = (blended / bn) if bn > 1e-4 else tan

        reached_end_geom = (
            not track.blocked_end
            and not any(i >= index for i, _ in track.forks)
            and at_finish(path, index, finish_2d)
        )
        plan = follow(
            path, index, center, self.pid, joint is not None,
            cruise_rc, slow_rc, center_only_off, dist_scale=dist_scale,
        )
        # LINE END 狀態同樣不覆寫 self.previous，防突刺尖端污染波形指紋
        if "LINE END" not in plan.status:
            self.previous = signature(path, index)

        if relocked:
            plan.status = f"RELOCK | {plan.status}"
        if joint is not None:
            plan.status = f"{label} | {plan.status}"
            plan.junction = joint
        return plan, reached_end_geom
