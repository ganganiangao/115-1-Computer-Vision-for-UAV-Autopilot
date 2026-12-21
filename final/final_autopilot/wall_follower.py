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
    from . import config as cfg
except ImportError:
    import config as cfg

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

    def update(
        self,
        error: float,
        normal: np.ndarray,
        now: float,
        correction_limit: float = cfg.CORRECTION_LIMIT,
    ) -> float:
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
                        if abs(cand_out) <= correction_limit or cand_out * error < 0:
                            self.integral = candidate
                    else:
                        self.integral *= 0.85
        self.last_time, self.last_error, self.last_normal = now, error, normal

        if abs(error) <= cfg.CROSS_DEADBAND:
            p_err = 0.0
        else:
            p_err = math.copysign(abs(error) - cfg.CROSS_DEADBAND, error)

        output = kp * p_err + ki * self.integral + kd * self.rate
        return float(np.clip(output, -correction_limit, correction_limit))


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
        ("S5_UP_LEFT_2", (-169.0, -108.0)),
        ("S6_DOWN", (65.0, 115.0)),
        ("S7_LEFT_END", (155.0, -155.0)),
    ],
    "snorlax": [
        ("S1_UP", (-115.0, -65.0)),
        ("S2_LEFT", (160.0, -160.0)),
        ("S3_UP_TRUNK", (-115.0, -65.0)),
        ("S4_DOWN_LEFT_1", (108.0, 169.0)),
        ("S5_RIGHT", (-30.0, 30.0)),
        ("S6_DOWN_LEFT_2", (105.0, 162.0)),
        ("S7_LEFT_END", (155.0, -155.0)),
    ],
}

# v8 單向不倒退符號表（影像座標：x+=右=LR+，y+=下=UD-）：
# -1 表示 <=0（禁止往正方向倒退），+1 表示 >=0（禁止往負方向倒退），0 表示該軸為垂直於前進方向的法向修正軸不設限。
# 幾何上：任一斜線（如 UP-LEFT）無論機身偏左下或偏右上，僅靠 {左, 上} 即可收斂回線並單向前進，絕無需往右或往下倒退！
SEGMENT_NO_BACKTRACK = {
    "gingerbread": [
        (0, -1),    # S1_UP:         禁往下 (vy<=0 / UD>=0)
        (-1, 0),    # S2_LEFT:       禁往右 (vx<=0 / LR<=0)
        (-1, -1),   # S3_UP_LEFT_1:  禁往右、禁往下
        (1, 0),     # S4_RIGHT:      禁往左 (vx>=0 / LR>=0)
        (-1, -1),   # S5_UP_LEFT_2:  禁往右、禁往下
        (0, 1),     # S6_DOWN:       禁往上 (vy>=0 / UD<=0)
        (-1, 0),    # S7_LEFT_END:   禁往右 (vx<=0 / LR<=0)
    ],
    "snorlax": [
        (0, -1),    # S1_UP:         禁往下
        (-1, 0),    # S2_LEFT:       禁往右
        (0, -1),    # S3_UP_TRUNK:   禁往下
        (-1, 1),    # S4_DOWN_LEFT_1:禁往右、禁往上
        (1, 0),     # S5_RIGHT:      禁往左
        (-1, 1),    # S6_DOWN_LEFT_2:禁往右、禁往上
        (-1, 0),    # S7_LEFT_END:   禁往右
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

# v9 各賽段最小停留門檻 (min_sec, min_on_seg_frames)：
# 未達標前不解鎖下一段角帶（除非確認通過該段對應的真三岔口），徹底杜絕：
#  (1) 1834 F:879：剛入 S2_LEFT 於 Marker 1 90° 轉角 (-135°) 誤跳 Seg3:S3_UP_LEFT_1
#  (2) 1834 F:1215：剛入 S4_RIGHT 僅 0.6s 踩回舊腳 S3_UP_LEFT_1（與 S5 同向！）誤跳 Seg5 整段跳過右翼
SEGMENT_MIN_DWELL = {
    "gingerbread": [
        (1.2, 18),  # Seg1 S1_UP (實測 3.1~3.9s)
        (1.8, 25),  # Seg2 S2_LEFT (實測 3.6~4.5s；見 RIGHT->UP-LEFT 真岔口可即時推進)
        (2.2, 30),  # Seg3 S3_UP_LEFT_1 (實測 4.5~5.9s)
        (1.6, 24),  # Seg4 S4_RIGHT (實測 2.9~4.5s；必完全飛離 < 尖角才解鎖 S5_UP_LEFT_2)
        (2.2, 30),  # Seg5 S5_UP_LEFT_2 (實測 7.0s；見 PEAK->DOWN 真岔口可即時推進)
        (2.5, 35),  # Seg6 S6_DOWN (實測 7.4~11.4s；見 BASE->LEFT 真岔口可即時推進)
        (0.0, 0),   # Seg7 S7_LEFT_END
    ],
    "snorlax": [
        (1.2, 18),  # Seg1 S1_UP
        (2.0, 28),  # Seg2 S2_LEFT (見 BASE->UP 真岔口可即時推進)
        (2.5, 35),  # Seg3 S3_UP_TRUNK (見 PEAK->DOWN-LEFT 真岔口可即時推進)
        (2.2, 30),  # Seg4 S4_DOWN_LEFT_1
        (1.6, 24),  # Seg5 S5_RIGHT (必完全飛離 < 尖角才解鎖 S6_DOWN_LEFT_2)
        (2.0, 28),  # Seg6 S6_DOWN_LEFT_2 (見 LEFT-DIAG->LEFT 真岔口可即時推進)
        (0.0, 0),   # Seg7 S7_LEFT_END
    ],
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


def _band_mask_deg(degs: np.ndarray, bands: List[Tuple[float, float]]) -> np.ndarray:
    ok = np.zeros(len(degs), dtype=bool)
    for lo, hi in bands:
        if lo <= hi:
            ok |= (degs >= lo) & (degs <= hi)
        else:
            ok |= (degs >= lo) | (degs <= hi)
    return ok


def _closest_valid_point_idx(
    path: np.ndarray,
    center: np.ndarray,
    lo: int,
    hi: int,
    max_offset: float,
    allowed_bands: Optional[List[Tuple[float, float]]] = None,
    last_tangent: Optional[np.ndarray] = None,
    min_remaining: int = 0,
    check_straight_reverse: bool = False,
) -> Optional[Tuple[int, float]]:
    """在 path[lo:hi] 內先依允許角帶篩選合法點，再取距 center 最近者。
    解決 > / < 尖角同一條折線同時含前段與後段時，全域 argmin 落回前段而被整條丟棄成 LOST 的問題 (2202 F:1400..1600)。
    """
    n = len(path)
    hi_eff = min(n, hi)
    if min_remaining > 0:
        hi_eff = min(hi_eff, n - min_remaining)
    lo_eff = max(0, lo)
    if lo_eff >= hi_eff:
        return None

    idxs = np.arange(lo_eff, hi_eff, dtype=np.int32)
    dists = np.linalg.norm(path[idxs] - center, axis=1)
    in_range = dists <= max_offset
    if not np.any(in_range):
        return None

    cand_idxs = idxs[in_range]
    cand_dists = dists[in_range]

    if allowed_bands:
        step = 14
        i1 = np.minimum(n - 1, cand_idxs + step)
        i0 = np.maximum(0, i1 - step)
        d1 = path[i1] - path[i0]
        n1 = np.linalg.norm(d1, axis=1)
        deg1 = np.degrees(np.arctan2(d1[:, 1], d1[:, 0]))
        ok1 = (n1 >= 1e-4) & _band_mask_deg(deg1, allowed_bands)

        # 優先選取「當前點切線 ok1 即符合允許角帶」的點（防 > / < 尖角前段腳因 14px 前瞻踩到後段而被誤選，見 2202 F:1600）；
        # 僅在整個搜尋範圍內都找不到 ok1 時，才退而採納前瞻 ok2 以順利接彎。
        if np.any(ok1):
            valid = ok1
        else:
            f_idx = np.minimum(n - 1, cand_idxs + step)
            fi1 = np.minimum(n - 1, f_idx + step)
            fi0 = np.maximum(0, fi1 - step)
            d2 = path[fi1] - path[fi0]
            n2 = np.linalg.norm(d2, axis=1)
            deg2 = np.degrees(np.arctan2(d2[:, 1], d2[:, 0]))
            ok2 = (n2 >= 1e-4) & _band_mask_deg(deg2, allowed_bands)
            if not np.any(ok2):
                return None
            valid = ok2
        cand_idxs = cand_idxs[valid]
        cand_dists = cand_dists[valid]

    order = np.argsort(cand_dists)
    for pos in order:
        k = int(cand_idxs[pos])
        if check_straight_reverse and _is_straight_reverse(path, k, last_tangent):
            continue
        return k, float(cand_dists[pos])
    return None


def match_path(
    tracks: List[Track],
    previous: np.ndarray,
    center: np.ndarray,
    last_tangent: Optional[np.ndarray] = None,
    max_offset: float = cfg.MAX_OFFSET,
    allowed_bands: Optional[List[Tuple[float, float]]] = None,
    no_backtrack: bool = False,
):
    """第一層：比對上一幀錨點前後的線形，並帶 Anti-Reverse Guard、有序線段逐點篩選與單向不倒退視窗。"""
    best, best_cost = None, float("inf")
    old_anchor = previous[len(previous) // 2]
    back_win = 12 if no_backtrack else cfg.MAX_SHIFT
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
        lo, hi = max(0, i - back_win), i + 2 * cfg.LOOKAHEAD + 1
        pick = _closest_valid_point_idx(
            path, center, lo, hi,
            max_offset=max_offset + (35.0 if lo == 0 else 0.0),
            allowed_bands=allowed_bands,
            last_tangent=last_tangent,
            check_straight_reverse=True,
        )
        if pick is None:
            continue
        idx, dist_c = pick
        if dist_c <= max_offset or (idx == 0 and dist_c <= max_offset + 35.0):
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
    ignore_prev_dist: bool = False,
):
    """第二層方向連續性重鎖：逐點過濾有序線段角帶，轉過尖角後直接鎖定合法分支，不再被前段腳干擾成 LOST。"""
    if not tracks or last_tangent is None:
        return None
    min_dot = -0.90 if allow_sharp_turn else math.cos(math.radians(cfg.FALLBACK_ANGLE_DEG))
    best, best_score = None, float("inf")
    for track in tracks:
        path = track.points
        if len(path) < 8:
            continue
        pick = _closest_valid_point_idx(
            path, center, 0, len(path),
            max_offset=max_offset + 20.0,
            allowed_bands=allowed_bands,
            last_tangent=last_tangent,
            min_remaining=6,
            check_straight_reverse=False,
        )
        if pick is None:
            continue
        idx, dist_c = pick
        tan = local_tangent(path, idx, step=14)
        if tan is None:
            continue
        dot = float(np.dot(tan, last_tangent))
        # 若已通過有序線段方向驗證且允許尖角重鎖，放寬對前一段切線的 dot 限制以順利接上 > / < 尖角下一段
        if not (allow_sharp_turn and allowed_bands):
            if dot < min_dot:
                continue
        dist_prev = float(np.linalg.norm(path[idx] - last_anchor)) if last_anchor is not None else dist_c
        if allow_sharp_turn and not ignore_prev_dist and dist_prev > 85.0:
            continue
        score = dist_c * (0.90 if ignore_prev_dist else 0.65) + dist_prev * (0.10 if ignore_prev_dist else 0.35) + (1.0 - max(0.0, dot)) * 35.0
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


def apply_tello_deadzone(
    vx_img: float,
    vy_img: float,
    min_speed: float = cfg.MIN_MOVE_RC,
    max_total: float = cfg.MAX_TOTAL_RC,
) -> tuple:
    """將影像速度 (vx_img: 右+, vy_img: 下+) 轉為 Tello RC (lr, 0, ud, 0)。"""
    mag = math.hypot(vx_img, vy_img)
    if mag < 1e-3:
        return cfg.HOVER
    if mag < min_speed:
        scale = min_speed / mag
        vx_img *= scale
        vy_img *= scale
    mag2 = math.hypot(vx_img, vy_img)
    if mag2 > max_total:
        scale = max_total / mag2
        vx_img *= scale
        vy_img *= scale

    max_lim = int(round(max_total))
    lr = int(round(vx_img))
    ud = int(round(-vy_img))
    if ud > 0:
        ud = min(max_lim, ud + cfg.UP_BOOST_RC)
    lr = int(max(-max_lim, min(max_lim, lr)))
    ud = int(max(-max_lim, min(max_lim, ud)))
    return (lr, 0, ud, 0)


def steer(delta: np.ndarray, limit: float, min_speed: float = 10.0) -> tuple:
    length = float(np.linalg.norm(delta))
    if length < 3.0:
        return cfg.HOVER
    speed = min(float(limit), max(float(min_speed), length * 0.28))
    vel = (delta / length) * speed
    return apply_tello_deadzone(float(vel[0]), float(vel[1]), min_speed=min_speed)


def _clamp_velocity_no_backtrack(
    vx_img: float,
    vy_img: float,
    signs: Optional[Tuple[int, int]],
    tangent: Optional[np.ndarray] = None,
    min_fwd: float = cfg.MIN_MOVE_RC,
    drone_alt_cm: Optional[float] = None,
) -> Tuple[float, float]:
    """v8 單向不倒退速度護欄 + 高空頂棚橫移脫困：
    - 嚴格禁止沿當前賽段前進軸反向倒退（如向左段禁往右、向上段禁往下、左上段禁往右與往下）。
    - 當機身觸及 Tello 實測高度上限 (ToF >= 198cm) 且斜線仍欲爬升時，自動保證橫向推進力，防卡死頂棚。
    """
    if signs is not None:
        sx, sy = signs
        if sx < 0 and vx_img > 0.0:
            vx_img = 0.0
        elif sx > 0 and vx_img < 0.0:
            vx_img = 0.0
        if sy < 0 and vy_img > 0.0:
            vy_img = 0.0
        elif sy > 0 and vy_img < 0.0:
            vy_img = 0.0

    # 高空頂棚橫移脫困：實測 2202 F:1720..2110 Tello 卡在 ToF=207~212cm 無法再爬升，改保證水平推力順滑過頂點
    if (
        drone_alt_cm is not None
        and drone_alt_cm >= cfg.V8_CEILING_ALT_CM
        and vy_img < -1.5
        and tangent is not None
        and abs(float(tangent[0])) >= 0.25
    ):
        sx = signs[0] if signs is not None else 0
        if float(tangent[0]) < 0.0 and sx <= 0:
            vx_img = min(vx_img, -float(cfg.V8_CEILING_LATERAL_RC))
        elif float(tangent[0]) > 0.0 and sx >= 0:
            vx_img = max(vx_img, float(cfg.V8_CEILING_LATERAL_RC))

    if math.hypot(vx_img, vy_img) < 1e-3 and tangent is not None:
        vx_img = float(tangent[0]) * min_fwd
        vy_img = float(tangent[1]) * min_fwd
        if signs is not None:
            sx, sy = signs
            if sx < 0 and vx_img > 0.0:
                vx_img = 0.0
            elif sx > 0 and vx_img < 0.0:
                vx_img = 0.0
            if sy < 0 and vy_img > 0.0:
                vy_img = 0.0
            elif sy > 0 and vy_img < 0.0:
                vy_img = 0.0

    # 最終防呆：若切線與修正皆因瞬時反號被歸零，直接沿賽段前進符號軸輸出最小前進速度，絕不原地發呆 (0,0)
    if math.hypot(vx_img, vy_img) < 1e-3 and signs is not None:
        sx, sy = signs
        if sx != 0 or sy != 0:
            sn = math.hypot(float(sx), float(sy))
            vx_img = (float(sx) / sn) * min_fwd
            vy_img = (float(sy) / sn) * min_fwd

    return vx_img, vy_img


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
    no_backtrack: bool = False,
    no_backtrack_signs: Optional[Tuple[int, int]] = None,
    next_seg_band: Optional[Tuple[float, float]] = None,
    next_seg_signs: Optional[Tuple[int, int]] = None,
    drone_alt_cm: Optional[float] = None,
    min_move_rc: float = cfg.MIN_MOVE_RC,
    max_total_rc: float = cfg.MAX_TOTAL_RC,
    unlock_speed: bool = False,
    corner_brake: bool = False,
    upcoming_fork_dist: Optional[float] = None,
    diag_cruise_rc: Optional[float] = None,
    corr_limit_override: Optional[float] = None,
    zigzag_guard: bool = False,
) -> Plan:
    """沿前視方向推進 + 強阻尼法向 PID 置中；高偏移時平順降速邊走邊修，v8 加入單向不倒退與單軸死區補償。"""
    anchor = path[index]
    remaining = len(path) - 1 - index
    if remaining < 6:
        pid.reset()
        return Plan("LINE END - HOVER", path=path, anchor=anchor)

    offset = float(np.linalg.norm(anchor - center))
    eff_slow = min(float(cruise_rc), float(slow_rc))

    ahead = min(3 * cfg.LOOKAHEAD, remaining)
    bend = float(np.linalg.norm(path[index + ahead] - anchor)) < 0.92 * ahead
    reach = cfg.LOOKAHEAD // 2 if bend or near_fork else cfg.LOOKAHEAD
    target = path[index + min(reach, remaining)]
    chord = float(np.linalg.norm(target - anchor))
    tangent = (target - anchor) / chord if chord >= 2.0 else local_tangent(path, index, step=14)

    # 若前視切線 tangent 已轉入下一賽段角帶，立即切換為下一段的不倒退符號，絕不在過彎瞬間與轉向衝突
    eff_signs = no_backtrack_signs
    if no_backtrack and tangent is not None and next_seg_band is not None and next_seg_signs is not None:
        t_deg = float(math.degrees(math.atan2(float(tangent[1]), float(tangent[0]))))
        if _angle_in_band(t_deg, next_seg_band):
            eff_signs = next_seg_signs

    if offset > center_only_off:
        if not no_backtrack:
            return Plan("CENTER", steer(anchor - center, 13.0, min_speed=10.0), path, anchor, anchor)
        # v8 CENTER：保有 28% 切線推進 + 強化拉回速度 (15~18) + 單向不倒退 + 高空頂棚橫移脫困
        delta = anchor - center
        dlen = float(np.linalg.norm(delta))
        dir_vec = (delta / dlen) if dlen > 1e-3 else np.zeros(2, dtype=np.float32)
        if tangent is not None:
            blend = 0.72 * dir_vec + 0.28 * tangent
            bn = float(np.linalg.norm(blend))
            if bn > 1e-3:
                dir_vec = blend / bn
        spd = min(float(cfg.V8_CENTER_STEER_MAX), max(float(cfg.V8_CENTER_STEER_MIN), dlen * 0.30))
        vx_c, vy_c = float(dir_vec[0]) * spd, float(dir_vec[1]) * spd
        vx_c, vy_c = _clamp_velocity_no_backtrack(
            vx_c, vy_c, eff_signs, tangent=tangent,
            min_fwd=float(cfg.V8_CENTER_STEER_MIN), drone_alt_cm=drone_alt_cm,
        )
        rc_c = apply_tello_deadzone(vx_c, vy_c, min_speed=float(cfg.V8_CENTER_STEER_MIN), max_total=max_total_rc)
        return Plan("CENTER", rc_c, path, anchor, anchor)

    if chord < 2.0 or tangent is None:
        pid.reset()
        return Plan("UNCLEAR TURN - HOVER", path=path, anchor=anchor)

    normal = np.array([-tangent[1], tangent[0]])
    raw_error = float(np.dot(anchor - center, normal))
    scaled_error = raw_error * dist_scale
    if corr_limit_override is not None:
        corr_lim = float(corr_limit_override)
    else:
        corr_lim = float(cfg.V8_CORRECTION_LIMIT) if no_backtrack else float(cfg.CORRECTION_LIMIT)
    correction = pid.update(scaled_error, normal, time.monotonic(), correction_limit=corr_lim)

    slow = bend or near_fork or (offset > cfg.SLOW_OFFSET_THRESH) or (remaining < 2 * cfg.LOOKAHEAD)
    braking = False
    base_cruise = float(cruise_rc)
    if corner_brake:
        # v12: 斜線段專用巡航上限（抑制 LR+UD 雙軸耦合衝出與撞頂棚）
        if diag_cruise_rc is not None and abs(float(tangent[0])) >= 0.32 and abs(float(tangent[1])) >= 0.32:
            base_cruise = min(base_cruise, float(diag_cruise_rc))
        # v12: 遠距前瞻 115px (~0.9s) 偵測即將到來的轉角或三岔口，提前線性減速根除高速衝過頭！
        d_turn: Optional[float] = None
        if upcoming_fork_dist is not None and upcoming_fork_dist >= 0.0:
            d_turn = float(upcoming_fork_dist)
        t_now_vec = local_tangent(path, index, step=14)
        for probe in (45, 70, 95, int(cfg.V12_BRAKE_LOOKAHEAD_PX)):
            if probe > remaining:
                break
            p_ahead = path[index + probe]
            straight_ratio = float(np.linalg.norm(p_ahead - anchor)) / float(probe)
            t_ahead = local_tangent(path, index + probe, step=14)
            ang_turn = (
                t_now_vec is not None
                and t_ahead is not None
                and float(np.dot(t_now_vec, t_ahead)) < 0.85
            )
            if straight_ratio < 0.945 or ang_turn:
                d_turn = float(probe) if d_turn is None else min(d_turn, float(probe))
                break

        if slow:
            if near_fork or (d_turn is not None and d_turn <= 36.0):
                speed = min(eff_slow, float(cfg.V12_CORNER_MIN_RC))
            else:
                speed = eff_slow
        elif d_turn is not None and d_turn <= float(cfg.V12_BRAKE_LOOKAHEAD_PX):
            braking = True
            near_px = float(cfg.V12_BRAKE_NEAR_PX)
            far_px = float(cfg.V12_BRAKE_LOOKAHEAD_PX)
            if d_turn <= 36.0:
                speed = min(eff_slow, float(cfg.V12_CORNER_MIN_RC))
            elif d_turn <= near_px:
                speed = eff_slow
            else:
                frac = (d_turn - near_px) / max(1.0, far_px - near_px)
                speed = eff_slow + frac * max(0.0, base_cruise - eff_slow)
        else:
            speed = base_cruise
    else:
        speed = eff_slow if slow else base_cruise

    if offset > cfg.SLOW_OFFSET_THRESH:
        span = max(20.0, float(center_only_off - cfg.SLOW_OFFSET_THRESH))
        ratio = max(0.65, 1.0 - (offset - cfg.SLOW_OFFSET_THRESH) / span * 0.35)
        speed = max(float(min_move_rc), speed * ratio)

    if unlock_speed:
        # v11: 解除舊版 `0.95 * chord` 因 LOOKAHEAD=22 把直線死鎖在 21、彎道鎖在 15 的隱藏限速！
        # 僅當接近線尾導致 chord < reach 時等比收斂降速，正常巡航完整釋放 cruise_rc / slow_rc。
        end_scale = min(1.0, chord / max(1.0, float(reach)))
        along_spd = max(float(min_move_rc) if chord >= 4.0 else 8.0, speed * end_scale)
    else:
        along_spd = max(float(min_move_rc) if chord >= 4.0 else 8.0, min(speed, 0.95 * chord))
    velocity = along_spd * tangent + correction * normal
    vx_img, vy_img = float(velocity[0]), float(velocity[1])

    if no_backtrack:
        # 單軸法向死區補償：大法向偏移 (>=18px) 且 PID 同向出力時，避免水平/垂直修正軸卡在 Tello 死區 (2202 F:2720 UD=-9)
        if abs(raw_error) >= 18.0 and (correction * raw_error) > 0.0 and eff_signs is not None:
            sx, sy = eff_signs
            if sy == 0 and abs(vy_img) >= 3.0 and abs(vy_img) < float(cfg.V8_CROSS_MIN_RC):
                vy_img = math.copysign(float(cfg.V8_CROSS_MIN_RC), vy_img)
            elif sx == 0 and abs(vx_img) >= 3.0 and abs(vx_img) < float(cfg.V8_CROSS_MIN_RC):
                vx_img = math.copysign(float(cfg.V8_CROSS_MIN_RC), vx_img)
        vx_img, vy_img = _clamp_velocity_no_backtrack(
            vx_img, vy_img, eff_signs, tangent=tangent,
            min_fwd=float(min_move_rc), drone_alt_cm=drone_alt_cm,
        )
        # v13: 純水平 / 純垂直賽段「切線與前進方向一致」時保證主軸達 min_move_rc，避免法向修正把 LR 壓成 +10 卡在死區；
        # 若切線已轉向下一段 (如抵 `>` 尖角)，則不硬推主軸，順暢等候 5 幀切段。
        if zigzag_guard and eff_signs is not None and tangent is not None:
            sx, sy = eff_signs
            if sy == 0 and sx != 0 and (float(sx) * float(tangent[0]) >= 0.5) and sx * vx_img < float(min_move_rc):
                vx_img = float(sx) * float(min_move_rc)
            elif sx == 0 and sy != 0 and (float(sy) * float(tangent[1]) >= 0.5) and sy * vy_img < float(min_move_rc):
                vy_img = float(sy) * float(min_move_rc)

    rc = apply_tello_deadzone(vx_img, vy_img, min_speed=min_move_rc, max_total=max_total_rc)
    status_str = "TRACE SLOW" if slow else ("TRACE BRAKE" if braking else "TRACE")
    return Plan(
        status_str,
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
        self.seg_enter_time: Optional[float] = None
        self.seg_on_frames = 0
        self.seg_progress_frames = 0
        self.pid.reset()

    def current_segment_label(self, route: Optional[str]) -> str:
        segs = ROUTE_SEGMENTS.get(route or "")
        if not segs:
            return ""
        idx = max(0, min(len(segs) - 1, self.seg_idx))
        return f"Seg{idx + 1}/7:{segs[idx][0]}"

    def _is_next_segment_unlocked(
        self,
        route: Optional[str],
        now: float,
        segment_guard: bool = False,
        fork_label: str = "",
        dwell_scale: float = 1.0,
        zigzag_guard: bool = False,
        drone_alt_cm: Optional[float] = None,
    ) -> bool:
        segs = ROUTE_SEGMENTS.get(route or "")
        if not segs or self.seg_idx >= len(segs) - 1:
            return False
        if not segment_guard:
            return True
        # 若當前已確認/鎖定對應下一賽段的真三岔口（僅允許 +1 段），立即解鎖
        fmap = FORK_MIN_SEGMENT.get(route or "", {})
        active_fork = fork_label or (self.locked_fork or "")
        if active_fork and fmap.get(active_fork) == self.seg_idx + 1:
            return True
        # v13: 底線 Seg7 (S7_LEFT_END) 位於牆下緣 (~115~155cm)，高空 >=175cm 時無真岔口絕不解鎖（防 2033 F:1280 於 193cm `<` 突刺誤跳 Seg7）
        if zigzag_guard and self.seg_idx == len(segs) - 2:
            if drone_alt_cm is not None and drone_alt_cm >= cfg.V13_SEG7_MAX_ALT_CM:
                return False
        dwell_tbl = SEGMENT_MIN_DWELL.get(route or "")
        if not dwell_tbl:
            return True
        min_sec, min_frames = dwell_tbl[max(0, min(len(dwell_tbl) - 1, self.seg_idx))]
        eff_sec = min_sec * dwell_scale
        eff_frames = int(round(min_frames * dwell_scale))
        elapsed = (now - self.seg_enter_time) if self.seg_enter_time is not None else 0.0
        # v13: S4_RIGHT / S5_RIGHT 必先累計足量實質右飛幀數 (LR>=+13)，確認物理上已離開 `<` 尖角才解鎖下一段斜線！
        if zigzag_guard and segs[self.seg_idx][0] in ("S4_RIGHT", "S5_RIGHT"):
            eff_sec = max(eff_sec, cfg.V13_RIGHT_MIN_SEC)
            if self.seg_progress_frames < cfg.V13_RIGHT_MIN_PROG_FRAMES:
                return False
        return elapsed >= eff_sec and self.seg_on_frames >= eff_frames

    def _allowed_bands(
        self,
        route: Optional[str],
        allow_next: bool = True,
    ) -> Optional[List[Tuple[float, float]]]:
        segs = ROUTE_SEGMENTS.get(route or "")
        if not segs:
            return None
        idx = max(0, min(len(segs) - 1, self.seg_idx))
        bands = [segs[idx][1]]
        if allow_next and idx + 1 < len(segs):
            bands.append(segs[idx + 1][1])
        return bands

    def _active_no_backtrack_signs(
        self,
        route: Optional[str],
        tan: Optional[np.ndarray],
        allow_next: bool = True,
    ) -> Optional[Tuple[int, int]]:
        """回傳當前應套用的單向不倒退符號限制；僅在下一段已解鎖且前視切線切入下一段角帶時才切換規則。"""
        segs = ROUTE_SEGMENTS.get(route or "")
        sign_tbl = SEGMENT_NO_BACKTRACK.get(route or "")
        if not segs or not sign_tbl:
            return None
        idx = max(0, min(len(segs) - 1, self.seg_idx))
        if allow_next and tan is not None and idx + 1 < len(segs):
            deg = float(math.degrees(math.atan2(float(tan[1]), float(tan[0]))))
            if _angle_in_band(deg, segs[idx + 1][1]) and not _angle_in_band(deg, segs[idx][1]):
                return sign_tbl[idx + 1]
        return sign_tbl[idx]

    def _advance_segment(
        self,
        route: Optional[str],
        tan: Optional[np.ndarray],
        fork_label: str = "",
        confirm_hits: int = 4,
        segment_guard: bool = False,
        now: Optional[float] = None,
        relocked: bool = False,
        tan_fwd: Optional[np.ndarray] = None,
        dwell_scale: float = 1.0,
        zigzag_guard: bool = False,
        remaining: int = 999,
        tan_far: Optional[np.ndarray] = None,
        drone_alt_cm: Optional[float] = None,
    ) -> None:
        segs = ROUTE_SEGMENTS.get(route or "")
        if not segs:
            return
        t_now = time.monotonic() if now is None else now
        if self.seg_enter_time is None:
            self.seg_enter_time = t_now

        # 累計在本段內的穩定追蹤幀數（非 relock 且切線落在本段角帶內）
        cur_band = segs[max(0, min(len(segs) - 1, self.seg_idx))][1]
        if not relocked and tan is not None:
            cur_deg = float(math.degrees(math.atan2(float(tan[1]), float(tan[0]))))
            if _angle_in_band(cur_deg, cur_band):
                self.seg_on_frames += 1

        # 若剛通過已知真岔口，推進至該岔口對應賽段（segment_guard 模式僅允許 +1 段，杜絕雜訊岔口跨段瞬移！）
        if fork_label:
            fmap = FORK_MIN_SEGMENT.get(route or "", {})
            min_seg = fmap.get(fork_label)
            if min_seg is not None:
                valid_jump = (min_seg == self.seg_idx + 1) if segment_guard else (min_seg > self.seg_idx)
                if valid_jump:
                    self.seg_idx = min_seg
                    self.next_seg_hits = 0
                    self.seg_enter_time = t_now
                    self.seg_on_frames = 0
                    self.seg_progress_frames = 0
                    return
        if tan is None or self.seg_idx >= len(segs) - 1:
            return

        if segment_guard:
            # 嚴格防早跳：重鎖幀不推進、未過最小停留期/實質前進門檻不推進、短突刺不推進
            if relocked or not self._is_next_segment_unlocked(
                route, t_now, segment_guard=True, fork_label=fork_label,
                dwell_scale=dwell_scale, zigzag_guard=zigzag_guard, drone_alt_cm=drone_alt_cm,
            ):
                self.next_seg_hits = 0
                return
            if zigzag_guard and remaining < cfg.V13_ADV_MIN_REMAINING_PX:
                self.next_seg_hits = 0
                return

        deg = float(math.degrees(math.atan2(float(tan[1]), float(tan[0]))))
        nxt_band = segs[self.seg_idx + 1][1]
        in_cur = _angle_in_band(deg, cur_band)
        in_nxt = _angle_in_band(deg, nxt_band)

        # v9/v13 雙/三切線直線驗證：確保當前點、+12px、以及 v13 的 +24px 遠切線皆穩定共線（拒絕 `<` 舊腳與 18px 突刺）
        straight_ok = True
        if segment_guard:
            if tan_fwd is None:
                straight_ok = False
            else:
                deg_f = float(math.degrees(math.atan2(float(tan_fwd[1]), float(tan_fwd[0]))))
                in_nxt_f = _angle_in_band(deg_f, nxt_band) and not _angle_in_band(deg_f, cur_band)
                dot_f = float(np.dot(tan, tan_fwd))
                straight_ok = in_nxt_f and (dot_f >= cfg.V9_SEG_STRAIGHT_DOT)
            if straight_ok and zigzag_guard:
                if tan_far is None:
                    straight_ok = False
                else:
                    deg_far = float(math.degrees(math.atan2(float(tan_far[1]), float(tan_far[0]))))
                    in_nxt_far = _angle_in_band(deg_far, nxt_band) and not _angle_in_band(deg_far, cur_band)
                    dot_far = float(np.dot(tan, tan_far))
                    straight_ok = in_nxt_far and (dot_far >= cfg.V9_SEG_STRAIGHT_DOT)

        if in_nxt and not in_cur and straight_ok:
            self.next_seg_hits += 1
            if self.next_seg_hits >= confirm_hits:
                self.seg_idx += 1
                self.next_seg_hits = 0
                self.seg_enter_time = t_now
                self.seg_on_frames = 0
                self.seg_progress_frames = 0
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

    def _is_fork_allowed_for_seg(self, name: str, route: Optional[str], segment_guard: bool) -> bool:
        """v12: 過濾與當前賽段不符的亂序假岔口（根除 2010 F:715 在 Seg1 Marker 1 黑框誤鎖 Seg6 的 BASE -> LEFT！）。"""
        if not segment_guard or not route:
            return True
        min_seg = FORK_MIN_SEGMENT.get(route, {}).get(name)
        if min_seg is None:
            return True
        return min_seg <= self.seg_idx + 1

    def check_fork(
        self,
        track: Track,
        index: int,
        allow_blocked_start: bool = False,
        route: Optional[str] = None,
        segment_guard: bool = False,
    ):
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
            if not self._is_fork_allowed_for_seg(name, route, segment_guard):
                continue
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
        no_backtrack: bool = False,
        drone_alt_cm: Optional[float] = None,
        segment_guard: bool = False,
        now: Optional[float] = None,
        min_move_rc: float = cfg.MIN_MOVE_RC,
        max_total_rc: float = cfg.MAX_TOTAL_RC,
        dwell_scale: float = 1.0,
        unlock_speed: bool = False,
        bypass_unknown_frames: int = cfg.UNKNOWN_FORK_BYPASS_FRAMES,
        smart_blocked_start: bool = False,
        corner_brake: bool = False,
        diag_cruise_rc: Optional[float] = None,
        corr_limit_override: Optional[float] = None,
        zigzag_guard: bool = False,
    ) -> Tuple[Plan, bool]:
        t_now = time.monotonic() if now is None else now
        if self.seg_enter_time is None:
            self.seg_enter_time = t_now
        center = np.array([mask_shape[1] / 2.0, mask_shape[0] / 2.0])
        finish_2d = markers_2d.get(self.end_id)
        relocked = False
        allow_next = self._is_next_segment_unlocked(
            route, t_now, segment_guard=segment_guard, dwell_scale=dwell_scale,
            zigzag_guard=zigzag_guard, drone_alt_cm=drone_alt_cm,
        )
        allowed_bands = self._allowed_bands(route, allow_next=allow_next)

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
                no_backtrack=no_backtrack,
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
                        ignore_prev_dist=(corner_brake and self.lost_frames >= 12),
                    )
                if match is not None:
                    relocked = True
                    self.pid.reset()
            if match is None:
                self.interrupt()
                self.unknown_fork_frames = 0
                self.lost_frames += 1
                if self.lost_frames <= cfg.LOST_LINE_RECOVER_FRAMES:
                    if no_backtrack:
                        rec_signs = self._active_no_backtrack_signs(
                            route, self.last_tangent, allow_next=allow_next
                        )
                        if float(np.linalg.norm(self.last_anchor_err)) > 8.0:
                            err_v = self.last_anchor_err / max(1e-3, float(np.linalg.norm(self.last_anchor_err)))
                            if self.last_tangent is not None:
                                blend = 0.65 * err_v + 0.35 * self.last_tangent
                                bn = float(np.linalg.norm(blend))
                                err_v = (blend / bn) if bn > 1e-3 else err_v
                            vx_r, vy_r = float(err_v[0]) * 15.0, float(err_v[1]) * 15.0
                        elif self.last_tangent is not None and self.lost_frames <= 24:
                            vx_r = float(self.last_tangent[0]) * 15.0
                            vy_r = float(self.last_tangent[1]) * 15.0
                        else:
                            return Plan(f"LOST RECOVER ({self.lost_frames}/{cfg.LOST_LINE_RECOVER_FRAMES})", cfg.HOVER), False
                        vx_r, vy_r = _clamp_velocity_no_backtrack(
                            vx_r, vy_r, rec_signs, tangent=self.last_tangent,
                            min_fwd=15.0, drone_alt_cm=drone_alt_cm,
                        )
                        rec_rc = apply_tello_deadzone(vx_r, vy_r, min_speed=15.0)
                    elif float(np.linalg.norm(self.last_anchor_err)) > 8.0:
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

        # v11: 若已離開尖角/岔口正沿當前賽段前向延伸（剩餘 >=20px 且前向切線符合當前賽段角帶），
        # 後方端點 blocked_start 不應再觸發 UNKNOWN FORK - HOVER 卡死（解決 1937 F:1020/1228 卡頓 80 幀！）
        auto_allow_bstart = self.bypass_blocked_until_frames > 0
        if smart_blocked_start and not auto_allow_bstart and track.blocked_start and (len(path) - 1 - index) >= 20:
            segs_cur = ROUTE_SEGMENTS.get(route or "")
            if segs_cur:
                cur_band = segs_cur[min(self.seg_idx, len(segs_cur) - 1)][1]
                t_leave = local_tangent(path, index, step=14)
                if t_leave is not None:
                    deg_leave = float(math.degrees(math.atan2(float(t_leave[1]), float(t_leave[0]))))
                    if _angle_in_band(deg_leave, cur_band):
                        auto_allow_bstart = True

        allowed, label, joint = self.check_fork(
            track, index,
            allow_blocked_start=auto_allow_bstart,
            route=route,
            segment_guard=(segment_guard and corner_brake),
        )
        if not allowed:
            if "UNKNOWN FORK" in label:
                self.unknown_fork_frames += 1
                if self.unknown_fork_frames >= bypass_unknown_frames:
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
                self.unknown_fork_frames = max(0, self.unknown_fork_frames - 1) if smart_blocked_start else 0
            if not allowed:
                # 重要：在 UNKNOWN FORK / CHECK 停頓期間不覆寫 self.previous 與 last_tangent，
                # 避免毛刺或短突刺污染方向記憶造成倒飛
                self.pid.reset()
                return Plan(label, path=path, anchor=path[index], junction=joint), False
        else:
            # v11: 單幀閃爍改遞減不瞬間歸零，杜絕 1937 F:1228..1280 反覆差 1 幀歸零卡 52 幀
            self.unknown_fork_frames = max(0, self.unknown_fork_frames - 1) if smart_blocked_start else 0

        tan = local_tangent(path, index, step=14)
        tan_fwd = local_tangent(path, min(len(path) - 1, index + 12), step=14)
        tan_far = local_tangent(path, min(len(path) - 1, index + 24), step=14)
        rem_px = len(path) - 1 - index
        adv_hits = cfg.V9_SEG_CONFIRM_HITS if segment_guard else (2 if no_backtrack else 4)
        self._advance_segment(
            route, tan,
            fork_label=label if joint is not None else "",
            confirm_hits=adv_hits,
            segment_guard=segment_guard,
            now=t_now,
            relocked=relocked,
            tan_fwd=tan_fwd,
            dwell_scale=dwell_scale,
            zigzag_guard=zigzag_guard,
            remaining=rem_px,
            tan_far=tan_far,
            drone_alt_cm=drone_alt_cm,
        )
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
        # 重新檢查下一段解鎖狀態（若剛剛前進至新賽段，立刻封鎖新賽段的下一段！）
        allow_next_after = self._is_next_segment_unlocked(
            route, t_now, segment_guard=segment_guard,
            fork_label=label if joint is not None else "",
            dwell_scale=dwell_scale,
            zigzag_guard=zigzag_guard,
            drone_alt_cm=drone_alt_cm,
        )
        segs = ROUTE_SEGMENTS.get(route or "")
        # v13: 在 S4_RIGHT / S5_RIGHT 折返橫段，禁止 follow() 與 nb_signs 在正式切段前預先翻轉成「往左」符號，
        # 徹底杜絕 2033 F:1150 尚在 `<` 尖角就被舊腳拉回左飛 (LR=-18)！
        in_right_bridge = bool(
            zigzag_guard and segs and segs[min(self.seg_idx, len(segs) - 1)][0] in ("S4_RIGHT", "S5_RIGHT")
        )
        nb_signs = (
            self._active_no_backtrack_signs(route, tan, allow_next=(allow_next_after and not in_right_bridge))
            if no_backtrack
            else None
        )
        sign_tbl = SEGMENT_NO_BACKTRACK.get(route or "")
        next_band = (
            segs[self.seg_idx + 1][1]
            if (no_backtrack and allow_next_after and not in_right_bridge and segs and self.seg_idx + 1 < len(segs))
            else None
        )
        next_signs = (
            sign_tbl[self.seg_idx + 1]
            if (no_backtrack and allow_next_after and not in_right_bridge and sign_tbl and self.seg_idx + 1 < len(sign_tbl))
            else None
        )
        upcoming_fork_dist: Optional[float] = None
        if corner_brake:
            for fi, fname in track.forks:
                if fi >= index and self._is_fork_allowed_for_seg(fname, route, segment_guard):
                    d_f = float(fi - index)
                    upcoming_fork_dist = d_f if upcoming_fork_dist is None else min(upcoming_fork_dist, d_f)
            if track.blocked_end:
                d_end = float(len(path) - 1 - index)
                upcoming_fork_dist = d_end if upcoming_fork_dist is None else min(upcoming_fork_dist, d_end)

        plan = follow(
            path, index, center, self.pid, joint is not None,
            cruise_rc, slow_rc, center_only_off, dist_scale=dist_scale,
            no_backtrack=no_backtrack,
            no_backtrack_signs=nb_signs,
            next_seg_band=next_band,
            next_seg_signs=next_signs,
            drone_alt_cm=drone_alt_cm,
            min_move_rc=min_move_rc,
            max_total_rc=max_total_rc,
            unlock_speed=unlock_speed,
            corner_brake=corner_brake,
            upcoming_fork_dist=upcoming_fork_dist,
            diag_cruise_rc=diag_cruise_rc,
            corr_limit_override=corr_limit_override,
            zigzag_guard=zigzag_guard,
        )
        # v13: 記錄當前賽段實質推進幀數（排除在死區原地晃動卻把停留門檻耗完）
        if zigzag_guard and not relocked and ("TRACE" in plan.status) and sign_tbl:
            sx_cur, sy_cur = sign_tbl[min(self.seg_idx, len(sign_tbl) - 1)]
            p_lr, _, p_ud, _ = plan.rc
            if sy_cur == 0 and sx_cur != 0:
                if sx_cur * p_lr >= cfg.V13_PROGRESS_MIN_RC:
                    self.seg_progress_frames += 1
            elif sx_cur == 0 and sy_cur != 0:
                if sy_cur * (-p_ud) >= cfg.V13_PROGRESS_MIN_RC:
                    self.seg_progress_frames += 1
            else:
                if (sx_cur * p_lr >= 8) or (sy_cur * (-p_ud) >= 8):
                    self.seg_progress_frames += 1
        # LINE END 狀態同樣不覆寫 self.previous，防突刺尖端污染波形指紋
        if "LINE END" not in plan.status:
            self.previous = signature(path, index)

        if relocked:
            plan.status = f"RELOCK | {plan.status}"
        if joint is not None:
            plan.status = f"{label} | {plan.status}"
            plan.junction = joint
        return plan, reached_end_geom
