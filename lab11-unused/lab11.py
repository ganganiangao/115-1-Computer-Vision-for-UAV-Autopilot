"""
lab11.py — 聖誕樹牆面賽道（起點 ArUco ID 2 -> 終點 ArUco ID 4）

獨立重寫，不沿用 lab10。每次執行都會建立 results/YYYY-MM-DD-HHMM_<名稱>/ ：
    flight.log     完整事件 log（狀態切換、轉角、警告、錯誤）
    telemetry.csv  每幀一行：時間、狀態、段落、誤差、RC 指令、高度、yaw、電量...
    flight.mp4     左 = 無人機原始 RGB；右 = 處理後畫面（遮罩、探針、HUD）
    summary.json   結束時的摘要（結果、各段耗時、路線）
fix.md 由事後分析時另外寫入同一資料夾。

執行：
    python lab11.py --name test1                 # 真機（Tello）
    python lab11.py --name sim --source clip.mp4 # 用影片離線測試流程（不送任何指令）
    python lab11.py --route snorlax              # 另一條路線

按鍵（視窗要在前景）：
    1 起飛   2 降落   3 急停懸停   ESC 緊急降落並結束   q 結束
    n 強制跳到下一段   r 回到 SEARCH   w/s/a/d 前後左右   x/z 上下   c/v 轉向
"""
import argparse
import csv
import json
import logging
import math
import os
import threading
import time
from datetime import datetime

import cv2
import cv2.aruco as aruco
import numpy as np

# ==========================================================
# 參數
# ==========================================================
START_ID, END_ID = 2, 4
MARKER_CM = 15.0
WALL_DIST_CM = 95.0            # 對準 / 巡航時與牆面的目標距離
ALIGN_TOL = dict(x=15.0, y=15.0, z=8.0, yaw=8.0)
ALIGN_FRAMES = 20              # 對齊需連續達標幀數

BLACK_THRESH = 70              # 灰階 < 此值視為黑線
MORPH_K = 5
LINE_SPEED = 18                # 沿線速度 (RC 單位)
LAT_KP = 0.12                  # 橫向（垂直於線）修正增益：px -> RC
LAT_MAX = 16
LAT_DEADBAND = 6               # px
YAW_KP = 1.2                   # IMU yaw 鎖定（維持機身平行牆面）
PROBE_FRAC = 0.30              # 探針離畫面中心的距離（畫面高度比例）
PROBE_BOX_FRAC = 0.16          # 探針方塊邊長（畫面高度比例）
PROBE_ON = 0.10                # 探針黑線佔比 >= 此值算「有線」
PROBE_OFF = 0.03               # 探針黑線佔比 <= 此值算「沒線」
TURN_CONFIRM = 3               # 轉角條件連續成立幀數
LOST_FRAMES = 12               # 全畫面無線連續幀數 -> 強制進下一段
SEG_MIN_TIME = 2.0             # 每段至少飛這麼久才允許轉角
SEG_MAX_TIME = 14.0            # 超過視為卡住，強制轉下一段並警告
FINAL_SEARCH_SPEED = 10

# 路線：(名稱, 行進角度)。角度以畫面為準：0=右、90=上、180=左、-90=下。
# 角度由規格圖量得，需要現場微調。
ROUTES = {
    "gingerbread": [("R", 0), ("D", -90), ("UR_low", 39), ("L", 180),
                    ("UR_steep", 58), ("R", 0), ("U", 90)],
    "snorlax":     [("R", 0), ("DR_a", -52), ("L", 180), ("DR_b", -45),
                    ("U", 90), ("R", 0), ("U", 90)],
}

log = logging.getLogger("lab11")
_SIM_T = [None]          # 離線影片時用影片時間當時鐘（比真實時間快時才不會誤判）


def clock():
    return _SIM_T[0] if _SIM_T[0] is not None else time.time()


# ==========================================================
# results 資料夾 / 錄影 / 遙測
# ==========================================================
class Run:
    def __init__(self, name):
        stamp = datetime.now().strftime("%Y-%m-%d-%H%M")      # 等同 date +%F-%H%M
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
        self.dir = os.path.join(base, f"{stamp}_{name}")
        os.makedirs(self.dir, exist_ok=True)
        fh = logging.FileHandler(os.path.join(self.dir, "flight.log"), encoding="utf-8")
        sh = logging.StreamHandler()
        fmt = logging.Formatter("%(asctime)s.%(msecs)03d %(levelname)-5s %(message)s", "%H:%M:%S")
        for h in (fh, sh):
            h.setFormatter(fmt)
            log.addHandler(h)
        log.setLevel(logging.DEBUG)
        self.t0 = time.time()
        self.writer = None
        self.csv_f = open(os.path.join(self.dir, "telemetry.csv"), "w", newline="", encoding="utf-8")
        self.csv = None
        self.events = []
        self.frames = 0

    def t(self):
        return time.time() - self.t0

    def write_frame(self, left, right):
        h = 480
        def rs(im):
            return cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))
        pair = np.hstack([rs(left), rs(right)])
        if self.writer is None:
            path = os.path.join(self.dir, "flight.mp4")
            self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30,
                                          (pair.shape[1], pair.shape[0]))
        self.writer.write(pair)
        self.frames += 1

    def row(self, d):
        if self.csv is None:
            self.csv = csv.DictWriter(self.csv_f, fieldnames=list(d.keys()))
            self.csv.writeheader()
        self.csv.writerow(d)
        if self.frames % 30 == 0:
            self.csv_f.flush()

    def close(self, summary):
        if self.writer:
            self.writer.release()
        self.csv_f.close()
        summary["duration_s"] = round(self.t(), 2)
        summary["frames"] = self.frames
        summary["events"] = self.events
        with open(os.path.join(self.dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
        log.info("結果已存到 %s", self.dir)


# ==========================================================
# 影像處理
# ==========================================================
def make_aruco():
    d = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    p = aruco.DetectorParameters_create()
    p.adaptiveThreshWinSizeMin, p.adaptiveThreshWinSizeMax, p.adaptiveThreshWinSizeStep = 3, 23, 5
    p.minMarkerPerimeterRate = 0.015
    return d, p


def line_mask(bgr, corners):
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    m = cv2.inRange(gray, 0, BLACK_THRESH)
    for c in corners or []:                       # ArUco 的黑框不能算成線
        x, y, w, h = cv2.boundingRect(c[0].astype(np.int32))
        pad = int(0.25 * max(w, h)) + 8
        cv2.rectangle(m, (x - pad, y - pad), (x + w + pad, y + h + pad), 0, -1)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (MORPH_K, MORPH_K))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, k)


def unit(angle_deg):
    """行進角度 -> 畫面座標單位向量 (x 右, y 下)"""
    a = math.radians(angle_deg)
    return np.array([math.cos(a), -math.sin(a)])


def probe(mask, center, d, frac=PROBE_FRAC):
    """在 center + d*frac*H 處取方塊，回傳黑線佔比與方塊（供畫圖）"""
    h, w = mask.shape
    side = int(h * PROBE_BOX_FRAC)
    cx = int(center[0] + d[0] * h * frac)
    cy = int(center[1] + d[1] * h * frac)
    x1, y1 = max(0, cx - side // 2), max(0, cy - side // 2)
    x2, y2 = min(w, cx + side // 2), min(h, cy + side // 2)
    if x2 <= x1 or y2 <= y1:
        return 0.0, (cx, cy, x1, y1, x2, y2)
    return cv2.countNonZero(mask[y1:y2, x1:x2]) / float((x2 - x1) * (y2 - y1)), (cx, cy, x1, y1, x2, y2)


def lateral_error(mask, d):
    """中心圓內的黑線質心，取垂直於行進方向 d 的分量（px）。
    正值 = 線在 d 的左手邊（畫面座標）。回傳 (err, n_pixels)"""
    h, w = mask.shape
    roi = np.zeros_like(mask)
    cv2.circle(roi, (w // 2, h // 2), int(h * 0.32), 255, -1)
    ys, xs = np.nonzero(cv2.bitwise_and(mask, roi))
    if len(xs) < 150:
        return 0.0, len(xs)
    c = np.array([xs.mean() - w / 2, ys.mean() - h / 2])
    n = np.array([d[1], -d[0]])                    # d 逆時針 90°（畫面座標下為左手邊）
    return float(c @ n), len(xs)


def marker_pose(corners, ids, target, K, dist):
    if ids is None or target not in ids.flatten():
        return None
    i = list(ids.flatten()).index(target)
    rv, tv, _ = aruco.estimatePoseSingleMarkers(corners, MARKER_CM, K, dist)
    rvec, tvec = rv[i][0], tv[i][0]
    R, _ = cv2.Rodrigues(rvec)
    z = R @ np.array([0, 0, 1.0])
    yaw = math.degrees(math.atan2(z[0], z[2]))
    yaw = (yaw - 180 + 180) % 360 - 180            # 牆面正對時約 0
    return dict(x=float(tvec[0]), y=float(-tvec[1]), z=float(tvec[2]), yaw=yaw, rvec=rvec, tvec=tvec)


def clamp(v, lim):
    return int(max(-lim, min(lim, v)))


# ==========================================================
# 飛行控制器
# ==========================================================
class Pilot:
    """狀態：SEARCH(找 ID2) -> ALIGN(對準 ID2) -> FOLLOW(依路線追線) -> FINAL(對準 ID4) -> DONE"""

    def __init__(self, route, K, dist):
        self.route, self.K, self.dist = ROUTES[route], K, dist
        self.route_name = route
        self.reset()

    def reset(self):
        self.state = "SEARCH"
        self.seg = 0
        self.seg_t0 = clock()
        self.align_cnt = 0
        self.turn_cnt = 0
        self.lost_cnt = 0
        self.wall_yaw = None
        self.follow_t0 = None
        self.seg_log = []
        self.prev_lat = 0.0

    def goto(self, state, why):
        log.info("STATE %s -> %s | %s", self.state, state, why)
        self.state = state
        self.seg_t0 = clock()
        self.align_cnt = 0

    def next_segment(self, why, info):
        now = clock()
        name, _ = self.route[self.seg]
        self.seg_log.append(dict(seg=self.seg, name=name, dur=round(now - self.seg_t0, 2), why=why))
        log.info("SEG %d(%s) -> %s | %s | 本段 %.2fs | 探針 cur=%.2f next=%.2f lost=%d",
                 self.seg, name,
                 self.route[self.seg + 1][0] if self.seg + 1 < len(self.route) else "END",
                 why, now - self.seg_t0, info.get("p_cur", -1), info.get("p_next", -1), self.lost_cnt)
        self.seg = min(self.seg + 1, len(self.route) - 1)
        self.seg_t0 = now
        self.turn_cnt = self.lost_cnt = 0

    def step(self, bgr, yaw_now, flying):
        """回傳 (lr, fb, ud, yaw_rc, vis_frame, mask, info)"""
        now = clock()
        d_, p_ = make_aruco_cached()
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = aruco.detectMarkers(gray, d_, parameters=p_)
        mask = line_mask(bgr, corners)
        vis = bgr.copy()
        if ids is not None:
            aruco.drawDetectedMarkers(vis, corners, ids)
        h, w = mask.shape
        ctr = (w / 2.0, h / 2.0)
        lr = fb = ud = yw = 0
        info = dict(ids=ids.flatten().tolist() if ids is not None else [], p_cur=-1, p_next=-1,
                    lat=0.0, npx=int(cv2.countNonZero(mask)), line_px=0, note="")

        if self.state in ("SEARCH", "ALIGN", "FINAL"):
            target = END_ID if self.state == "FINAL" else START_ID
            pose = marker_pose(corners, ids, target, self.K, self.dist)
            if pose is None:
                self.align_cnt = max(0, self.align_cnt - 1)
                info["note"] = f"找不到 ID{target}, 目前看到 {info['ids']}"
                if self.state == "FINAL":                      # 終點跑掉：沿最後一段方向慢慢滑
                    d = unit(self.route[-1][1]) * FINAL_SEARCH_SPEED
                    lr, ud = int(d[0]), int(-d[1])
            else:
                if self.state == "SEARCH":
                    self.goto("ALIGN", f"看到 ID{START_ID} dist={pose['z']:.0f}cm")
                aruco.drawAxis(vis, self.K, self.dist, pose["rvec"], pose["tvec"], 8)
                ez = pose["z"] - WALL_DIST_CM
                lr = clamp(0.5 * pose["x"], 30)
                ud = clamp(0.75 * pose["y"], 30)
                fb = clamp(1.0 * ez, 30)
                yw = clamp(-2.0 * pose["yaw"], 30)
                ok = (abs(pose["x"]) <= ALIGN_TOL["x"] and abs(pose["y"]) <= ALIGN_TOL["y"]
                      and abs(ez) <= ALIGN_TOL["z"] and abs(pose["yaw"]) <= ALIGN_TOL["yaw"])
                self.align_cnt = self.align_cnt + 1 if ok else max(0, self.align_cnt - 1)
                info["note"] = (f"ID{target} x={pose['x']:+.0f} y={pose['y']:+.0f} z={pose['z']:.0f} "
                                f"yaw={pose['yaw']:+.0f} ok={ok} cnt={self.align_cnt}/{ALIGN_FRAMES}")
                if self.align_cnt >= ALIGN_FRAMES:
                    if self.state == "ALIGN":
                        self.wall_yaw = yaw_now
                        self.follow_t0 = now
                        self.seg = 0
                        self.goto("FOLLOW", f"對準完成，鎖定 wall_yaw={yaw_now}°，路線 {self.route_name}")
                    else:
                        self.goto("DONE", f"終點 ID{END_ID} 對準，降落")
                        info["land"] = True

        elif self.state == "FOLLOW":
            name, ang = self.route[self.seg]
            d = unit(ang)
            seg_t = now - self.seg_t0
            last = self.seg == len(self.route) - 1

            # 最後一段看到終點 ID4 -> FINAL
            if self.seg >= len(self.route) - 2 and END_ID in info["ids"]:
                self.goto("FINAL", f"最後兩段內看到 ID{END_ID}")
                return 0, 0, 0, 0, vis, mask, info

            lat, npx = lateral_error(mask, d)
            info["lat"], info["line_px"] = lat, npx
            lat_cmd = 0.0 if abs(lat) <= LAT_DEADBAND else clamp(LAT_KP * lat, LAT_MAX)
            n = np.array([d[1], -d[0]])                         # 左手邊
            v = d * LINE_SPEED + n * lat_cmd                    # 畫面座標速度向量
            lr, ud = int(round(v[0])), int(round(-v[1]))        # 畫面下 = 負 ud

            if self.wall_yaw is not None and yaw_now is not None:
                err = (self.wall_yaw - yaw_now + 180) % 360 - 180
                yw = clamp(-err * YAW_KP, 20)
                info["yaw_err"] = err

            # 探針：前方（沿目前方向）與下一段方向
            p_cur, box_c = probe(mask, ctr, d)
            info["p_cur"] = p_cur
            boxes = [(box_c, p_cur)]
            if not last:
                nd = unit(self.route[self.seg + 1][1])
                p_next, box_n = probe(mask, ctr, nd, frac=PROBE_FRAC * 0.8)
                info["p_next"] = p_next
                boxes.append((box_n, p_next))
                cond = p_cur <= PROBE_OFF and p_next >= PROBE_ON
                if seg_t >= SEG_MIN_TIME and cond:
                    self.turn_cnt += 1
                    if self.turn_cnt >= TURN_CONFIRM:
                        self.next_segment("轉角探針", info)
                else:
                    if self.turn_cnt:
                        log.debug("轉角條件中斷 cnt=%d seg_t=%.1f cur=%.2f next=%.2f", self.turn_cnt, seg_t, p_cur, p_next)
                    self.turn_cnt = 0
                if seg_t >= SEG_MIN_TIME and npx < 150:
                    self.lost_cnt += 1
                    if self.lost_cnt >= LOST_FRAMES:
                        log.warning("整段看不到線 %d 幀，強制進下一段", self.lost_cnt)
                        self.next_segment("全空補轉(可能衝過頭)", info)
                else:
                    self.lost_cnt = 0
                if seg_t > SEG_MAX_TIME:
                    log.warning("段 %s 超過 %.0fs 仍未轉角，強制進下一段", name, SEG_MAX_TIME)
                    self.next_segment("段落逾時", info)
            for (cx, cy, x1, y1, x2, y2), p in boxes:
                col = (0, 255, 0) if p >= PROBE_ON else ((0, 0, 255) if p <= PROBE_OFF else (0, 200, 255))
                cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            tip = (int(ctr[0] + d[0] * 80), int(ctr[1] + d[1] * 80))
            cv2.arrowedLine(vis, (int(ctr[0]), int(ctr[1])), tip, (0, 255, 0), 3)
            info["note"] = (f"seg {self.seg}/{len(self.route)-1} {name} ang={ang} t={seg_t:.1f}s lat={lat:+.0f}px "
                            f"px={npx} cur={p_cur:.2f} next={info['p_next']:.2f} turn={self.turn_cnt}")
        return lr, fb, ud, yw, vis, mask, info


_ARU = None


def make_aruco_cached():
    global _ARU
    if _ARU is None:
        _ARU = make_aruco()
    return _ARU


def right_panel(vis, mask, pilot, rc, info, flying, tele):
    """右側：處理後畫面（原圖疊加遮罩、探針、HUD）"""
    out = vis.copy()
    ov = np.zeros_like(out)
    ov[mask > 0] = (0, 0, 255)
    out = cv2.addWeighted(out, 0.65, ov, 0.9, 0)
    lines = [
        f"{'FLY' if flying else 'IDLE'} {pilot.state} seg={pilot.seg}:{pilot.route[pilot.seg][0]}",
        f"RC lr{rc[0]:+d} fb{rc[1]:+d} ud{rc[2]:+d} yaw{rc[3]:+d}",
        f"H{tele['h']} yaw{tele['yaw']} bat{tele['bat']}% t={tele['t']:.1f}s",
        info.get("note", "")[:90],
    ]
    for i, s in enumerate(lines):
        cv2.putText(out, s, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv2.putText(out, s, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    return out


# ==========================================================
# 主程式
# ==========================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="flight", help="實驗名稱（資料夾後綴）")
    ap.add_argument("--route", default="gingerbread", choices=list(ROUTES))
    ap.add_argument("--source", default="tello", help="tello 或影片路徑（離線測試，不送指令）")
    ap.add_argument("--headless", action="store_true", help="不開視窗（離線測試用）")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    fs = cv2.FileStorage(os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration_result.xml"),
                         cv2.FILE_STORAGE_READ)
    K, dist = fs.getNode("intrinsic").mat(), fs.getNode("distortion").mat()
    fs.release()

    run = Run(args.name)
    log.info("啟動 lab11 | name=%s route=%s source=%s", args.name, args.route, args.source)
    summary = dict(name=args.name, route=args.route, source=args.source, result="unknown")

    drone, cap = None, None
    if args.source == "tello":
        from djitellopy import Tello
        logging.getLogger("djitellopy").setLevel(logging.WARNING)
        drone = Tello()
        drone.connect()
        log.info("Tello 已連線 battery=%s%% temp=%s°C", drone.get_battery(), drone.get_temperature())
        drone.streamon()
        time.sleep(2)
        reader = drone.get_frame_read()
    else:
        cap = cv2.VideoCapture(args.source)

    pilot = Pilot(args.route, K, dist)
    flying = False
    busy = [False]

    def safe(f, default=0):
        try:
            return f()
        except Exception:
            return default

    def takeoff():
        if busy[0] or flying_ref[0]:
            return
        busy[0] = True
        try:
            log.info("CMD takeoff")
            drone.takeoff()
            flying_ref[0] = True
            log.info("起飛完成 H=%scm yaw=%s°", safe(drone.get_height), safe(drone.get_yaw))
        except Exception as e:
            log.error("takeoff 失敗: %s", e)
        busy[0] = False

    def land():
        if busy[0]:
            return
        busy[0] = True
        try:
            drone.send_rc_control(0, 0, 0, 0)
            time.sleep(0.2)
            log.info("CMD land")
            drone.land()
            flying_ref[0] = False
            log.info("降落完成")
        except Exception as e:
            log.error("land 失敗: %s", e)
        busy[0] = False

    flying_ref = [False]
    manual_until, manual_rc = 0.0, (0, 0, 0, 0)
    n = 0
    try:
        while True:
            if drone:
                fr = reader.frame
                if fr is None:
                    time.sleep(0.01)
                    continue
                bgr = cv2.cvtColor(fr, cv2.COLOR_RGB2BGR)
            else:
                ok, bgr = cap.read()
                if not ok:
                    log.info("影片結束")
                    break
            n += 1
            if not drone:
                _SIM_T[0] = n / 30.0
            if args.max_frames and n > args.max_frames:
                break
            flying = flying_ref[0]
            yaw_now = safe(drone.get_yaw) if drone else 0
            tele = dict(h=safe(drone.get_height) if drone else 0, yaw=yaw_now,
                        bat=safe(drone.get_battery) if drone else 0, t=run.t())

            raw = bgr.copy()
            lr, fb, ud, yw, vis, mask, info = pilot.step(bgr, yaw_now, flying)
            if not flying:
                lr = fb = ud = yw = 0
            if time.time() < manual_until:
                lr, fb, ud, yw = manual_rc
            if info.get("land") and drone:
                threading.Thread(target=land, daemon=True).start()
                summary["result"] = "landed_at_end"
            if drone and flying and not busy[0]:
                try:
                    drone.send_rc_control(lr, fb, ud, yw)
                except Exception as e:
                    log.error("send_rc_control 失敗: %s", e)

            right = right_panel(vis, mask, pilot, (lr, fb, ud, yw), info, flying, tele)
            run.write_frame(raw, right)
            run.row(dict(t=round(run.t(), 3), state=pilot.state, seg=pilot.seg,
                         seg_name=pilot.route[pilot.seg][0], flying=int(flying),
                         lr=lr, fb=fb, ud=ud, yaw_rc=yw, lat_px=round(info["lat"], 1),
                         line_px=info["line_px"], mask_px=info["npx"], p_cur=round(info["p_cur"], 3),
                         p_next=round(info["p_next"], 3), turn_cnt=pilot.turn_cnt, lost_cnt=pilot.lost_cnt,
                         yaw_err=info.get("yaw_err", ""), ids=" ".join(map(str, info["ids"])),
                         height=tele["h"], yaw=yaw_now, battery=tele["bat"], note=info["note"]))
            if n % 15 == 0:
                log.debug("[%s|%s] %s | RC(%+d,%+d,%+d,%+d) H=%s yaw=%s", "FLY" if flying else "IDL",
                          pilot.state, info["note"], lr, fb, ud, yw, tele["h"], yaw_now)

            if not args.headless:
                cv2.imshow("lab11  RGB | processed", np.hstack([cv2.resize(raw, (480, 360)), cv2.resize(right, (480, 360))]))
                k = cv2.waitKey(1) & 0xFF
            else:
                k = 255
            if k != 255:
                if k in (27, ord("q")):
                    if drone and flying:
                        threading.Thread(target=land, daemon=True).start()
                        time.sleep(1.5)
                    summary["result"] = summary["result"] if summary["result"] != "unknown" else "user_quit"
                    break
                elif k == ord("1") and drone:
                    threading.Thread(target=takeoff, daemon=True).start()
                elif k == ord("2") and drone:
                    summary["result"] = "manual_land"
                    threading.Thread(target=land, daemon=True).start()
                elif k == ord("3"):
                    manual_until, manual_rc = time.time() + 0.5, (0, 0, 0, 0)
                    log.warning("手動急停懸停")
                elif k == ord("n"):
                    log.warning("手動跳下一段")
                    pilot.next_segment("手動", info)
                elif k == ord("r"):
                    log.warning("手動重置 SEARCH")
                    pilot.reset()
                elif k in map(ord, "wsadxzcv"):
                    m = {"w": (0, 40, 0, 0), "s": (0, -40, 0, 0), "a": (-40, 0, 0, 0), "d": (40, 0, 0, 0),
                         "x": (0, 0, 40, 0), "z": (0, 0, -40, 0), "c": (0, 0, 0, 40), "v": (0, 0, 0, -40)}[chr(k)]
                    manual_until, manual_rc = time.time() + 0.35, m
                    log.warning("手動指令 %s -> RC%s（會蓋過自動控制）", chr(k), m)
            if pilot.state == "DONE" and not drone:
                summary["result"] = "reached_end_(offline)"
                break
    except KeyboardInterrupt:
        log.warning("Ctrl+C")
        summary["result"] = "interrupted"
    except Exception:
        log.exception("主迴圈例外")
        summary["result"] = "exception"
    finally:
        if drone:
            try:
                drone.send_rc_control(0, 0, 0, 0)
                if flying_ref[0]:
                    log.warning("結束時仍在空中，緊急降落")
                    drone.land()
                drone.streamoff()
                drone.end()
            except Exception as e:
                log.error("收尾失敗: %s", e)
        if cap:
            cap.release()
        summary["final_state"] = pilot.state
        summary["segments"] = pilot.seg_log
        summary["last_seg"] = pilot.seg
        run.close(summary)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
