"""期末賽道主程式。

    python final/main.py --name 練習名稱            實際飛行
    python final/main.py --dry-run                  只開鏡頭，不送任何飛行指令 (拿著無人機測)
    python final/main.py --sim                      沒有無人機，在模擬賽道上飛
    python final/main.py --start S2_TRACK --doll1 snorlax     從指定狀態開始

按鍵 (要先點一下影像視窗)：
    1 起飛      2 降落      3 急停懸停      g 開始/恢復自動      ESC 降落並結束
    w/s 前後    a/d 左右    x/z 上下        c/v 右轉/左轉        (按下任何一個就立即接管)
    7 第一段起點   8 對齊 Marker 1   9 對齊 Marker 2   0 對齊 Marker 3   (跳關後懸停，按 g 開始)
    n/b 下一個/上一個狀態 (追線中則是切換線段)      r 回到起點狀態
    o/p 手動指定娃娃：卡比獸/薑餅人 (第二段前指定路線，之後指定降落側)
    f 校正人臉測距 (懸停在藍實線上方、離人臉1 剛好 150cm 時按)
    [ ] 調整黑線門檻      k 存一張影格      5 高度/航向      6 電量/溫度
"""
import argparse
import sys
import time
import traceback
from collections import deque

import cv2
import numpy as np

import config as cfg
import mission as ms
from recorder import Recorder
from vision import DollDetector, FaceDetector, MarkerDetector, load_calibration
from wall_line import draw_overlay

WINDOW = "final"
MANUAL = {"w": (0, 40, 0, 0), "s": (0, -40, 0, 0), "a": (-40, 0, 0, 0), "d": (40, 0, 0, 0),
          "x": (0, 0, 45, 0), "z": (0, 0, -45, 0), "c": (0, 0, 0, 45), "v": (0, 0, 0, -45)}
MANUAL_HOLD = 0.25              # 放開按鍵後多久停止 (按住時系統會自動重複送出按鍵)
JUMPS = {"7": "S1_SEARCH_FACE", "8": "S1_ALIGN_M1", "9": "S2_ALIGN_M2", "0": "S4_ALIGN_M3"}
GREEN, YELLOW, RED, WHITE, CYAN = (90, 230, 90), (60, 220, 255), (80, 80, 255), (235, 235, 235), (255, 220, 80)


class App:
    def __init__(self, args, link):
        self.args, self.link = args, link
        self.k, self.dist = load_calibration()
        if args.sim:
            self.dist = np.zeros((1, 5))            # 模擬畫面沒有鏡頭畸變
        self.rec = Recorder(args.name, link.now, args.results)
        print(f"[MAIN] 模式 {'模擬' if args.sim else 'DRY-RUN' if args.dry_run else '實飛'} | OpenCV {cv2.__version__}")
        params = {k: v for k, v in vars(cfg).items() if k.isupper() and k not in ("HERE", "ASSETS")}
        print(f"[CONFIG] {params}")                 # 之後看紀錄時才知道這次用的參數
        self.find_markers = MarkerDetector(self.k, self.dist)
        self.find_faces = FaceDetector(self.k)
        self.find_dolls = DollDetector()
        if not args.sim:
            self.find_dolls.start()
        self.m = ms.Mission(args.dry_run, args.doll1, args.doll2)
        self.m.focal = float(self.k[0, 0])
        self.m.t = self.m.t_enter = link.now()
        if args.start:
            self.m.jump(args.start)
        self.manual_rc, self.manual_until = (0, 0, 0, 0), -1.0
        self.frames, self.times = 0, deque(maxlen=20)
        self.faces, self.dolls, self.doll_t = [], [], -1e9
        self.last_frame_t, self.stale = link.now(), False
        self.last_print, self.raw, self.view, self.info = -1e9, None, None, []
        self.was_flying, self.running = False, True
        self.state_dict = {}

    # ---------------------------------------------------------------- 一幀
    def process(self, frame):
        t = self.link.now()
        m = self.m
        self.frames += 1
        self.times.append(t)
        self.last_frame_t = t
        if self.stale:
            self.stale = False
            print("[VIDEO] 影像恢復")
        self.raw = frame
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flying = self.link.flying
        self.state_dict = self.link.state()
        obs = ms.Obs(t, frame, gray, self.find_markers(gray), self.state_dict, flying, self.link.busy, self.link.result)
        m.sense(obs)
        if flying and not self.was_flying:
            m.event("takeoff", f"已起飛 高度 {m.z:.0f}cm")
        if self.was_flying and not flying:
            m.landed()
            m.event("landed", "已降落")
        self.was_flying = flying

        self.faces = self.find_faces(gray) if m.state in ms.FACE_STATES else []
        if m.state in ms.FACE_STATES:
            m.on_faces(self.faces)
        context = m.doll_context()
        if context is not None:
            self.find_dolls.submit(frame, context)
        done = self.find_dolls.poll()
        if done is not None:
            dolls, ctx = done
            good = m.on_dolls(dolls, ctx)
            self.dolls, self.doll_t = [(d, d in good) for d in dolls], t

        act = m.step(obs)
        rc = self.execute(act, t)
        self.view = self.render(obs)
        self.info = self.describe(obs, rc)
        self.record(obs, rc, t)

    def execute(self, act, t):
        m, link = self.m, self.link
        if act.land:
            link.land()
        elif act.stop:
            link.stop()
        elif act.move:
            link.rc(0, 0, 0, 0)
            link.move(*act.move)
        rc = act.rc
        if m.mode != "AUTO":
            rc = self.manual_rc if t < self.manual_until else (0, 0, 0, 0)
        link.rc(*rc)
        return rc

    # ---------------------------------------------------------------- 紀錄與畫面
    def fps(self):
        return (len(self.times) - 1) / max(1e-6, self.times[-1] - self.times[0]) if len(self.times) > 1 else 0.0

    def record(self, obs, rc, t):
        m, s = self.m, obs.state
        f = m.face.confirmed(t) if m.state in ms.FACE_STATES else None
        doll = max((d for d, _ in self.dolls), key=lambda d: d.conf, default=None) if t - self.doll_t < 0.5 else None
        tm = m.target
        row = dict(t=self.rec.t(), frame=self.frames, mode=m.mode, state=m.state, state_t=m.age, fps=self.fps(),
                   marker_ids=" ".join(str(x.id) for x in obs.markers),
                   face=int(f is not None), doll_votes=str(getattr(m, "votes", "")),
                   err_x=float(m.err[0]), err_y=float(m.err[1]), lr=rc[0], fb=rc[1], ud=rc[2], yaw=rc[3],
                   busy=int(obs.busy), z=float(m.z), over_obstacle=int(m.alt.over), imu_yaw=m.imu,
                   route=m.doll1 or "", side=ms.SIDE_OF.get(m.doll2, ""), thresh=m.thresh, status=m.status,
                   **{k: s.get(k) for k in ("h", "tof", "pitch", "roll", "vgx", "vgy", "vgz", "baro", "bat")})
        if m.heading is not None:
            row["heading"] = float(m.heading)
        if tm is not None:
            row.update(target_id=tm.id, lat=tm.lat, fwd=tm.fwd, above=tm.above, marker_yaw=tm.yaw)
        if f is not None:
            row.update(face_conf=f.conf, face_dist=f.dist)
        if doll is not None:
            row.update(doll=doll.kind, doll_conf=doll.conf)
        if m.state == "S2_TRACK" and m.line is not None:
            row["leg"] = m.line.leg + 1
        if m.wall is not None and m.state.startswith("S3"):
            row["wall_est"] = float(m.wall)
        self.rec.add(row, self.raw, self.view, self.info)

        for tag, text, bad in m.events:
            print(f"[{'!!' if bad else 'EVENT'}] {text} | z {m.z:.0f} h {s['h']} tof {s['tof']} yaw {m.imu:.0f} "
                  f"ids {[x.id for x in obs.markers]}")
            self.rec.snapshot(("ERR_" if bad else "") + tag, self.raw, self.view, self.info, 0.4)
        m.events.clear()
        if t - self.last_print > 0.5 and (obs.flying or m.mode == "AUTO"):
            self.last_print = t
            ids = {x.id: (round(x.lat), round(x.fwd), round(x.above)) for x in obs.markers}
            print(f"[{m.mode}|{m.state}] {m.status} | RC {rc}{' BUSY' if obs.busy else ''} | z {m.z:.0f} h {s['h']} "
                  f"tof {s['tof']}{' OVER' if m.alt.over else ''} yaw {m.imu:.0f} | M(lat,fwd,above) {ids} | {self.fps():.0f}fps")
        if obs.flying and m.mode == "AUTO":         # 固定間隔留影格，方便逐段回顧
            self.rec.snapshot("auto", self.raw, self.view, self.info, 3.0)

    def render(self, obs):
        m = self.m
        if m.state == "S2_TRACK" and m.mask is not None and m.cmd is not None and m.mode == "AUTO":
            view = cv2.resize(draw_overlay(m.mask, m.cmd), (cfg.FRAME_W, cfg.FRAME_H), interpolation=cv2.INTER_NEAREST)
        else:
            view = obs.frame.copy()
            cv2.drawMarker(view, (cfg.FRAME_W // 2, cfg.FRAME_H // 2), YELLOW, cv2.MARKER_CROSS, 30, 1)
        for x in obs.markers:
            color = GREEN if m.target is x else CYAN
            cv2.polylines(view, [x.corners.astype(int)], True, color, 3)
            cv2.putText(view, f"ID{x.id} L{x.lat:+.0f} F{x.fwd:.0f} A{x.above:+.0f} Y{x.yaw:+.0f}",
                        (int(x.corners[:, 0].min()), int(x.corners[:, 1].min()) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        for f in self.faces:
            cv2.rectangle(view, (f.x, f.y), (f.x + f.w, f.y + f.h), (255, 120, 255), 2)
            cv2.putText(view, f"face {f.dist:.0f}cm c{f.conf:.1f}", (f.x, f.y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 120, 255), 2)
        if obs.t - self.doll_t < 0.6:
            for d, ok in self.dolls:                # 紅框表示被大小/位置條件過濾掉
                color = (0, 165, 255) if ok else RED
                cv2.rectangle(view, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), color, 2)
                cv2.putText(view, f"{d.kind} {d.conf:.2f}", (int(d.x1), int(d.y1) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        return view

    def describe(self, obs, rc):
        m, s = self.m, obs.state
        color = {"AUTO": GREEN, "HOLD": YELLOW, "MANUAL": RED}[m.mode]
        ascii_only = lambda x: x.encode("ascii", "replace").decode()
        head = "" if m.heading is None else f"/{m.heading:.0f}"
        return [(f"t {self.rec.t():6.1f}s  {m.mode}  {m.state} {m.age:.1f}s  {'FLY' if obs.flying else 'GROUND'}"
                 f"{'  SDK-MOVE' if obs.busy else ''}  {self.fps():.0f}fps  bat {s['bat']}%", color),
                (ascii_only(m.status if m.mode == "AUTO" else f"{m.mode}: {m.reason}")[:130], WHITE),
                (f"RC lr {rc[0]:+d} fb {rc[1]:+d} ud {rc[2]:+d} yaw {rc[3]:+d}   err {m.err[0]:+.0f} {m.err[1]:+.0f}   "
                 f"z {m.z:.0f} h {s['h']} tof {s['tof']}{' OVER' if m.alt.over else ''}   yaw {m.imu:.0f}{head}", WHITE),
                (f"doll1 {m.doll1 or '-'}  doll2 {m.doll2 or '-'}  votes {getattr(m, 'votes', '')}  "
                 f"yolo {self.find_dolls.ms:.0f}ms  thresh {m.thresh}", CYAN)]

    # ---------------------------------------------------------------- 按鍵
    def key(self, code):
        if code in (-1, 255):
            return
        m, link, t = self.m, self.link, self.link.now()
        if code == 27:
            print("[KEY] ESC 降落並結束")
            self.running = False
            return
        ch = chr(code).lower() if 0 <= code < 256 else ""
        if ch in MANUAL:
            if link.busy and link.flying:
                link.stop()                         # 中斷進行中的定距移動
            m.manual()
            self.manual_rc, self.manual_until = MANUAL[ch], t + MANUAL_HOLD
            link.rc(*self.manual_rc)
        elif ch == "3":
            if link.busy and link.flying:
                link.stop()
            self.manual_until = -1.0
            m.hold("按 3 急停", bad=False)
            link.rc(0, 0, 0, 0)
        elif ch == "1":
            if not link.flying and link.state()["bat"] < 15:
                print(f"[KEY] 電量只剩 {link.state()['bat']}%，Tello 可能拒絕起飛")
            link.takeoff()
        elif ch == "2":
            m.hold("按 2 降落", bad=False)
            link.land()
        elif ch == "g":
            if link.flying and not link.busy:
                m.resume()
            else:
                print("[KEY] 還沒起飛或指令執行中，g 無效")
        elif ch in JUMPS:
            m.jump(JUMPS[ch])
        elif ch == "r":
            m.doll1, m.doll2, m.line = self.args.doll1, self.args.doll2, None
            m.jump("S0_READY")
        elif ch in "nb":
            m.jump_step(1 if ch == "n" else -1)
        elif ch in "op":
            m.set_doll("snorlax" if ch == "o" else "gingerbread")
        elif ch in "[]":
            m.thresh = int(np.clip(m.thresh + (3 if ch == "]" else -3), 20, 160))
            print(f"[KEY] 黑線門檻 {m.thresh}")
        elif ch == "f":
            f = m.face.confirmed(t)
            if f is None:
                print("[KEY] 沒有看到人臉，無法校正")
            else:
                cfg.FACE_W = 150.0 * f.w / self.find_faces.f
                m.face.reset()
                print(f"[KEY] 人臉寬度校正為 {cfg.FACE_W:.1f}cm，請寫回 config.py 的 FACE_W")
        elif ch == "k" and self.raw is not None:
            self.rec.snapshot("manual", self.raw, self.view, self.info)
        elif ch == "5":
            print(f"[KEY] z {m.z:.0f} h {self.state_dict.get('h')} tof {self.state_dict.get('tof')} yaw {m.imu:.0f}")
        elif ch == "6":
            s = link.state()
            print(f"[KEY] 電量 {s['bat']}% 溫度 {s['temph']}C")

    # ---------------------------------------------------------------- 主迴圈
    def loop(self):
        if not self.args.headless:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, 1280, 576)
        while self.running:
            frame = self.link.frame()
            if frame is not None:
                self.process(frame)
                if not self.args.headless:
                    cv2.imshow(WINDOW, self.rec.compose(self.raw, self.view, self.info, (640, 480)))
            elif self.link.now() - self.last_frame_t > cfg.FRAME_STALE:
                if not self.stale:
                    self.stale = True
                    print("[!!] 影像中斷，懸停")
                t = self.link.now()
                self.link.rc(*(self.manual_rc if t < self.manual_until else (0, 0, 0, 0)))   # 沒影像時仍可手動
            if self.args.headless:
                if not self.args.sim:
                    time.sleep(0.005)
            else:
                self.key(cv2.waitKey(1 if frame is not None else 5) & 0xFF)
            if self.args.sim and self.link.finished(self):
                break

    def close(self):
        self.link.close()
        self.find_dolls.close()
        self.rec.close()
        cv2.destroyAllWindows()


def parse(argv=None):
    p = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    p.add_argument("--name", default="", help="這次實驗的名稱，用在 results/ 的資料夾 (英數字)")
    p.add_argument("--dry-run", action="store_true", help="只開鏡頭，不送任何飛行指令")
    p.add_argument("--sim", action="store_true", help="在模擬賽道上飛")
    p.add_argument("--start", choices=ms.STATES, help="起飛後從哪個狀態開始")
    p.add_argument("--doll1", choices=ms.SIDE_OF, help="指定第一隻娃娃，不用辨識")
    p.add_argument("--doll2", choices=ms.SIDE_OF, help="指定第二隻娃娃，不用辨識")
    p.add_argument("--results", default=cfg.RESULTS_DIR, help="紀錄的上層資料夾")
    p.add_argument("--headless", action="store_true", help="不開視窗 (只適合搭配 --sim)")
    p.add_argument("--seed", type=int, default=0, help="--sim 的隨機種子，會改變賽道擺設與飛行特性")
    args = p.parse_args(argv)
    if args.headless and not args.sim:
        p.error("--headless 沒有按鍵可以接管，只能搭配 --sim")
    args.name = args.name or ("sim" if args.sim else "dry_run" if args.dry_run else "flight")
    return args


def main(argv=None):
    args = parse(argv)
    if args.sim:
        from sim import SimDrone
        if args.headless:
            cv2.setNumThreads(1)                    # 方便同時跑多組模擬
        link = SimDrone(args)
    else:
        from drone_link import RealDrone
        link = RealDrone(args.dry_run)
    app = App(args, link)
    try:
        app.loop()
    except KeyboardInterrupt:
        print("[MAIN] Ctrl+C，降落並結束")
    except Exception:
        print("[!!] 程式錯誤，降落並結束\n" + traceback.format_exc())    # 先記錄，再由 finally 降落
    finally:
        app.close()
    return app


if __name__ == "__main__":
    main()
