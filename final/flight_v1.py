"""v1 硬體邊界、快捷鍵與飛行紀錄。地面測試與實飛共用影像及決策流程。"""
import csv
import logging
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import cv2
import numpy as np

if __package__:
    from .vision_v1 import Vision, label
else:
    from vision_v1 import Vision, label

LOG = logging.getLogger("final")
WINDOW = "EAB06 final v1"
ZERO = (0, 0, 0, 0)
MANUAL = {ord(k): rc for k, rc in zip("wsadxzcv", (
    (0, 22, 0, 0), (0, -22, 0, 0), (-22, 0, 0, 0), (22, 0, 0, 0),
    (0, 0, 18, 0), (0, 0, -18, 0), (0, 0, 0, 24), (0, 0, 0, -24)))}


class Record:
    def __init__(self, cfg):
        stamp = datetime.now().strftime("%Y-%m-%d-%H%M")
        name = f"{stamp}_{cfg.name}"
        for i in range(1000):
            self.path = cfg.results / (name if not i else f"{name}_{i:02d}")
            try:
                self.path.mkdir(parents=True)
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError(name)
        (self.path / "frames").mkdir()
        LOG.setLevel(logging.INFO)
        LOG.propagate = False
        for handler in (logging.StreamHandler(), logging.FileHandler(self.path/"flight.log", encoding="utf-8")):
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            LOG.addHandler(handler)
        LOG.info("results=%s options=%s", self.path, vars(cfg))
        self.file = (self.path / "telemetry.csv").open("w", newline="", encoding="utf-8", buffering=1)
        self.csv = csv.writer(self.file)
        self.csv.writerow("t mode state status marker_ids face_cm face_score doll confidence route side "
                          "err_x err_y err_z error_units lr fb ud yaw planned_rc sdk h tof heading battery fps".split())
        self.last_log, self.previous, self.dropped = -1, None, 0
        self.frames = queue.Queue(maxsize=32)
        self.worker = threading.Thread(target=self.write_video, daemon=True)
        self.worker.start()

    def write_video(self):
        writer = cv2.VideoWriter(str(self.path/"record.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 20, (1280, 480))
        if not writer.isOpened():
            LOG.warning("mp4v unavailable, saving key frames only")
        try:
            index = -1
            while True:
                item = self.frames.get()
                if item is None:
                    break
                t, panel, key = item
                if key:
                    cv2.imwrite(str(self.path/"frames"/f"{t:08.2f}_{key}.jpg"), panel)
                if writer.isOpened():
                    end = round(t*20)
                    for _ in range(min(20, end-index)):
                        writer.write(panel)
                    index = end
        except Exception:
            LOG.exception("video recording failed")
        finally:
            writer.release()

    def add(self, t, frame, view, mission, stage, state, mode, cmd, rc, sdk, fps):
        status = cmd.status if cmd else mode
        planned = cmd.rc if cmd else ZERO
        error = cmd.error if cmd else (None, None, None)
        face = view.face
        self.csv.writerow([round(t, 3), mode, stage, status, ",".join(map(str, view.ids)),
                           face.z if face else "", face.score if face else "", view.doll, view.confidence,
                           mission.route, mission.side, *error, "px,px,cm" if stage == "LINE" else "cm",
                           *rc, planned, sdk, state.h, state.tof, state.yaw, state.battery, round(fps, 1)])
        signature = (mode, stage, view.ids, bool(face), view.doll)
        key = stage if self.previous != signature else ""
        self.previous = signature
        if key or t-self.last_log >= .5:
            self.last_log = t
            LOG.info("%.2f %s %s %s ids=%s face=%s doll=%s:%.2f h=%s tof=%s heading=%s "
                     "battery=%s rc=%s plan=%s sdk=%s %.1f FPS", t, mode, stage, status, view.ids,
                     round(face.z, 1) if face else "-", view.doll, view.confidence, state.h, state.tof,
                     state.yaw, state.battery, rc, planned, sdk, fps)
        panel = np.hstack([cv2.resize(img, (640, 480)) for img in (frame, view.hud)])
        for i, text in enumerate((f"{t:.1f}s {mode}  {stage}  {fps:.1f} FPS  bat={state.battery}%",
                                  status, f"h={state.h:.0f} tof={state.tof:.0f} yaw={state.yaw:.0f}   "
                                  f"RC={planned if mode == 'DRY' else rc} {sdk}",
                                  f"route={mission.route}  side={mission.side}  ids={view.ids}")):
            label(panel, text, (648, 23+i*24))
        label(panel, "1 takeoff | 3 hold | g auto | 2/ESC land | dry: b/n/r", (648, 468))
        try:
            self.frames.put_nowait((t, panel, key))
        except queue.Full:
            self.dropped += 1
        return panel

    def close(self):
        while self.worker.is_alive():
            try:
                self.frames.put(None, timeout=.2)
                break
            except queue.Full:
                continue
        self.worker.join()
        self.file.close()
        LOG.info("record closed, dropped=%s", self.dropped)
        for handler in list(LOG.handlers):
            LOG.removeHandler(handler)
            handler.close()


class Link:
    """SDK 位移交給單一工作執行緒。只有明確啟用實飛時才允許呼叫動作 API。"""
    def __init__(self, cfg):
        self.live = cfg.fly
        self.drone = self.cap = self.reader = self.previous = None
        self.airborne = self.armed = self.aborted = False
        self.pending = None
        self.action = ""
        self.packet = None
        self.packet_time = self.frame_time = 0
        self.executor = ThreadPoolExecutor(max_workers=1)

    def open(self, source):
        if source is not None:
            self.cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
            if not self.cap.isOpened():
                raise OSError(f"Cannot open {source}")
            return
        from djitellopy import Tello
        self.drone = Tello(retry_count=1)  # 不重送結果不明的位移
        self.drone.connect()
        self.drone.streamon()
        self.reader = self.drone.get_frame_read()
        LOG.info("Tello connected, battery=%s%%", self.drone.get_battery())

    def read(self):
        if self.cap is not None:
            ok, frame = self.cap.read()
            return frame if ok else None
        frame = self.reader.frame
        # djitellopy 初始值是一張 400x300 全黑圖。
        if frame is None or frame is self.previous or frame.shape[:2] == (300, 400):
            return None
        self.previous = frame
        self.frame_time = time.monotonic()
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    def telemetry(self, State):
        packet = self.drone.get_current_state()
        if self.packet is not packet:
            self.packet, self.packet_time = packet, time.monotonic()
        if not all(isinstance(packet.get(k), (float, int)) for k in ("h", "tof", "yaw", "bat")):
            return None
        return State(packet["h"], packet["tof"], packet["yaw"], packet["bat"])

    def start(self, action, cm=0):
        if not self.live or self.pending or self.aborted:
            raise RuntimeError("SDK move blocked")
        if action == "takeoff":
            if self.armed:
                raise RuntimeError("already armed")
            self.armed = True
            fn, args = self.drone.takeoff, ()
        else:
            if not self.airborne:
                raise RuntimeError("not airborne")
            fn, args = {"forward": self.drone.move_forward, "down": self.drone.move_down}[action], (cm,)
        self.action = f"{action} {cm}" if cm else action
        LOG.info("SDK %s", self.action)
        self.pending = self.executor.submit(fn, *args)

    def poll(self):
        if self.pending is None or not self.pending.done():
            return ""
        action, future = self.action, self.pending
        self.action, self.pending = "", None
        future.result()
        if action == "takeoff":
            self.airborne = True
        LOG.info("SDK acknowledged %s", action)
        return "" if self.aborted else action

    def send(self, rc):
        if self.live and self.airborne and not self.pending:
            self.drone.send_rc_control(*rc)
            return rc
        return ZERO

    def brake(self):
        if self.live and self.pending and not self.aborted:
            self.aborted = True
            LOG.warning("Interrupting %s. Auto disabled, land with 2.", self.action)
            self.drone.send_command_without_return("stop")
        self.send(ZERO)

    def close(self):
        try:
            if self.live and self.armed:
                try:
                    self.brake()
                finally:
                    LOG.info("SDK land")
                    if self.pending:
                        # stop / 位移的回覆可能尚在途中，不能讓兩個阻塞指令搶同一個 ACK。
                        self.drone.send_command_without_return("land")
                        LOG.warning("land requested during SDK move, verify touchdown")
                    else:
                        self.drone.land()
                        self.airborne = self.armed = False
                        LOG.info("land confirmed")
        finally:
            self.executor.shutdown(wait=True)
            if self.cap is not None:
                self.cap.release()
            if self.drone is not None:
                self.drone.end()


def simulated_state(stage, cfg, State):
    h = {"FACE1": 140, "LIFT": 140, "OVER": 200, "TO_ID1": 200, "ID2": 115, "BACK": 115,
         "FACE2": 115, "TURN": 80, "ID3": 85, "DROP": 85, "UNDER": 60, "DOLL2": 60,
         "RISE4": 60, "FIND4": cfg.id4_height, "ID4": cfg.id4_height}.get(stage, 90)
    return State(h, h, 0)


def session(cfg, mission, State, vision, link, record, stages):
    sim = simulated_state(mission.stage, cfg, State)
    start = last = time.monotonic()
    clock = fps = manual_until = 0
    manual = ZERO
    hold = False
    shown = False
    while True:
        now = time.monotonic()
        key = -1 if cfg.headless else cv2.waitKey(1) & 255
        if key in (27, ord("q"), ord("2")):
            break
        if shown and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (ord("3"), ord(" ")) or key in MANUAL:
            hold = True
            link.brake()
            manual, manual_until = MANUAL.get(key, ZERO), now+.18
            mission.reset_controls()
        elif key == ord("g") and not link.aborted and not link.pending:
            hold = False
            mission.reset_controls()
        elif cfg.dry_run and key in (ord("n"), ord("b"), ord("r")):
            pos = stages.index(mission.stage) + (1 if key == ord("n") else -1)
            stage = cfg.start_state if key == ord("r") else stages[max(0, min(len(stages)-2, pos))]
            if key == ord("r"):
                mission = type(mission)(cfg)
                clock = 0
            else:
                mission.jump(stage, clock)
            sim = simulated_state(stage, cfg, State)
            vision.last_stage = None
            hold = False

        state = link.telemetry(State) if cfg.fly else sim
        if cfg.fly and (not state or now-link.packet_time > .8 or now-link.frame_time > .8):
            if link.armed:
                link.brake()
                raise RuntimeError("stale video or telemetry")
            key = -1
        if cfg.fly and key == ord("1") and not link.armed and shown:
            if state.battery < 25:
                LOG.warning("battery too low for takeoff")
            else:
                link.start("takeoff")
        done = link.poll()
        if done and done != "takeoff":
            mission.moved(clock)
        if link.airborne and state.battery <= 12:
            LOG.warning("Low battery, landing")
            break
        frame = link.read()
        if frame is None or state is None:
            if link.cap is not None:
                break
            if now-max(start, link.frame_time) > 8:
                raise RuntimeError("no camera frames")
            if hold:
                link.send(manual if now < manual_until else ZERO)
            time.sleep(.005)
            continue
        dt = max(.001, now-last)
        if last != start:
            fps = .9*fps + .1/dt if fps else 1/dt
        last = now
        stage = mission.stage
        view = vision.read(frame, stage)
        if cfg.fly and link.airborne and time.monotonic()-link.frame_time > .5:
            link.brake()
            hold = True
            LOG.warning("Slow frame, locked hover")
        cmd, rc = None, ZERO
        sdk = link.action
        if hold:
            mode = "HOLD"
            rc = link.send(manual if time.monotonic() < manual_until else ZERO)
        elif link.pending:
            mode = "SDK"
        elif cfg.fly and not link.airborne:
            mode = "READY"
        else:
            mode = "DRY" if cfg.dry_run else "AUTO"
            clock += min(dt, .5)
            cmd = mission.tick(state, view, clock)
            if cmd.stop:
                hold = True
                mode = "HOLD"
                link.brake()
                LOG.warning("%s, hover locked", cmd.status)
            elif cmd.move:
                action, cm = cmd.move
                sdk = f"{action} {cm}"
                if cfg.fly:
                    link.start(action, cm)
                else:
                    if action == "down":
                        sim.h -= cm
                        sim.tof -= cm
                    mission.moved(clock)
            elif cfg.fly:
                rc = link.send(cmd.rc)
            else:
                # 地上測試的高度、偏航為模擬值。從不把預計 RC 寫入實際送出欄。
                sim.h += cmd.rc[2]*min(dt, .2)
                sim.tof = sim.h
                sim.yaw = (sim.yaw+cmd.rc[3]*min(dt, .2)+180) % 360-180
        panel = record.add(now-start, frame, view, mission, stage, state, mode, cmd, rc, sdk, fps)
        if not cfg.headless:
            cv2.imshow(WINDOW, panel)
            shown = True
        if not hold and mission.stage == "LAND":
            LOG.info("Landing target reached: %s", mission.side)
            record.add(time.monotonic()-start, frame, view, mission, "LAND", state,
                       "DRY" if cfg.dry_run else "AUTO", None, ZERO, "land", fps)
            break


def run(cfg, Mission, State, stages):
    record = Record(cfg)
    link = Link(cfg)
    try:
        vision = Vision(cfg)
        if cfg.fly:
            vision.load_dolls()  # 起飛前驗證權重，推論只在 DOLL1 / DOLL2
        link.open(cfg.source)
        LOG.info("Board forward distances: over=%dcm, under=%dcm. Check actual clearance before key 1.",
                 cfg.over_cm, cfg.under_cm)
        session(cfg, Mission(cfg), State, vision, link, record, stages)
    except KeyboardInterrupt:
        LOG.warning("Interrupted")
    except Exception:
        LOG.exception("Flight session stopped")
        raise
    finally:
        try:
            link.close()
        finally:
            record.close()
            if not cfg.headless:
                cv2.destroyAllWindows()
    return 0
