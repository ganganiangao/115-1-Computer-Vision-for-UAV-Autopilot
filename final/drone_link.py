"""與無人機溝通的唯一出口。實機、--dry-run、--sim 都提供同一組介面。

    now() / frame() / state()
    takeoff() / land() / rc(lr, fb, ud, yaw) / move(方向, 公分) / stop()
    busy      正在執行起飛、降落或定距移動 (這時不可送 rc)
    flying    在空中
    result    上一個定距移動的結果: None / "ok" / 其他字串表示失敗
"""
import logging
import threading
import time

import cv2

import config as cfg


class RealDrone:
    def __init__(self, dry_run=False):
        from djitellopy import Tello
        logging.getLogger("djitellopy").setLevel(logging.ERROR)
        self.dry = dry_run
        self.busy, self.flying, self.result, self.task = False, False, None, ""
        self._lock = threading.Lock()
        self._last_rc = 0.0
        self.t = Tello()
        self.t.connect()
        print(f"[DRONE] 已連線，電量 {self.t.get_battery()}%")
        self.t.streamon()
        self.reader = self.t.get_frame_read()
        self._raw = None
        if not self.dry:
            self._command(f"speed {cfg.SPEED_SDK}", 5)

    now = staticmethod(time.monotonic)

    def frame(self):
        """有新影格才回傳 BGR，否則回傳 None。"""
        raw = self.reader.frame
        if raw is None or raw is self._raw or raw.shape[:2] != (cfg.FRAME_H, cfg.FRAME_W):
            return None
        self._raw = raw
        return cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)

    def state(self):
        s = self.t.get_current_state() or {}
        return {k: s.get(k, 0) for k in
                ("h", "tof", "yaw", "pitch", "roll", "bat", "baro", "vgx", "vgy", "vgz", "temph")}

    def _command(self, text, timeout):
        """送出指令並等回應，不重送。djitellopy 內建的重送可能讓「前進」被執行兩次。"""
        with self._lock:
            self.t.get_own_udp_object()["responses"].clear()     # stop 等指令遺留的 ok 不能算數
            return self.t.send_command_with_return(text, timeout=timeout)

    def _background(self, name, work):
        if self.busy:
            print(f"[DRONE] 忽略 {name}：正在執行 {self.task}")
            return False
        self.busy, self.task, self.result = True, name, None

        def run():
            try:
                self.result = str(work()).strip().lower()
            except Exception as e:                   # 通訊錯誤不能讓主迴圈停掉
                self.result = f"exception: {e}"
            finally:
                self.busy = False
            print(f"[DRONE] {name} 結果: {self.result}")
        threading.Thread(target=run, daemon=True).start()
        return True

    def takeoff(self):
        if self.flying:
            return
        if self.dry:
            self.flying = True
            print("[DRY-RUN] 模擬起飛，馬達不會轉")
            return

        def work():
            r = self._command("takeoff", 20)
            # 起飛偶爾不回 ok，用高度判斷是否真的在空中
            self.flying = "ok" in r.lower() or self.state()["h"] >= 20
            return r
        self._background("takeoff", work)

    def land(self):
        if self.dry:
            self.flying = False
            print("[DRY-RUN] 模擬降落")
            return
        if self.task == "land" and self.busy:
            return
        if self.busy:                               # 正在定距移動時也要能降落
            self.t.send_command_without_return("stop")
            for _ in range(20):
                if not self.busy:
                    break
                time.sleep(0.05)
        self.t.send_command_without_return("rc 0 0 0 0")

        def work():
            r = self._command("land", 12)
            if "ok" in r.lower() or self.state()["h"] <= 10:
                self.flying = False
            return r
        if not self._background("land", work):      # 前一個指令卡住，直接送
            self.t.send_command_without_return("land")

    def rc(self, lr, fb, ud, yaw):
        if self.dry or self.busy or not self.flying:
            return
        now = time.monotonic()
        if now - self._last_rc < 0.04:
            return
        self._last_rc = now
        self.t.send_command_without_return(f"rc {lr} {fb} {ud} {yaw}")

    def move(self, direction, cm):
        cm = int(round(max(20, min(500, cm))))
        if self.dry:
            self._background(f"{direction} {cm}", lambda: (time.sleep(cm / cfg.SPEED_SDK), "ok")[1])
            return
        self._background(f"{direction} {cm}",
                         lambda: self._command(f"{direction} {cm}", cm / cfg.SPEED_SDK + 6))

    def stop(self):
        if self.dry:
            return
        self.t.send_command_without_return("stop")

    def close(self):
        if not self.dry and self.flying:
            self.land()
            end = time.monotonic() + 12
            while self.busy and time.monotonic() < end:
                time.sleep(0.1)
        try:
            self.t.streamoff()
        except Exception as e:
            print(f"[DRONE] 關閉影像串流失敗: {e}")
