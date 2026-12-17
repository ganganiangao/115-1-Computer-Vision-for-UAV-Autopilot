"""期末賽道的狀態機。只做決策，不直接碰無人機：step(obs) 回傳要執行的動作。

控制權有三種模式：
    AUTO    狀態機控制
    HOLD    原地懸停，等使用者按 g (起飛後、跳關後、逾時後都會進入)
    MANUAL  使用者按了移動鍵；放開後懸停，按 g 才交還自動控制
"""
import math
from dataclasses import dataclass, field

import numpy as np

import config as cfg
from vision import DollVote, FaceTrack, doll_in_hole, doll_under_marker, wrap
from wall_line import WallLineFollower, line_mask

STATES = ["S0_READY",
          "S1_SEARCH_FACE", "S1_CLIMB", "S1_CROSS", "S1_DESCEND", "S1_ALIGN_M1",
          "S2_TRACK", "S2_ALIGN_M2",
          "S3_BACKUP", "S3_DESCEND",
          "S4_TURN", "S4_ALIGN_M3", "S4_DROP", "S4_HOLE", "S4_DOLL", "S4_FIND_M4", "S4_ALIGN_M4", "S4_LAND",
          "DONE"]
FACE_STATES = {"S0_READY", "S1_SEARCH_FACE", "S1_CLIMB", "S3_BACKUP"}
DOLL1_STATES = {"S1_DESCEND", "S1_ALIGN_M1"}
DOLL2_STATES = {"S4_DROP", "S4_HOLE", "S4_DOLL"}
# 下方可能有障礙物的狀態：ToF 與 h 不一致時相信 h，不可重新校正
OVER_OBSTACLE = {"S1_CROSS", "S3_BACKUP", "S4_HOLE", "S4_DOLL", "S4_FIND_M4", "S4_ALIGN_M4", "S4_LAND"}
SIDE_OF = {"snorlax": "left", "gingerbread": "right"}


@dataclass
class Obs:
    t: float
    frame: np.ndarray
    gray: np.ndarray
    markers: list
    state: dict
    flying: bool
    busy: bool
    move_result: str = None


@dataclass
class Action:
    rc: tuple = (0, 0, 0, 0)
    move: tuple = None          # (方向, 公分)
    land: bool = False
    stop: bool = False


class Axis:
    """單軸 PD。誤差在死區外時保證有足以推動 Tello 的最小輸出。"""

    def __init__(self, gain):
        self.kp, self.kd, self.lo, self.hi, self.dead = gain
        self.reset()

    def reset(self):
        self.prev, self.rate = None, 0.0

    def __call__(self, err, t, hi=None, dead=None):
        hi, dead = hi or self.hi, self.dead if dead is None else dead
        if self.prev is not None and 0.0 < t - self.prev[0] < 0.5:
            dt = t - self.prev[0]
            self.rate += dt / (0.2 + dt) * ((err - self.prev[1]) / dt - self.rate)
        else:
            self.rate = 0.0
        self.prev = (t, err)
        if abs(err) <= dead:
            return 0
        u = self.kp * err + self.kd * self.rate
        if u * err > 0 and abs(u) < self.lo:
            u = math.copysign(self.lo, err)
        return int(round(np.clip(u, -hi, hi)))


class Altitude:
    """離地高度。平地上用 ToF；經過桌子、板子時 ToF 會突然變小，改用 h + 偏移量。"""

    def __init__(self):
        self.z, self.off, self.over, self.t_bad = 0.0, None, False, None

    def update(self, h, tof, t, may_relock):
        ok = 10 < tof < 400
        if self.off is None:
            if ok:
                self.off = tof - h
            self.z = tof if ok else h
            return self.z
        z_h = h + self.off
        if ok and abs(tof - z_h) < 18:
            self.off += 0.1 * (tof - h - self.off)
            self.z, self.over, self.t_bad = float(tof), False, None
            return self.z
        self.z, self.over = float(z_h), ok and tof < z_h
        self.t_bad = self.t_bad if self.t_bad is not None else t
        if may_relock and ok and t - self.t_bad > 1.5:
            self.off, self.t_bad = float(tof - h), None
        return self.z


@dataclass
class HeadingSamples:
    """由 marker 姿態估計「正對牆面」的 IMU 航向；取中位數去除單幀雜訊。"""
    items: list = field(default_factory=list)

    def add(self, deg):
        self.items = (self.items + [deg])[-15:]

    def value(self, need=6):
        if len(self.items) < need:
            return None
        ref = self.items[-1]
        return wrap(ref + float(np.median([wrap(a - ref) for a in self.items])))


class Mission:
    def __init__(self, dry_run=False, doll1=None, doll2=None):
        self.dry = dry_run
        self.mode, self.state, self.reason = "HOLD", "S0_READY", "waiting"
        self.events = []                        # [(標籤, 說明, 是否異常)]，由 main 取走並存影格
        self.alt = Altitude()
        self.face = FaceTrack()
        self.lat, self.fwd, self.up, self.yaw = (Axis(g) for g in
                                                 (cfg.GAIN_LAT, cfg.GAIN_FWD, cfg.GAIN_UP, cfg.GAIN_YAW))
        self.thresh = cfg.BLACK_THRESH
        self.doll1, self.doll2 = doll1, doll2
        self.heading = None
        self.board_dist = None
        self.line = None
        self.wall = None                        # 第三段估計的離牆距離
        self.t, self.status, self.target, self.err = 0.0, "", None, (0.0, 0.0)
        self._enter("S0_READY", 0.0, "init")

    # ================================================================ 狀態切換
    def event(self, tag, text, bad=False):
        self.events.append((tag, text, bad))

    def _enter(self, name, t, why):
        self.state, self.t_enter, self.c = name, t, {}      # c: 只在這個狀態內有效的變數
        for a in (self.lat, self.fwd, self.up, self.yaw):
            a.reset()
        self.head = HeadingSamples()
        if name in ("S1_DESCEND", "S4_DROP", "S0_READY"):
            self.votes = DollVote()
        if name in ("S0_READY", "S3_BACKUP"):
            self.face.reset()
        self.status = ""

    def go(self, name, why=""):
        dt = self.t - self.t_enter
        old = self.state
        self._enter(name, self.t, why)
        self.event(f"to_{name}", f"{old} -> {name} ({dt:.1f}s) {why}")

    def hold(self, why, bad=True):
        if self.mode != "HOLD":
            self.mode, self.reason = "HOLD", why
            self.event("HOLD", f"懸停: {why}  (按 g 繼續)", bad)

    def manual(self):
        if self.mode != "MANUAL":
            self.mode, self.reason = "MANUAL", "manual"
            self.event("MANUAL", f"手動接管 (狀態 {self.state})", True)

    def resume(self):
        """按 g：交還自動控制。"""
        if self.mode == "AUTO":
            return
        self.mode = "AUTO"
        if self.heading is None or self.state in ("S0_READY", "S1_SEARCH_FACE"):
            self.heading = self.imu
        # 定距移動執行到一半被接管時，不可重飛一次全程；視為使用者已手動飛過
        started = self.c.get("moved")
        self.event("AUTO", f"自動控制 (狀態 {self.state}, 航向 {self.heading:.0f})")
        if self.state == "S0_READY":
            self.go("S1_SEARCH_FACE", "start")
        elif started and self.state == "S1_CROSS":
            self.go("S1_DESCEND", "接管後視為已越過板子")
        elif started and self.state == "S4_HOLE":
            self.go("S4_DOLL", "接管後視為已穿過洞")
        else:
            line_leg = self.line.leg if self.state == "S2_TRACK" and self.line else None
            self._enter(self.state, self.t, "resume")
            if line_leg is not None:
                self.line.jump(0, self.t)

    def jump(self, name):
        """跳到指定狀態並懸停，按 g 才開始。航向以按 g 當下為準。"""
        self.mode, self.reason = "HOLD", "jumped"
        self.heading = None
        if name in ("S1_DESCEND", "S1_ALIGN_M1", "S2_TRACK"):
            self.line = None
        self.go(name, "手動跳關")

    def jump_step(self, d):
        if self.state == "S2_TRACK" and self.line is not None:      # 追線中：切換線段
            self.line.jump(d, self.t)
            self.event("leg", f"手動切到第 {self.line.leg + 1} 段 {self.line.legs[self.line.leg][0]}")
            return
        i = STATES.index(self.state) + d
        self.jump(STATES[int(np.clip(i, 0, len(STATES) - 1))])

    def set_doll(self, kind):
        if STATES.index(self.state) <= STATES.index("S2_TRACK"):
            self.doll1, self.line = kind, None
            self.event("doll1", f"手動指定娃娃1 = {kind}")
        else:
            self.doll2 = kind
            self.event("doll2", f"手動指定娃娃2 = {kind}")

    # ================================================================ 小工具
    def see(self, mid):
        ms = [m for m in self.obs.markers if m.id == mid]
        return max(ms, key=lambda m: m.size) if ms else None

    def turn_err(self):
        return wrap(self.heading - self.imu)

    def hold_yaw(self, hi=None):
        return self.yaw(self.turn_err(), self.t, hi=hi)

    def hold_z(self, target, hi=None, dead=None):
        return self.up(target - self.z, self.t, hi=hi, dead=dead)

    def in_heading(self, lat, fwd):
        """相機座標的 (右, 前) 轉成以目標航向為準，機頭還沒轉正時左右修正才不會打架。"""
        a = math.radians(-self.turn_err())
        return lat * math.cos(a) + fwd * math.sin(a), fwd * math.cos(a) - lat * math.sin(a)

    def refine_heading(self, m):
        """用 marker 修正航向基準 (IMU 會漂移)。只採用近距離、夠大的 marker。"""
        if m.yaw_ok and m.fwd < 170:
            self.head.add(wrap(self.imu - m.yaw))
            v = self.head.value()
            if v is not None:
                self.heading = v

    def every(self, key, ok, n):
        """條件連續成立 n 幀；不成立時慢慢扣回，不因單幀漏偵測就歸零。"""
        self.c[key] = min(n, self.c.get(key, 0) + 1) if ok else max(0, self.c.get(key, 0) - 2)
        return self.c[key] >= n

    def since(self, key):
        """這個 key 第一次被呼叫到現在的秒數。"""
        return self.t - self.c.setdefault("t_" + key, self.t)

    @property
    def age(self):
        return self.t - self.t_enter

    # ================================================================ 主要入口
    def sense(self, obs):
        """每幀都執行 (不論是否自動)：更新高度、航向與共用量測。"""
        self.obs, self.t = obs, obs.t
        s = obs.state
        self.imu = float(s["yaw"])
        relock = self.state not in OVER_OBSTACLE or not obs.flying
        self.z = self.alt.update(float(s["h"]), float(s["tof"]), obs.t, relock)
        self.target, self.err = None, (0.0, 0.0)

    def on_faces(self, faces):
        was = self.face.hits
        self.face.update(faces, self.t)
        if was < cfg.FACE_HITS <= self.face.hits:
            f = self.face.face
            self.event("face", f"確認人臉 距離 {f.dist:.0f}cm 左右 {f.lat:+.0f}cm 信心 {f.conf:.1f}")

    def doll_context(self):
        """要不要在這一幀跑 YOLO；需要的話回傳判斷結果時要用的資訊。"""
        if self.state in DOLL1_STATES and self.doll1 is None:
            m = self.see(cfg.ID_WALL_START)
            return ("doll1", m) if m is not None and m.fwd < 230 else None
        if self.state in DOLL2_STATES and self.doll2 is None and self.z < 95:
            return ("doll2", None)
        return None

    def on_dolls(self, dolls, context):
        which, m = context
        good = [d for d in dolls if (doll_under_marker(d, m) if which == "doll1" else doll_in_hole(d))]
        if good and getattr(self, which) is None:
            d = max(good, key=lambda d: d.conf)
            self.votes.add(d.kind, d.conf)
            if which == "doll2":
                self.c["doll_px"] = (d.x2 - d.x1, d.y2 - d.y1)
            kind = self.votes.result()
            if kind:
                setattr(self, which, kind)
                use = f"路線 {kind}" if which == "doll1" else f"降落 {SIDE_OF[kind]} 側"
                self.event(which, f"決定 {which} = {kind} (票數 {self.votes}) -> {use}")
        return good

    def step(self, obs):
        if not obs.flying:
            return Action()
        if self.mode != "AUTO":
            return Action()
        limit = cfg.TIMEOUT.get(self.state)
        if limit and self.age > limit and not obs.busy:
            self.hold(f"{self.state} 逾時 {limit}s | {self.status}")
            return Action()
        act = getattr(self, "do_" + self.state.lower())()
        act = act if isinstance(act, Action) else Action(rc=act or (0, 0, 0, 0))
        lr, fb, ud, yw = act.rc
        tof = obs.state["tof"]
        if self.z > cfg.MAX_HEIGHT:
            ud = min(ud, 0)
        if self.z < cfg.MIN_HEIGHT and not self.dry:
            ud = max(ud, 0)
        if 10 < tof < 22 and self.state not in ("S4_HOLE", "S4_LAND") and not self.dry:
            ud = max(ud, 25)                    # 離下方物體太近，先拉高
        act.rc = tuple(int(v) for v in (lr, fb, ud, yw))
        return act

    def do_s0_ready(self):
        return None

    # ================================================================ 第一段
    def do_s1_search_face(self):
        f = self.face.confirmed(self.t)
        z0 = self.c.setdefault("z0", max(self.z, 60.0))
        if f is None:
            last = self.c.get("last")
            if last and self.t - last[1] > 1.0 and last[0] < 165:
                self.board_dist = last[0]
                self.go("S1_CLIMB", f"靠近後看不到人臉，用最後距離 {last[0]:.0f}cm")
                return None
            fb = 12 if self.age < 3.0 and not last else 0
            self.status = "searching face"
            # 曾經看到又不見：多半是從上緣跑掉，慢慢升高找回來
            ud = 18 if last and self.t - last[1] < 4.0 and self.z < 160 else self.hold_z(self.c.get("z1", z0))
            return 0, fb, ud, self.hold_yaw()
        self.c["last"], self.c["z1"] = (f.dist, self.t), self.z
        self.err = (f.lat, f.dist - cfg.FACE_TRIGGER)
        self.status = f"face {f.dist:.0f}cm lat {f.lat:+.0f}"
        if self.every("ok", 80 < f.dist < cfg.FACE_TRIGGER + 12 and abs(f.lat) < 25, 3):
            self.board_dist = f.dist
            self.go("S1_CLIMB", f"離板子約 {f.dist:.0f}cm")
            return None
        # 鏡頭朝下，靠近時臉會往畫面上緣跑，所以邊前進邊調高度把臉留在畫面中
        return (self.lat(f.lat, self.t, dead=8), self.fwd(f.dist - cfg.FACE_TRIGGER, self.t),
                self.up(f.up, self.t, hi=30, dead=8), self.hold_yaw())

    def do_s1_climb(self):
        self.status = f"climb {self.z:.0f}/{cfg.CROSS_HEIGHT:.0f}"
        if self.every("ok", self.z >= cfg.CROSS_HEIGHT - 5, 4):
            self.go("S1_CROSS", f"高度 {self.z:.0f}cm")
            return None
        return 0, 0, self.hold_z(cfg.CROSS_HEIGHT + 3, dead=2), self.hold_yaw()

    def do_s1_cross(self):
        """用 SDK 定距前進越過板子 A。距離 = 到板子的距離 + 餘裕，並受 Marker 1 測距限制。"""
        m = self.see(cfg.ID_WALL_START)
        if self.alt.over and not self.c.get("dip"):
            self.c["dip"] = self.t
            self.event("board_top", f"ToF {self.obs.state['tof']}cm，正在板子上方")
        if not self.c.get("moved"):
            if self.since("settle") < 0.6 or self.obs.busy:         # 先停穩，SDK 移動才不會被拒絕
                return 0, 0, self.hold_z(cfg.CROSS_HEIGHT), self.hold_yaw()
            base = self.board_dist or cfg.FACE_TRIGGER
            dist = base + cfg.CROSS_MARGIN
            if m is not None:
                dist = max(base + 40, min(dist, m.fwd - cfg.WALL_KEEPOUT))
            self.c["moved"], self.c["dist"] = True, dist
            self.event("cross", f"前進 {dist:.0f}cm 越過板子 (板子約在 {base:.0f}cm)")
            return Action(move=("forward", dist))
        self.status = f"crossing {self.c['dist']:.0f}cm" + (f" M1 {m.fwd:.0f}cm" if m else "")
        if self.obs.busy:
            if m is not None and m.fwd < cfg.WALL_KEEPOUT - 10 and self.every("near", True, 2) and not self.c.get("stopped"):
                self.c["stopped"] = True
                self.event("near_wall", f"離牆 {m.fwd:.0f}cm，提前停止前進", True)
                return Action(stop=True)
            return None
        # 人臉測距只是估計值 (照片臉寬未知)，所以要有證據顯示真的越過板子了才下降：
        # 經過板頂後又飛了夠遠，或看得到原本被板子擋住的 Marker 1
        self.c["m1"] = self.c.get("m1") or m is not None
        beyond = (self.t - self.c["dip"]) * 0.8 * cfg.SPEED_SDK if self.c.get("dip") else 0.0
        if self.obs.move_result == "ok" and not self.c.get("extra") and not self.c["m1"] and beyond < 35:
            if self.since("look") < 0.4:
                return None
            self.c["extra"] = True
            self.event("cross_more", f"沒有越過板子的證據 (過板後約 {beyond:.0f}cm)，再前進 40cm", True)
            return Action(move=("forward", 40))
        return self._after_move("S1_DESCEND", self.c.get("dip") or self.c.get("stopped"))

    def _after_move(self, nxt, evidence):
        """定距移動結束。指令被拒絕就重試一次；沒收到回應但有其他證據時繼續。"""
        r = self.obs.move_result
        if r == "ok" or evidence:
            self.go(nxt, f"移動結果 {r}")
        elif r and r.startswith("error") and not self.c.get("retry"):
            self.event("move_retry", f"移動被拒絕 ({r})，重試一次", True)
            self.c.update(retry=True, moved=False, t_settle=self.t)
        elif r is not None:
            self.hold(f"定距移動失敗: {r}")
        return None

    def do_s1_descend(self):
        """過板後先下降，不往前。太早前進會讓 Marker 1 與娃娃掉出畫面下緣。"""
        m = self.see(cfg.ID_WALL_START)
        if m is None:
            self.status = f"descend {self.z:.0f}, M1 not seen"
            self.c["ok"] = 0
            if self.z > 115 or self.age < 1.0:
                return 0, 0, self.hold_z(107, hi=40), self.hold_yaw()
            # 已降到定位還沒看到：可能離牆太近或偏航，慢慢後退並左右擺頭
            s = self.since("lost")
            return 0, -11 if s < 3.0 else 0, self.hold_z(107), self._sweep(s)
        self.target = m
        lat, fwd = self.in_heading(m.lat, m.fwd)
        dz = cfg.ALIGN_ABOVE - m.above
        self.err = (lat, dz)
        self.status = f"descend above {m.above:+.0f}, M1 {fwd:.0f}cm"
        if self.every("ok", abs(dz) < 18, 2):
            self.go("S1_ALIGN_M1", f"高度 {self.z:.0f}cm, 離牆 {fwd:.0f}cm")
            return None
        back = min(0, self.fwd(fwd - cfg.DESCEND_KEEP, self.t))     # 只准後退
        return self.lat(lat, self.t), back, self.up(dz, self.t, hi=40), self.hold_yaw()

    def _sweep(self, s, amp=25.0, period=5.0):
        want = amp * math.sin(2 * math.pi * s / period)
        return self.yaw(wrap(self.heading + want - self.imu), self.t, hi=28)

    def _align(self, m, dist, above=None, z=None, tol=(6, 9, 8, 4), n=5, hi=None):
        """對齊 marker。高度可用相對 marker 的高度 (above) 或離地高度 (z)。回傳 (rc, 是否完成)。"""
        self.target = m
        self.refine_heading(m)
        lat, fwd = self.in_heading(m.lat, m.fwd)
        dz = above - m.above if z is None else z - self.z
        dy = self.turn_err()
        self.err = (lat, dz)
        # 高度差太多時先調高度，避免靠近後 marker 掉出畫面
        want = dist if abs(dz) < 20 else max(dist, min(fwd, dist + 45))
        rc = self.lat(lat, self.t), self.fwd(fwd - want, self.t, hi=hi), self.up(dz, self.t), self.hold_yaw()
        ok = abs(lat) < tol[0] and abs(fwd - dist) < tol[1] and abs(dz) < tol[2] and abs(dy) < tol[3] \
            and self.head.value() is not None
        done = self.every("aligned", ok, n)
        self.status = f"M{m.id} lat {lat:+.0f} fwd {fwd:.0f}/{dist:.0f} dz {dz:+.0f} yaw {dy:+.0f} ({self.c['aligned']}/{n})"
        return rc, done

    def do_s1_align_m1(self):
        m = self.see(cfg.ID_WALL_START)
        if m is None:
            self.every("aligned", False, 5)
            self.status = "M1 lost"
            if self.c.setdefault("seen", self.t_enter) < self.t - 1.5:
                self.go("S1_DESCEND", "看不到 Marker 1，重新尋找")
                return None
            return 0, -8 if self.t - self.c["seen"] > 0.4 else 0, self.hold_z(105), self.hold_yaw()
        self.c["seen"] = self.t
        # 已對齊卻還沒認出娃娃：退遠一點，讓娃娃完整入鏡
        far = self.doll1 is None and self.c.get("aligned", 0) >= 5 and self.since("no_doll") > 2.0
        if far:
            self.c["far"] = True
        dist = 125.0 if self.c.get("far") and self.doll1 is None else cfg.WALL_DIST
        rc, done = self._align(m, dist, above=cfg.ALIGN_ABOVE)
        if self.doll1 is None:
            self.status += f" | doll? {self.votes}"
            return rc
        if done and abs(self.in_heading(m.lat, m.fwd)[1] - cfg.WALL_DIST) < 12:
            self.line = WallLineFollower(self.doll1, self.focal)
            self.go("S2_TRACK", f"路線 {self.doll1}, 航向 {self.heading:.0f}, 高度 {self.z:.0f}")
            return None
        return rc

    # ================================================================ 第二段
    def do_s2_track(self):
        if self.doll1 is None:
            self.hold("不知道路線，按 o (卡比獸) 或 p (薑餅人) 指定")
            return None
        if self.line is None:
            self.line = WallLineFollower(self.doll1, self.focal)
        ln = self.line
        self.mask = line_mask(self.obs.gray, self.obs.markers, self.thresh)
        start, end = self.see(cfg.ID_WALL_START), self.see(cfg.ID_WALL_END)
        near = next((m for m in (end, start) if m is not None and m.fwd < 200), None)
        cmd = self.cmd = ln.update(self.mask, self.t, near.fwd if near else None)
        for text in ln.log:
            self.event("turn", text)
        ln.log.clear()

        if start is not None and ln.leg == 0:
            ln.calibrate(start.fwd)
        dist = near.fwd if near is not None else cmd.dist
        self.err = (cmd.cross_cm, dist - cfg.WALL_DIST)
        self.status = f"{cmd.status} | cross {cmd.cross_cm:+.1f}cm wall {dist:.0f}cm"
        if cmd.joint_u is not None:
            self.status += f" joint {cmd.joint_u:+.0f}px"

        # Marker 2 只在最後一段才算數；提早看到時不理會
        if end is not None:
            self.target = end
            if self.every("end", cmd.last_leg and abs(end.lat) < 45, 3):
                self.go("S2_ALIGN_M2", f"看到 Marker 2 (左右 {end.lat:+.0f}cm, 離牆 {end.fwd:.0f}cm)")
                return None
        if cmd.lost:
            if self.since("lost") > cfg.LINE_LOST_TIMEOUT:
                self.hold(f"找不到黑線 | {cmd.status}")
                return None
            if self.since("lost") > 0.8 and not self.c.get("told"):
                self.c["told"] = True
                self.event("line_lost", cmd.status, True)
        else:
            self.c["told"] = False
            self.c.pop("t_lost", None)
        fb = self.fwd(dist - cfg.WALL_DIST, self.t, hi=14, dead=6)
        ud = cmd.ud * cfg.LINE_VERTICAL
        if cmd.lost and ln.leg == 0 and start is not None:      # 還在 Marker 1 附近：線在上方，往上找
            return 0, fb, 18 if start.above < 35 else 0, self.hold_yaw()
        return round(cmd.lr), fb, round(ud), self.hold_yaw()

    def do_s2_align_m2(self):
        m = self.see(cfg.ID_WALL_END)
        if m is None:
            self.every("aligned", False, 5)
            self.status = "M2 lost"
            # marker 在左邊最後出現的方向；慢慢找回來
            side = -1 if self.c.get("lat", -1) < 0 else 1
            return 9 * side if self.age < 6 else 0, -8, 0, self.hold_yaw()
        self.c["lat"] = m.lat
        rc, done = self._align(m, 105.0, z=cfg.BACKUP_HEIGHT, tol=(6, 22, 8, 3), n=5)
        if done:
            self.go("S3_BACKUP", f"航向 {self.heading:.0f}, 高度 {self.z:.0f}, Marker 2 離地約 {self.z - m.above:.0f}")
            return None
        return rc

    # ================================================================ 第三段
    def do_s3_backup(self):
        """面向牆後退。離牆距離以 Marker 2 為主；看不到時短時間外推，或用人臉2 推算。"""
        m, f = self.see(cfg.ID_WALL_END), self.face.confirmed(self.t)
        lr = 0
        if m is not None:
            self.target = m
            lat, fwd = self.in_heading(m.lat, m.fwd)
            prev = self.c.get("wall")
            if prev and 0 < self.t - prev[1] < 0.5:
                v = (fwd - prev[0]) / (self.t - prev[1])
                self.c["v"] = 0.85 * self.c.get("v", 0.0) + 0.15 * float(np.clip(v, -80, 80))
            self.c["wall"] = (fwd, self.t)
            self.wall, src = fwd, "M2"
            lr = self.lat(lat, self.t, hi=15, dead=6)
            self.err = (lat, fwd - cfg.TURN_DIST)
        elif f is not None and self.wall and self.wall > cfg.TABLE1_REAR - 20:
            self.wall, src = cfg.TABLE1_REAR + f.dist, "face2"
        elif self.c.get("wall") and self.t - self.c["wall"][1] < 1.2:
            self.wall, src = self.c["wall"][0] + self.c.get("v", 0.0) * (self.t - self.c["wall"][1]), "predict"
        else:
            # 兩者都看不到：停下來；不確定位置時不能繼續盲退
            self.status = f"backup: M2 lost, last wall {self.wall}"
            if self.since("lost") > 4.0:
                self.hold("後退時看不到 Marker 2")
            return 0, 0, self.hold_z(cfg.BACKUP_HEIGHT), self.hold_yaw()
        self.c.pop("t_lost", None)
        seen = f is not None and self.wall > cfg.TABLE1_REAR
        if seen:
            self.c["face"] = True
        self.status = f"backup wall {self.wall:.0f}/{cfg.TURN_DIST:.0f} ({src}) face2 {'Y' if self.c.get('face') else 'N'}"
        at = abs(self.wall - cfg.TURN_DIST) < 14
        past = self.wall > cfg.TABLE1_REAR + 45
        if self.every("at", at, 4):
            if self.c.get("face"):
                self.go("S3_DESCEND", f"已越過桌子且看到人臉2 (離牆 {self.wall:.0f}cm, {src})")
                return None
            if self.since("no_face") > cfg.FACE2_WAIT and src == "M2":
                self.event("no_face2", "看不到人臉2，但 Marker 2 測距確認已越過桌子，繼續", True)
                self.go("S3_DESCEND", f"離牆 {self.wall:.0f}cm")
                return None
        # 人臉2 貼在桌緣下方，已離開桌子上空就可以稍微降低，讓它進入畫面
        z = 112.0 if past and not self.c.get("face") else cfg.BACKUP_HEIGHT
        fb = self.fwd(self.wall - cfg.TURN_DIST, self.t, hi=cfg.BACKUP_RC, dead=6)
        return lr, fb, self.hold_z(z, dead=6), self.hold_yaw()

    def do_s3_descend(self):
        m = self.see(cfg.ID_WALL_END)
        lr = fb = 0
        if m is not None:
            self.target = m
            lat, self.wall = self.in_heading(m.lat, m.fwd)
            lr = self.lat(lat, self.t, hi=15, dead=6)
            fb = self.fwd(self.wall - cfg.TURN_DIST, self.t, hi=15, dead=7)
        self.status = f"descend {self.z:.0f}/{cfg.M3_HEIGHT:.0f}"
        if self.every("ok", abs(self.z - cfg.M3_HEIGHT) < 9, 4):
            self.heading = wrap(self.heading + 90.0)
            self.go("S4_TURN", f"高度 {self.z:.0f}, 右轉到 {self.heading:.0f}")
            return None
        return lr, fb, self.hold_z(cfg.M3_HEIGHT), self.hold_yaw()

    # ================================================================ 第四段
    def do_s4_turn(self):
        self.status = f"turn err {self.turn_err():+.0f}"
        if self.every("ok", abs(self.turn_err()) < 4, 5):
            self.go("S4_ALIGN_M3", f"航向 {self.imu:.0f}")
            return None
        return 0, 0, self.hold_z(cfg.M3_HEIGHT), self.hold_yaw()

    def do_s4_align_m3(self):
        m = self.see(cfg.ID_BOARD)
        if m is None:
            self.every("aligned", False, 8)
            s = self.since("search")
            self.status = f"searching M3 {s:.1f}s"
            return 0, 0, self.hold_z(cfg.M3_HEIGHT), self._sweep(s) if s > 1.0 else self.hold_yaw()
        self.c.pop("t_search", None)
        # 下降後 Marker 3 會離開畫面，所以這裡的左右與航向要求最嚴
        rc, done = self._align(m, cfg.M3_DIST, above=cfg.ALIGN_ABOVE, tol=(4.5, 8, 8, 3), n=8)
        self.m3 = m
        if done:
            self.m3_dist = self.in_heading(m.lat, m.fwd)[1]
            self.go("S4_DROP", f"對齊 Marker 3: 左右 {m.lat:+.1f}, 距離 {m.fwd:.0f}, 高度 {self.z:.0f}, "
                               f"推算 marker 離地 {self.z - m.above:.0f} (應為 83)")
            return None
        return rc

    def do_s4_drop(self):
        """下降到洞口高度。以 ToF 為準 (板子前是平地)，並用 h 交叉檢查。"""
        tof = self.obs.state["tof"]
        m = self.see(cfg.ID_BOARD)
        lr = fb = 0
        if m is not None and m.yaw_ok:
            lat, fwd = self.in_heading(m.lat, m.fwd)
            lr, self.m3_dist = self.lat(lat, self.t, hi=14), fwd
            self.target = m
        lo, hi = cfg.HOLE_GATE
        by_h = self.obs.state["h"] + (self.alt.off or 0)
        agree = abs(by_h - tof) < 18 or self.dry
        self.err = (0.0, cfg.HOLE_HEIGHT - tof)
        self.status = f"drop tof {tof:.0f} (gate {lo:.0f}-{hi:.0f}) by_h {by_h:.0f} doll {self.doll2 or self.votes}"
        if self.every("ok", lo <= tof <= hi and agree, 6):
            if self.doll2 or self.since("look") > 1.5:      # 從洞口就可能看到娃娃，短暫多看一下
                self.go("S4_HOLE", f"ToF {tof:.0f}cm, 離板子 {self.m3_dist or 0:.0f}cm, 娃娃 {self.doll2 or '未定'}")
                return None
        ud = self.up(cfg.HOLE_HEIGHT - tof, self.t, hi=35, dead=3) if 10 < tof < 400 else 0
        return lr, fb, ud, self.hold_yaw()

    m3_dist = None

    def do_s4_hole(self):
        if not self.c.get("moved"):
            tof = self.obs.state["tof"]
            if self.since("settle") < 0.5 or self.obs.busy:
                return 0, 0, 0, self.hold_yaw()
            if not cfg.HOLE_GATE[0] - 2 <= tof <= cfg.HOLE_GATE[1] + 2 and not self.dry:
                self.go("S4_DROP", f"高度跑掉 (ToF {tof}cm)，重新調整")      # 最後一道撞板檢查
                return None
            dist = (self.m3_dist or cfg.M3_DIST) + cfg.HOLE_MARGIN
            self.c["moved"], self.c["dist"] = True, dist
            self.event("hole", f"前進 {dist:.0f}cm 穿洞 (ToF {tof}cm)")
            return Action(move=("forward", dist))
        self.status = f"through hole {self.c['dist']:.0f}cm doll {self.doll2 or self.votes}"
        if self.alt.over and not self.c.get("dip"):
            self.c["dip"] = True
            self.event("bar", f"ToF {self.obs.state['tof']}cm，正在橫桿上方")
        if self.obs.busy:
            return None
        return self._after_move("S4_FIND_M4" if self.doll2 else "S4_DOLL", self.c.get("dip"))

    def do_s4_doll(self):
        if self.doll2:
            self.go("S4_FIND_M4", f"娃娃2 = {self.doll2}")
            return None
        self.status = f"looking for doll2 {self.votes}"
        z = cfg.HOLE_HEIGHT + 4 if self.age < 2.5 else 68 + 18 * math.sin((self.age - 2.5) * 0.9)
        return 0, 0, self.hold_z(z, hi=25), self._sweep(self.age - 2.5, amp=15) if self.age > 2.5 else self.hold_yaw()

    def _land_markers(self):
        """所有 Marker 4，換算到目標航向座標 (左右, 前方, marker)。"""
        return [(*self.in_heading(m.lat, m.fwd), m) for m in self.obs.markers if m.id == cfg.ID_LAND]

    def do_s4_find_m4(self):
        """上升並選出目標側的 Marker 4。兩個 marker 的 ID 相同，只能用左右位置分辨。"""
        if self.doll2 is None:
            self.go("S4_DOLL", "還不知道要降落哪一側")
            return None
        side = SIDE_OF[self.doll2]
        sign = -1 if side == "left" else 1
        seen = sorted(self._land_markers(), key=lambda a: a[0])
        shift = self.c.get("shift", 0.0)            # 搜尋時已橫移多少 (粗估)
        pick, how = None, ""
        if len(seen) >= 2 and seen[-1][0] - seen[0][0] > 30:
            pick, how = seen[0 if side == "left" else -1], "看到兩個"
            ready = self.every("two", True, 3)
        elif len(seen) == 1:
            self.every("two", False, 3)
            pos = seen[0][0] + shift                # 相對洞口中線的左右位置
            ready = self.every("one", pos * sign > 15, 12)
            pick, how = (seen[0], f"只看到一個，位於中線 {pos:+.0f}cm") if pos * sign > 15 else (None, "")
        self.status = f"find M4 {side}: {[round(a[0]) for a in seen]} z {self.z:.0f}"
        if pick is not None and ready and self.z > 85:
            self.track = (pick[0], pick[1], self.t)
            self.m4_z = self.z - pick[2].above
            self.go("S4_ALIGN_M4", f"{how}，選 {side} (左右 {pick[0]:+.0f}, 前方 {pick[1]:.0f}, 離地約 {self.m4_z:.0f})")
            return None
        # 先直直上升離開椅子高度，再於 90~165cm 之間上下找
        if not self.c.get("up"):
            self.c["up"] = self.z > cfg.M4_FIRST_HEIGHT - 8
            return 0, 0, self.hold_z(cfg.M4_FIRST_HEIGHT), self.hold_yaw()
        lo, hi = cfg.M4_SEARCH
        s = self.since("sweep")
        z = (lo + hi) / 2 + (hi - lo) / 2 * math.sin(2 * math.pi * s / 14.0)
        lr = 0
        if s > 3.0 and pick is None and abs(shift) < 70:
            lr = 10 * sign
            self.c["shift"] = shift + lr * 0.8 * (self.t - self.c.get("t_prev", self.t))
        self.c["t_prev"] = self.t
        return lr, 0, self.hold_z(z, hi=35), self.hold_yaw()

    def do_s4_align_m4(self):
        """鎖定選好的那一個，先對左右與高度，再靠近到桌子中心上方。"""
        lat0, fwd0, t0 = self.track
        near = [a for a in self._land_markers() if abs(a[0] - lat0) < 35 + 25 * min(1.0, self.t - t0)]
        if not near:
            self.every("aligned", False, 6)
            gone = self.t - t0
            self.status = f"M4 lost {gone:.1f}s"
            if gone > 3.0:
                self.c.clear()
                self.go("S4_FIND_M4", "Marker 4 不見了，重新尋找")
            # 靠太近看不到時退一點
            return 0, -9 if 0.4 < gone < 2.5 else 0, 0, self.hold_yaw()
        lat, fwd, m = min(near, key=lambda a: abs(a[0] - lat0))
        self.track = (lat, fwd, self.t)
        ready = self.c.get("close") or (abs(lat) < 10 and abs(cfg.M4_ABOVE - m.above) < 12 and fwd < cfg.M4_APPROACH + 25)
        self.c["close"] = ready
        dist = cfg.LAND_DIST if ready else cfg.M4_APPROACH
        rc, done = self._align(m, dist, above=cfg.M4_ABOVE, tol=(6, 6, 9, 6), n=6, hi=22)
        # 用 marker 高度反推離地高度，與 ToF 比較，確認下方是桌面
        z = self.m4_z + m.above
        table = z - self.obs.state["tof"]
        self.status += f" | table {table:.0f}cm"
        if done and ready:
            if table > cfg.TABLE2_MIN_HEIGHT or self.dry:
                self.go("S4_LAND", f"左右 {lat:+.1f}, 離 marker {fwd:.0f}, 桌面高約 {table:.0f}")
                return Action(land=True)
            if self.since("no_table") > 4.0:
                self.hold(f"已對齊，但 ToF 沒有量到桌面 (差 {table:.0f}cm)；確認後按 2 降落")
        return rc

    m4_z = 0.0

    def do_s4_land(self):
        self.status = "landing"
        return None

    def landed(self):
        if self.state == "S4_LAND":
            self.go("DONE", "降落完成")

    def do_done(self):
        return None

    focal = 930.0
    mask = cmd = None
