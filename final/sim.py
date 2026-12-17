"""模擬賽道：畫出無人機鏡頭會看到的畫面，並模擬 Tello 的慢半拍反應、漂移與感測器。

用來在沒有無人機時檢查整個狀態機。飛行特性是由飛行紀錄粗估的，
所以模擬能飛完不代表實機一定可以，但模擬飛不完的一定要先修。

--seed 會改變：兩隻娃娃、板子 A 的距離、椅子與桌子 2 的位置、Marker 4 的高度與間距、RC 增益、漂移。
"""
import math
import os

import cv2
import numpy as np

import config as cfg

ASSETS = os.path.join(cfg.HERE, "sim_assets")
PX = 4                              # 貼圖解析度 px/cm
DT = 1 / 15.0

# 牆上黑線 (x 往右、z 往上，單位 cm；Marker 1 在 x=0)，比例取自 PDF 第 3 頁，高度對應 Lab11 的 ToF 紀錄
S = 0.29
P = {k: ((x - 1230) * S, 115 + (568 - y) * S) for k, (x, y) in dict(
    m1=(1230, 664), corner=(1230, 568), rb=(965, 568), ri=(850, 400), ro=(955, 400), top=(718, 195),
    mid=(718, 568), lo=(505, 405), li=(615, 405), lb=(480, 568), m2=(280, 568)).items()}
TAPES = [("m1", "corner"), ("corner", "m2"), ("rb", "ri"), ("ri", "ro"), ("ro", "top"), ("top", "mid"),
         ("top", "lo"), ("lo", "li"), ("li", "lb")]


class Quad:
    """空間中的一張貼圖。o 為左上角，eu、ev 為貼圖往右、往下的單位向量。"""

    def __init__(self, name, o, eu, ev, tex, px=PX, solid=True, phase=(1, 2)):
        self.name, self.o = name, np.array(o, float)
        self.eu, self.ev = np.array(eu, float), np.array(ev, float)
        self.tex, self.px, self.solid, self.phase = tex, px, solid, phase
        self.w, self.h = tex.shape[1] / px, tex.shape[0] / px
        self.n = np.cross(self.eu, self.ev)
        self.center = self.o + self.eu * self.w / 2 + self.ev * self.h / 2

    def local(self, p):
        d = np.asarray(p) - self.o
        return d @ self.eu, d @ self.ev, d @ self.n


def flat(w, h, color):
    return np.full((int(h * PX), int(w * PX), 3), color, np.uint8)


def marker_tex(mid):
    """15cm 的 marker 加白邊，外面再貼上黑色固定膠帶 (照片中就有)，測試偵測是否受影響。"""
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    m = cv2.aruco.drawMarker(d, mid, 150) if hasattr(cv2.aruco, "drawMarker") else cv2.aruco.generateImageMarker(d, mid, 150)
    t = np.full((210, 210), 235, np.uint8)
    t[30:180, 30:180] = m
    cv2.line(t, (2, 34), (34, 2), 25, 10)
    cv2.line(t, (176, 2), (208, 34), 25, 10)
    return cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)      # 21x21 cm, 10px/cm


def load(name):
    img = cv2.imread(os.path.join(ASSETS, name))
    if img is None:
        raise SystemExit(f"缺少模擬素材 {name}")
    return img


def face_tex():
    """A4 照片：戴眼鏡的正面人臉，臉寬約 15cm。"""
    img = cv2.imread(os.path.join(cfg.ROOT, "lab8", "test.jpg"))
    crop = img[395:395 + 350, 510:510 + 247]        # 臉在裁切範圍內約佔一半寬
    return cv2.resize(crop, (210 * 1, 297 * 1), interpolation=cv2.INTER_AREA)    # 10px/cm


class World:
    def __init__(self, rng, doll1, doll2):
        self.doll1 = doll1 or rng.choice(["snorlax", "gingerbread"])
        self.doll2 = doll2 or rng.choice(["snorlax", "gingerbread"])
        self.board_a = rng.uniform(220, 320)        # 板子 A 離牆
        self.face_z = rng.uniform(105, 145)         # 人臉1 中心高度
        self.board_b = rng.uniform(130, 210)        # 板子 B 離右轉位置
        self.chair = rng.uniform(75, 130)           # 椅子在板子 B 後面多遠
        self.table2 = self.chair + rng.uniform(80, 150)
        self.table2_h = rng.uniform(68, 78)
        self.m4_z = (rng.uniform(90, 165), rng.uniform(90, 165))
        self.m4_half = rng.uniform(45, 75)
        self.quads = []
        self._build()

    def _build(self):
        add = lambda *a, **k: self.quads.append(Quad(*a, **k))
        X, Z = (1, 0, 0), (0, 0, -1)
        # 地板
        floor = flat(1100, 700, (120, 125, 130))
        for i in range(0, floor.shape[1], 60 * PX):
            cv2.line(floor, (i, 0), (i, floor.shape[0]), (95, 100, 105), 2)
        add("floor", (-600, 10, 0), X, (0, -1, 0), floor)
        # 牆：淺木色、垂直接縫、黑線
        x0, top = -450, 300
        wall = flat(650, 300, (125, 165, 195))
        for i in range(0, 650, 46):
            cv2.line(wall, (i * PX, 0), (i * PX, 300 * PX), (60, 75, 85), 2)
        q = lambda n: (int((P[n][0] - x0) * PX), int((top - P[n][1]) * PX))
        for a, b in TAPES:
            cv2.line(wall, q(a), q(b), (28, 28, 28), int(round(cfg.TAPE_CM * PX)))
        add("wall", (x0, 0, top), X, Z, wall)
        for n, mid in (("m1", cfg.ID_WALL_START), ("m2", cfg.ID_WALL_END)):
            x, z = P[n]
            add(f"M{mid}", (x - 10.5, -0.5, z + 10.5), X, Z, marker_tex(mid), px=10, solid=False)
        doll = {k: load(f"{k}.jpg") for k in ("snorlax", "gingerbread")}
        x, z = P["m1"]
        d = doll[self.doll1]
        h = 26.0
        px = d.shape[0] / h
        add("doll1", (x - d.shape[1] / px / 2, -12, z - 11), X, Z, d, px=px, solid=False)
        # 第一段：板子 A 與人臉1
        y = -self.board_a
        add("boardA", (-60, y, cfg.BOARD_A_TOP), X, Z, flat(120, 120, (225, 228, 228)), phase=(1,))
        add("face1", (-10.5, y - 0.5, self.face_z + 14), X, Z, face_tex(), px=10, solid=False, phase=(1,))
        # 第三段：桌子 1 與人臉2
        tx = P["m2"][0]
        add("table1", (tx - 60, -250, cfg.TABLE1_HEIGHT), X, (0, -1, 0), flat(120, 50, (215, 215, 215)), phase=(2,))
        add("table1edge", (tx - 60, -300, cfg.TABLE1_HEIGHT), X, Z, flat(120, 4, (190, 190, 190)), phase=(2,))
        add("face2", (tx - 10.5, -300.5, cfg.TABLE1_HEIGHT), X, Z, face_tex(), px=10, solid=False, phase=(2,))
        # 第四段：面向 +x；貼圖往右 = -y
        R = (0, -1, 0)
        bx, cy = tx + self.board_b, -cfg.TURN_DIST
        g, k = (225, 228, 228), (35, 35, 35)
        panel = flat(70, 100, g)
        panel[-int(3.5 * PX):] = k
        add("boardB", (bx, cy + 35, cfg.HOLE_TOP + 100), R, Z, panel, phase=(2,))
        add("bar", (bx, cy + 35, cfg.HOLE_BOTTOM), R, Z, flat(70, 6, k), phase=(2,))
        for s in (-1, 1):
            add("post", (bx, cy + s * 32.5 + 2.5, cfg.HOLE_TOP), R, Z, flat(5, cfg.HOLE_TOP, k), phase=(2,))
        add("M3", (bx - 0.5, cy + 10.5, 83 + 10.5), R, Z, marker_tex(cfg.ID_BOARD), px=10, solid=False, phase=(2,))
        hx = bx + self.chair
        add("chair", (hx, cy + 25, 80), R, Z, flat(50, 45, (235, 235, 235)), phase=(2,))
        d = doll[self.doll2]
        h = 22.0
        px = d.shape[0] / h
        add("doll2", (hx - 8, cy + d.shape[1] / px / 2, 45 + h), R, Z, d, px=px, solid=False, phase=(2,))
        x2 = bx + self.table2
        add("table2", (x2 + 22.5, cy + 110, self.table2_h), R, (-1, 0, 0), flat(220, 45, (215, 215, 215)), phase=(2,))
        for s, z in ((1, self.m4_z[0]), (-1, self.m4_z[1])):       # 左 (+y)、右 (-y)
            yy = cy + s * self.m4_half
            add("boardCD", (x2 + 50.5, yy + 40, 180), R, Z, flat(80, 110, g), phase=(2,))
            add("M4", (x2 + 50, yy + 10.5, z + 10.5), R, Z, marker_tex(cfg.ID_LAND), px=10, solid=False, phase=(2,))
        self.target = (x2, cy + (1 if self.doll2 == "snorlax" else -1) * self.m4_half)


class SimDrone:
    def __init__(self, args):
        rng = self.rng = np.random.default_rng(args.seed)
        self.w = World(rng, args.doll1, args.doll2)
        k = cv2.FileStorage(cfg.CALIBRATION, cv2.FILE_STORAGE_READ)
        self.K = k.getNode("intrinsic").mat()
        k.release()
        self.gain = np.array([rng.uniform(0.6, 1.1), rng.uniform(1.1, 1.8), rng.uniform(0.4, 0.8)])
        self.lag = rng.uniform(0.3, 0.5)
        self.tilt = cfg.CAMERA_TILT_DEG + rng.uniform(-1.5, 1.5)
        self.drift = rng.normal(0, 1.2, 3)
        self.yaw0 = rng.integers(-180, 180)         # IMU 的零點與牆無關
        self.yaw_drift = rng.uniform(-0.03, 0.03)
        self.p = np.array([rng.uniform(-12, 12), -self.w.board_a - rng.uniform(150, 200), 0.0])
        self.psi = rng.uniform(-4, 4)
        tx, cy = P["m2"][0], -cfg.TURN_DIST
        spawn = {"S1_ALIGN_M1": (10, -140, 5), "S1_DESCEND": (10, -170, 5), "S2_TRACK": (0, -95, 0),
                 "S2_ALIGN_M2": (tx + 15, -110, 3), "S3_BACKUP": (tx, -105, 0), "S4_TURN": (tx, cy, 0),
                 "S4_ALIGN_M3": (tx, cy, 90)}.get(args.start)
        self.spawned = bool(spawn)
        if spawn:
            self.p[:2], self.psi = spawn[:2], spawn[2]
        self.phase = 2 if args.start and args.start[:2] in ("S3", "S4") else 1
        self.v, self.cmd = np.zeros(3), np.zeros(4)
        self.r = 0.0
        self.time, self.step_n = 0.0, 0
        self.flying, self.busy, self.result, self.task = False, False, None, ""
        self.goal, self.t_busy = None, 0.0
        self.hits, self.landed_at = [], None
        self.auto = args.headless
        self.app = None
        print(f"[SIM] 娃娃1 {self.w.doll1} 娃娃2 {self.w.doll2} | 板子A離牆 {self.w.board_a:.0f} 板子B {self.w.board_b:.0f} "
              f"椅子 {self.w.chair:.0f} M4高 {self.w.m4_z[0]:.0f}/{self.w.m4_z[1]:.0f} 間距 {2 * self.w.m4_half:.0f} "
              f"| 增益 {self.gain.round(2)} 延遲 {self.lag:.2f} 傾角 {self.tilt:.1f}")

    def now(self):
        return self.time

    # ---- 指令
    def takeoff(self):
        if not self.flying and not self.busy:
            self.busy, self.task, self.t_busy, self.result = True, "takeoff", self.time, None

    def land(self):
        self.busy, self.task, self.t_busy, self.goal, self.result = True, "land", self.time, None, None

    def rc(self, *c):
        if self.flying and not self.busy:
            self.cmd = np.array(c, float)

    def move(self, direction, cm):
        self.cmd[:] = 0
        f = np.array([math.sin(math.radians(self.psi)), math.cos(math.radians(self.psi)), 0])
        self.goal = self.p + f * cm * self.rng.uniform(0.93, 1.07) * {"forward": 1, "back": -1}[direction]
        self.busy, self.task, self.t_busy, self.result = True, "move", self.time, None

    def stop(self):
        if self.task == "move":
            self.busy, self.goal, self.result = False, None, "ok"

    def close(self):
        pass

    # ---- 物理
    def advance(self):
        self.time += DT
        self.step_n += 1
        old = self.p.copy()
        if self.task == "takeoff" and self.busy:
            top = 90.0 if self.phase == 2 or self.spawned else self.w.face_z + self.rng.uniform(-8, 12)   # 操作員會調到看得到人臉1
            self.p[2] = min(top, self.p[2] + 45 * DT)
            if self.p[2] >= top - 1:
                self.busy, self.flying, self.result = False, True, "ok"
        elif self.task == "land" and self.busy:
            self.p[2] -= 35 * DT
            if self.p[2] <= self.ground() + 1:
                self.p[2] = self.ground()
                self.busy, self.flying, self.result = False, False, "ok"
                self.landed_at = self.p.copy()
        elif self.flying:
            a = math.radians(self.psi)
            right, fwd = np.array([math.cos(a), -math.sin(a), 0]), np.array([math.sin(a), math.cos(a), 0])
            if self.goal is not None:
                d = self.goal - self.p
                want = d / max(1e-6, np.linalg.norm(d)) * min(cfg.SPEED_SDK, 2.0 * np.linalg.norm(d))
                if np.linalg.norm(d) < 3:
                    self.busy, self.goal, self.result = False, None, "ok"
            else:
                eff = np.where(np.abs(self.cmd[:3]) < 6, 0, self.cmd[:3]) * self.gain
                want = right * eff[0] + fwd * eff[1] + np.array([0, 0, eff[2]])
            self.v += DT / self.lag * (want - self.v)
            wind = self.drift + 1.5 * np.array([math.sin(0.7 * self.time), math.cos(0.5 * self.time), 0.3 * math.sin(self.time)])
            self.p = self.p + (self.v + wind) * DT
            self.r += DT / 0.2 * (self.cmd[3] * (0 if self.busy else 1) - self.r)
            self.psi += (self.r + self.yaw_drift) * DT
            self.collide(old)

    def quads(self):
        return [q for q in self.w.quads if self.phase in q.phase]

    def ground(self):
        z = 0.0
        for q in self.quads():
            if abs(q.n[2]) > 0.9 and q.name != "floor":
                u, v, _ = q.local(self.p)
                if 0 <= u <= q.w and 0 <= v <= q.h and q.o[2] <= self.p[2] + 2:
                    z = max(z, q.o[2])
        for q in self.quads():                      # 板子上緣、橫桿：ToF 掃過時會短暫變小
            if q.name in ("boardA", "bar") and abs(q.local(self.p)[2]) < 3 and 0 < q.local(self.p)[0] < q.w and q.o[2] < self.p[2]:
                z = max(z, q.o[2])
        return z

    def collide(self, old):
        for q in self.quads():
            if not q.solid or q.name == "floor":
                continue
            (u, v, d1), (_, _, d0) = q.local(self.p), q.local(old)
            vertical = abs(q.n[2]) < 0.1
            mu, mv, md = 9, (4 if vertical else 9), (9 if vertical else 5)
            if -mu < u < q.w + mu and -mv < v < q.h + mv and (abs(d1) < md or d0 * d1 < 0):
                if not self.hits or self.hits[-1][1] != q.name or self.time - self.hits[-1][0] > 2:
                    self.hits.append((round(self.time, 1), q.name))
                    print(f"[SIM] *** 撞到 {q.name} *** 位置 {self.p.round(0)}")

    def state(self):
        tof = self.p[2] - self.ground()
        h = int(round(self.p[2] / 10.0)) * 10 - (10 if self.flying else 0)
        return dict(h=h, tof=int(max(10, tof + self.rng.normal(0, 1))), yaw=int(round((self.psi + self.yaw0 + 180) % 360 - 180)),
                    pitch=0, roll=0, bat=80, baro=0, vgx=0, vgy=0, vgz=0, temph=60)

    # ---- 畫面
    def frame(self):
        self.advance()
        m = self.app.m if self.app else None
        if m and m.state in ("S2_ALIGN_M2", "S3_BACKUP"):
            self.phase = 2                          # 俯視圖比例不明，前後段的道具分開擺，避免互相擋到
        return self.render()

    def render(self):
        a, b = math.radians(self.psi), math.radians(self.tilt)
        f = np.array([math.sin(a) * math.cos(b), math.cos(a) * math.cos(b), -math.sin(b)])
        r = np.array([math.cos(a), -math.sin(a), 0])
        R = np.stack([r, np.cross(f, r), f])
        c = self.p + np.array([math.sin(a), math.cos(a), 0]) * 3 + np.array([0, 0, 2.0])
        img = np.full((cfg.FRAME_H, cfg.FRAME_W, 3), 150, np.uint8)
        order = sorted(self.quads(), key=lambda q: -(1e6 if q.name in ("floor", "wall") else np.linalg.norm(q.center - c) - (0 if q.solid else 40)))     # 貼在板子上的東西要後畫
        for q in order:
            o = R @ (q.o - c)
            U, V = R @ q.eu, R @ q.ev
            corners = [o + i * q.w * U + j * q.h * V for i in (0, 1) for j in (0, 1)]
            z = [p[2] for p in corners]
            if max(z) < 5:
                continue
            H = self.K @ np.stack([U / q.px, V / q.px, o], axis=1)
            if abs(np.linalg.det(H)) < 1e-6:
                continue
            if min(z) > 5:
                uv = np.array([(self.K @ p)[:2] / p[2] for p in corners])
                if uv[:, 0].max() < 0 or uv[:, 0].min() > cfg.FRAME_W or uv[:, 1].max() < 0 or uv[:, 1].min() > cfg.FRAME_H:
                    continue
            size = (cfg.FRAME_W, cfg.FRAME_H)
            tex = q.tex if q.local(c)[2] < 0 or q.name in ("floor", "table1", "table2") else np.full_like(q.tex, 170)
            layer = cv2.warpPerspective(tex, H, size, flags=cv2.INTER_LINEAR)
            mask = cv2.warpPerspective(np.full(q.tex.shape[:2], 255, np.uint8), H, size, flags=cv2.INTER_NEAREST) > 0
            if min(z) <= 5:                         # 平面延伸到鏡頭後方時，去掉鏡像的部分
                h3 = np.linalg.inv(H)[2]
                xs, ys = np.arange(cfg.FRAME_W)[None], np.arange(cfg.FRAME_H)[:, None]
                mask &= (h3[0] * xs + h3[1] * ys + h3[2]) > 0
            img[mask] = layer[mask]
        noise = self.rng.integers(-5, 6, (cfg.FRAME_H // 4, cfg.FRAME_W // 4, 1), np.int16)
        noise = cv2.resize(noise.astype(np.float32), (cfg.FRAME_W, cfg.FRAME_H))[..., None]
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
        return cv2.GaussianBlur(img, (3, 3), 0)

    # ---- 無視窗自動測試
    def finished(self, app):
        self.app = app
        if not self.auto:
            return False
        if self.step_n == 5:
            self.takeoff()
        if self.flying and not self.busy and self.step_n > 60 and app.m.mode == "HOLD" and app.m.reason in ("waiting", "jumped"):
            app.m.resume()
        stuck = self.flying and app.m.mode == "HOLD" and self.step_n > 80
        if self.landed_at is not None or stuck or self.time > 240:
            self.report(app, stuck)
            return True
        return False

    def report(self, app, stuck):
        ok = self.landed_at is not None and not self.hits and app.m.state == "DONE"
        msg = f"狀態 {app.m.state} 時間 {self.time:.0f}s 碰撞 {self.hits}"
        if self.landed_at is not None:
            e = self.landed_at[:2] - self.w.target
            on = abs(self.landed_at[2] - self.w.table2_h) < 2
            ok = ok and on and abs(e[0]) < 16 and abs(e[1]) < 30
            msg += f" 降落誤差 前後 {e[0]:+.0f} 左右 {-e[1]:+.0f}cm {'在桌上' if on else '不在桌上'}"
        if stuck:
            msg += f" 卡住: {app.m.reason}"
        self.ok = ok and app.m.doll1 == self.w.doll1 and app.m.doll2 == self.w.doll2
        print(f"[SIM] {'PASS' if self.ok else 'FAIL'} | {msg} | 娃娃 {app.m.doll1}/{app.m.doll2} 實際 {self.w.doll1}/{self.w.doll2}")
