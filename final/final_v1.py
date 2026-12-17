"""EAB06 期末賽道 v1，建議使用 conda activate uav_final。

python final/final_v1.py --dry-run                   Tello 影像，不起飛、不送 RC
python final/final_v1.py --source 0 --start-state DOLL1
python final/final_v1.py --source clip.mp4 --headless --start-state LINE --route snorlax
python final/final_v1.py --fly                       核對參數、確認場地淨空後按 1 起飛

3 或空白鍵鎖定懸停，wasd 前後左右、xz 上下、cv 右左轉，g 恢復自動。
2 / Esc / q 降落離開。只有地面測試可用 n / b 切換階段，r 回到測試起點。
所有距離與高度為 cm。穿板前進距離是待實測的假設，請依現場用 --over-cm /
--under-cm 指定從對準位置到整機離開板子的距離。沒有自動避障或桌面邊界偵測。
"""
import argparse
import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path

if __package__:
    from .vision_v1 import ROOT, ROUTES, Wall, lab11
else:
    from vision_v1 import ROOT, ROUTES, Wall, lab11

HOVER = (0, 0, 0, 0)
STAGES = ("FACE1", "LIFT", "OVER", "TO_ID1", "ID1", "DOLL1", "LINE_START", "LINE",
          "ID2", "BACK", "FACE2", "TURN", "ID3", "DROP", "UNDER", "DOLL2",
          "RISE4", "FIND4", "ID4", "LAND", "DONE")
ID4_RANGE = (90, 165)
BOARD_TOP = 175
TABLE_HEIGHT = 95
WALL_TO_EDGE = 300
MAX_HEIGHT = 260
MIN_TOF = 25
LOG = logging.getLogger("final")


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="default: never send flight commands")
    mode.add_argument("--fly", action="store_true", help="enable takeoff with key 1")
    p.add_argument("--source", help="dry only: webcam index or local video instead of Tello")
    p.add_argument("--headless", action="store_true", help="dry only: run without GUI")
    p.add_argument("--start-state", choices=STAGES[:-1], default="FACE1", type=str.upper)
    p.add_argument("--route", choices=ROUTES, default="snorlax", help="dry jump to LINE only")
    p.add_argument("--side", choices=("left", "right"), default="right", help="dry jump to FIND4 only")
    p.add_argument("--name", default="final_v1", help="experiment suffix")
    p.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    p.add_argument("--face-dist", type=float, default=50)
    p.add_argument("--marker-dist", type=float, default=50)
    p.add_argument("--line-dist", type=float, default=50)
    p.add_argument("--face-size", type=float, default=17)
    p.add_argument("--face-scale", type=float, default=1.0, help="face1 distance correction factor")
    p.add_argument("--marker-size", type=float, default=lab11.MARKER_LENGTH)
    p.add_argument("--black", type=int, default=lab11.BLACK_THRESH)
    p.add_argument("--calib", type=Path, default=ROOT / "lab11/calibration_result.xml")
    p.add_argument("--calib-width", type=int, default=960)
    p.add_argument("--calib-height", type=int, default=720)
    p.add_argument("--weights", type=Path, default=ROOT / "lab9/runs/train/yolov7-lab09/weights/best.pt")
    p.add_argument("--img-size", type=int, default=640, help="YOLO input, multiple of 64")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--over-cm", type=int, help="forward after lift (default: face distance + 50)")
    p.add_argument("--under-cm", type=int, help="forward after drop (default: marker distance + 50)")
    p.add_argument("--id4-height", type=int, default=145, help="initial search height, 90..165")
    args = p.parse_args(argv)
    args.dry_run = not args.fly
    if args.fly and (args.source is not None or args.headless or args.start_state != "FACE1"):
        p.error("--fly requires the Tello camera, GUI and FACE1 start")
    if not args.name or any(c in args.name for c in '/\\:*?"<>|'):
        p.error("invalid experiment name")
    if not 0 < args.conf <= 1 or args.img_size <= 0 or args.img_size % 64 or not 0 <= args.black <= 255:
        p.error("check --conf, --img-size and --black")
    for value in (args.face_dist, args.marker_dist, args.line_dist, args.face_size, args.marker_size,
                  args.face_scale, args.calib_width, args.calib_height):
        if not math.isfinite(value) or value <= 0:
            p.error("distances and calibration values must be positive and finite")
    if args.over_cm is None:
        args.over_cm = round(args.face_dist + 50)
    if args.under_cm is None:
        args.under_cm = round(args.marker_dist + 50)
    if not (args.face_dist < args.over_cm <= 500 and args.marker_dist < args.under_cm <= 500
            and min(args.under_cm, args.over_cm) >= 20):
        p.error("crossing must exceed the approach distance and be within 20..500 cm")
    if not ID4_RANGE[0] <= args.id4_height <= ID4_RANGE[1]:
        p.error("--id4-height must be 90..165")
    return args


@dataclass
class State:
    h: float
    tof: float
    yaw: float
    battery: int = 100


@dataclass
class Decision:
    rc: tuple = HOVER
    status: str = ""
    move: tuple = ()   # 一次性 SDK 位移 (動作, cm)，執行期間不能再送 RC
    error: tuple = (None, None, None)
    stop: bool = False


def angle(degrees):
    return (degrees + 180) % 360 - 180


def speed(error, gain=0.8, limit=18, tolerance=5):
    if abs(error) <= tolerance:
        return 0
    return int(math.copysign(min(limit, max(9, round(abs(error)*gain))), error))


class Mission:
    """單幀決策，不連線、不 sleep。所有時間均為可在懸停時凍結的任務秒數。"""
    def __init__(self, cfg):
        self.cfg = cfg
        self.route = ""
        self.side = ""
        self.wall = None
        self.heading = None
        self.table_seen = self.edge_clear = False
        self.pids = [lab11.SimplePID(kp, 0, kd, minimum, 20, deadband)
                     for kp, kd, minimum, deadband in
                     ((.58, .12, 9, 3), (.68, .12, 9, 3), (.8, .12, 8, 4), (1.8, .10, 8, 5))]
        self.jump(cfg.start_state, 0)

    def jump(self, stage, now):
        if self.cfg.fly and stage != "FACE1":
            raise ValueError("live state jumping disabled")
        if stage in ("LINE_START", "LINE"):
            self.route = self.route or self.cfg.route
            self.wall = Wall(self.route, self.cfg.line_dist)
        if stage in ("RISE4", "FIND4", "ID4"):
            self.side = self.side or self.cfg.side
        self.enter(stage, now)

    def enter(self, stage, now):
        LOG.info("%s -> %s @ %.2fs route=%s side=%s", getattr(self, "stage", "-"),
                 stage, now, self.route, self.side)
        self.stage, self.since = stage, now
        self.hits, self.candidate = 0, ""
        self.search_start = self.rotation_goal = self.initial_h = None
        self.last_seen = None
        self.sweep = 0
        self.reset_controls()
        return Decision(status="-> " + stage)

    def reset_controls(self):
        self.hits = 0
        for pid in self.pids:
            pid.reset()
        if self.wall:
            self.wall.pid.reset()
            self.wall.turn_hits = 0

    def stable(self, ok, count=5):
        self.hits = self.hits + 1 if ok else 0
        return self.hits >= count

    def hold_yaw(self, state):
        if self.heading is None:
            self.heading = state.yaw
        return speed(angle(self.heading-state.yaw), 1.3, 15, 4)

    def align(self, target, goal, marker):
        x, y, z = target.x, target.y, target.z-goal
        lr, ud, fb, yaw = [pid.update(e) for pid, e in zip(self.pids, (x, y, z, target.yaw))]
        ok = abs(x) <= 4 and abs(y) <= 4 and abs(z) <= 5 and (not marker or abs(target.yaw) <= 8)
        if abs(x) > 14 or abs(y) > 14 or abs(target.yaw) > 18:
            fb = min(0, fb)
        rc = HOVER if ok else (lr, fb, ud, yaw)
        return ok, Decision(rc, f"{self.stage} xyz={x:+.1f},{y:+.1f},{target.z:.1f} yaw={target.yaw:+.1f}",
                            error=(x, y, z))

    def face(self, state, view, now):
        first = self.stage == "FACE1"
        target = view.face
        if target is None:
            self.reset_controls()
            if not first or self.last_seen is not None:
                return Decision(status="face lost - hover")
            # 起飛後先到第一張人臉高度。未取得人臉前只允許短距離搜尋。
            up = speed(140-state.h, tolerance=6)
            if not up and self.search_start is None:
                self.search_start = now
            forward = 12 if not up and now-self.search_start < 7 else 0
            return Decision((0, forward, up, self.hold_yaw(state)), "seek face1")
        self.last_seen = now
        aligned, cmd = self.align(target, self.cfg.face_dist, False)
        # 第二張照片必須確定已經離開桌面才可下降。用影像誤差對準約 80cm 的臉。
        if not first and not 55 <= state.tof <= 180:
            self.reset_controls()
            return Decision(status="face2 clearance lost", stop=True)
        nominal = 140 if first else 80
        if self.stable(aligned and abs(state.h-nominal) <= 15):
            self.heading = state.yaw
            if first:
                self.lift_height = max(BOARD_TOP + 25, state.h+60)
            return self.enter("LIFT" if first else "TURN", now)
        return cmd

    def marker(self, state, view, now):
        number, after = {"ID1": (1, "DOLL1"), "LINE_START": (1, "LINE"), "ID2": (2, "BACK"),
                         "ID3": (3, "DROP"), "ID4": (4, "LAND")}[self.stage]
        target = view.markers.get(number)
        if target is None:
            self.reset_controls()
            if self.stage == "LINE_START" and self.last_seen is None:
                return Decision((0, 0, speed(90-state.h), self.hold_yaw(state)), "reacquire ID1")
            return Decision(status=f"waiting for ID{number}")
        self.last_seen = now
        goal = self.cfg.line_dist if after == "LINE" else self.cfg.marker_dist
        aligned, cmd = self.align(target, goal, True)
        if number == 3 and (state.h < 65 or state.tof < MIN_TOF + 25):
            aligned = False
        if self.stable(aligned, 10 if number == 4 else 5):
            self.heading = state.yaw
            if after == "LINE":
                self.wall.calibrate(view, target.z)
                if not self.wall.reference:
                    return Decision(status="ID1 aligned - need visible tape for distance reference")
            if after == "BACK":
                self.table_seen = self.edge_clear = False
            if after == "DROP":
                self.drop_start = state.tof
            return self.enter(after, now)
        return cmd

    def doll(self, state, view, now):
        # 只有三張連續、同類的結果才可選路，兩次辨識互不沿用。
        doll = view.doll if view.confidence >= self.cfg.conf else ""
        if self.candidate != doll:
            self.hits, self.candidate = 0, doll
        if self.stable(doll in ROUTES, 3):
            if self.stage == "DOLL1":
                if doll == "snorlax":
                    self.route = "snorlax"  # ↑ ← ↑ ↙ → ↙ ←
                elif doll == "ginger":
                    self.route = "ginger"   # ↑ ← ↖ → ↖ ↓ ←
                self.wall = Wall(self.route, self.cfg.line_dist)
                return self.enter("LINE_START", now)
            # 只看穿過 ID3 後的新辨識結果，絕不從 self.route 推算降落側。
            if doll == "snorlax":
                self.side = "left"
            elif doll == "ginger":
                self.side = "right"
            return self.enter("RISE4", now)
        # 在 50cm 處，ID1 和地上的娃娃可能不在同一個視野。
        if doll or now-self.since < 1:
            return Decision(status=f"vote {doll} {self.hits}/3")
        if not self.sweep and (state.tof <= 32 or state.h <= 33):
            self.sweep = 1
        if self.sweep == 1 and state.h >= self.initial_h-5:
            self.sweep = 2
        up = (-10, 10, 0)[self.sweep]
        return Decision((0, 0, up, self.hold_yaw(state)), "scan doll vertically")

    def line(self, state, view, now):
        wall = self.wall
        if self.cfg.dry_run and not wall.reference and 1 in view.markers:
            wall.calibrate(view, view.markers[1].z)
        end = view.markers.get(2)
        if self.stable(wall.leg == len(wall.route)-1 and end is not None
                       and abs(end.x) < 30 and abs(end.y) < 18, 3):
            return self.enter("ID2", now)
        plan, z = wall.update(view)
        err = (None, None, None)
        if plan.anchor is not None:
            dx, dy = plan.anchor - (view.mask.shape[1]/2, view.mask.shape[0]/2)
            err = (dx, -dy, None if z is None else z-self.cfg.line_dist)
        rc = (*plan.rc[:3], self.hold_yaw(state)) if plan.rc != HOVER else HOVER
        distance = f"{z:.1f}cm" if z else "uncalibrated"
        return Decision(rc, f"{self.route} {wall.leg+1}/7 {wall.route[wall.leg]} {plan.status} {distance}",
                        error=err)

    def back(self, state, view, now):
        # 牆到桌子後緣 300cm，不是從 ID2 對準點再飛 300cm。
        # ToF 先量到桌面再回到地面，或 ID2 測距已過後緣，才接受第二張臉。
        if 0 < state.tof < 50:
            self.table_seen = True
        m = view.markers.get(2)
        if 65 <= state.tof <= 180 and (self.table_seen or (m and m.z >= WALL_TO_EDGE)):
            self.edge_clear = True
        if self.edge_clear and 65 <= state.tof <= 180 and view.face:
            return self.enter("FACE2", now)
        if self.edge_clear and self.search_start is None:
            self.search_start = now
        if self.search_start is not None and now-self.search_start > 7:
            return Decision(status="no face after table", stop=True)
        up = speed(115-state.h, tolerance=6)
        if state.tof < 50:
            up = max(0, up)
        if state.tof <= 0 or state.tof > 200:
            return Decision(status="invalid ToF above table", stop=True)
        if state.h < TABLE_HEIGHT+10 or state.tof < 14:
            return Decision((0, 0, 12, 0), "restore table clearance")
        return Decision((0, -12 if self.edge_clear else -18, up, self.hold_yaw(state)),
                        f"back h=115 table={self.table_seen} clear={self.edge_clear}")

    def find4(self, state, view, now):
        sign = 1 if self.side == "right" else -1
        target = view.markers.get(4)
        # 僅假設視野內有一個 ID4。先確認在所選方向，才允許前進。
        if self.stable(target is not None and sign*target.x >= -4, 3):
            return self.enter("ID4", now)
        if self.hits:
            return Decision(status="confirm ID4")
        if now-self.since < 2.5:
            return Decision((sign*12, 0, 0, self.hold_yaw(state)), "search " + self.side)
        # 今日先找 145cm，再掃描助教可能調整的 90..165cm。
        if state.h >= ID4_RANGE[1]-5:
            self.sweep = 1
        goal = ID4_RANGE[0] if self.sweep else ID4_RANGE[1]
        return Decision((0, 0, speed(goal-state.h, limit=12, tolerance=5), self.hold_yaw(state)),
                        f"seek ID4 at {goal}cm")

    def decide(self, state, view, now):
        stage = self.stage
        elapsed = now-self.since
        if self.initial_h is None:
            self.initial_h = state.h
        limit = {"LINE": 150, "BACK": 30, "FACE1": 35, "TURN": 12}.get(stage, 20)
        if elapsed > limit:
            return Decision(status=f"{stage} timeout", stop=True)
        if stage in ("FACE1", "FACE2"):
            return self.face(state, view, now)
        if stage in ("LIFT", "TO_ID1", "RISE4"):
            goal, after = {"LIFT": (getattr(self, "lift_height", 200), "OVER"),
                           "TO_ID1": (90, "ID1"), "RISE4": (self.cfg.id4_height, "FIND4")}[stage]
            if stage == "TO_ID1":
                if state.h >= BOARD_TOP and state.tof < 55:
                    return Decision(status="board may still be below aircraft", stop=True)
                if 1 in view.markers:
                    return self.enter("ID1", now)
            up = speed(goal-state.h, limit=22, tolerance=5)
            if self.stable(up == 0):
                return self.enter(after, now)
            return Decision((0, 0, up, self.hold_yaw(state)), f"{stage} h -> {goal:.0f}")
        if stage in ("OVER", "DROP", "UNDER"):
            if elapsed < .4:
                return Decision(status="settle before " + stage)
            if stage == "OVER" and state.h < BOARD_TOP+15:
                return Decision(status="insufficient height over board", stop=True)
            if stage == "DROP" and state.tof < MIN_TOF+25:
                return Decision(status="insufficient clearance to drop", stop=True)
            if stage == "UNDER":
                # 檢查 ACK 後的實際下降量，避免移動失敗仍直接向前衝。
                dropped = getattr(self, "drop_start", state.tof + 25) - state.tof
                if not (MIN_TOF <= state.tof <= 70 and 15 <= dropped <= 35):
                    return Decision(status="check clearance under ID3", stop=True)
            move = {"OVER": ("forward", self.cfg.over_cm), "DROP": ("down", 25),
                    "UNDER": ("forward", self.cfg.under_cm)}[stage]
            return Decision(status=f"{stage} {move}", move=move)
        if stage in ("ID1", "LINE_START", "ID2", "ID3", "ID4"):
            return self.marker(state, view, now)
        if stage in ("DOLL1", "DOLL2"):
            return self.doll(state, view, now)
        if stage == "LINE":
            return self.line(state, view, now)
        if stage == "BACK":
            return self.back(state, view, now)
        if stage == "TURN":
            if self.rotation_goal is None:
                self.rotation_goal = angle(state.yaw+90)
            diff = angle(self.rotation_goal-state.yaw)
            if self.stable(abs(diff) <= 4):
                self.heading = self.rotation_goal
                return self.enter("ID3", now)
            return Decision((0, 0, 0, speed(diff, 1.2, 32, 4)), f"turn CW 90 remaining={diff:.1f}")
        if stage == "FIND4":
            return self.find4(state, view, now)
        if stage in ("LAND", "DONE"):
            return Decision(status=stage)
        raise ValueError(stage)

    def moved(self, now):
        after = {"OVER": "TO_ID1", "DROP": "UNDER", "UNDER": "DOLL2"}
        return self.enter(after[self.stage], now)

    def tick(self, state, view, now):
        cmd = self.decide(state, view, now)
        ud = cmd.rc[2]
        if (ud > 0 and state.h >= MAX_HEIGHT) or (ud < 0 and state.tof <= MIN_TOF):
            return Decision(status="altitude guard", stop=True)
        return cmd


def main(argv=None):
    cfg = arguments(argv)
    if __package__:
        from .flight_v1 import run
    else:
        from flight_v1 import run
    return run(cfg, Mission, State, STAGES)


if __name__ == "__main__":
    sys.exit(main())
