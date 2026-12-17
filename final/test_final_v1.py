"""離線測試：在專案根目錄執行 python -m unittest final.test_final_v1。"""
import csv
import itertools
import shutil
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

import cv2
import numpy as np

from .final_v1 import HOVER, Mission, State, arguments, main
from .flight_v1 import Link
from .vision_v1 import ROOT, ROUTES, Target, View, Vision, Wall


class CourseTests(unittest.TestCase):
    def setUp(self):
        self.cfg = arguments([])
        self.drone = State(140, 140, 130)
        self.m = Mission(self.cfg)
        self.center = Target(0, 0, 50)
        self.now = 0

    def tick(self, view=None, count=1):
        for _ in range(count):
            self.now += .1
            decision = self.m.tick(self.drone, view or View(), self.now)
        return decision

    def test_defaults_and_first_crossing(self):
        self.assertTrue(self.cfg.dry_run)
        self.assertEqual((self.cfg.face_dist, self.cfg.marker_dist, self.cfg.line_dist), (50, 50, 50))
        self.assertEqual(self.cfg.id4_height, 145)
        self.tick(View(face=self.center), 5)
        self.assertEqual(self.m.stage, "LIFT")
        self.assertGreater(self.tick().rc[2], 0)
        self.drone.h = 200
        self.tick(count=5)
        self.assertEqual(self.tick(count=5).move, ("forward", self.cfg.over_cm))
        self.m.moved(self.now)
        self.assertEqual(self.m.stage, "TO_ID1")
        self.tick(View(markers={1: self.center}))
        self.assertEqual(self.m.stage, "ID1")
        self.assertEqual(self.tick(View(markers={2: self.center}), 8).rc, HOVER)

    def test_every_doll_combination(self):
        for first, second in itertools.product(ROUTES, repeat=2):
            with self.subTest(first=first, second=second):
                self.m = Mission(self.cfg)
                self.m.enter("DOLL1", self.now)
                self.tick(View(doll=first, confidence=.8), 3)
                self.assertEqual(self.m.stage, "LINE_START")
                self.assertEqual(self.m.wall.route, ROUTES[first])
                self.m.enter("DOLL2", self.now)
                self.tick(View(doll=second, confidence=.8), 3)
                self.assertEqual(self.m.route, first)
                self.assertEqual(self.m.side, "left" if second == "snorlax" else "right")
                self.assertEqual(self.m.stage, "RISE4")
                self.drone.h = 145
                self.tick(count=5)
                self.assertEqual(self.m.stage, "FIND4")
                self.assertEqual(np.sign(self.tick().rc[0]), -1 if second == "snorlax" else 1)
                self.tick(View(markers={4: self.center}), 3)
                self.assertEqual(self.m.stage, "ID4")
                self.tick(View(markers={4: self.center}), 10)
                self.assertEqual(self.m.stage, "LAND")

    def test_doll_scan_and_stability(self):
        self.m.enter("DOLL1", 0)
        self.drone.h = self.drone.tof = 90
        self.assertLess(self.tick(count=12).rc[2], 0)
        self.drone.h = self.drone.tof = 30
        self.assertGreater(self.tick().rc[2], 0)
        self.tick(View(doll="snorlax", confidence=.1), 5)
        self.assertEqual(self.m.stage, "DOLL1")
        for result in ("ginger", "snorlax", "", "ginger", "ginger"):
            self.tick(View(doll=result, confidence=.9))
        self.assertEqual(self.m.stage, "DOLL1")
        self.tick(View(doll="ginger", confidence=.9))
        self.assertEqual(self.m.stage, "LINE_START")
        self.assertGreater(self.tick().rc[2], 0)

    def test_table_face_turn_and_drop(self):
        self.m.enter("BACK", 0)
        self.drone.h = self.drone.tof = 115
        face = View(face=Target(0, -35, 100))
        self.assertLess(self.tick(face).rc[1], 0)
        self.drone.tof = 20
        self.assertEqual(self.tick(face).rc[2], 0)
        self.assertEqual(self.m.stage, "BACK")
        self.drone.tof = 115
        self.tick(face)
        self.assertEqual(self.m.stage, "FACE2")
        self.assertLess(self.tick(face).rc[2], 0)
        self.drone.h = self.drone.tof = 80
        self.tick(View(face=self.center), 5)
        self.assertEqual(self.m.stage, "TURN")
        self.assertGreater(self.tick().rc[3], 0)
        self.drone.yaw = -140  # +90°，跨越 -180/180
        self.tick(count=5)
        self.assertEqual(self.m.stage, "ID3")
        self.assertEqual(self.tick(View(markers={4: self.center}), 8).rc, HOVER)
        self.tick(View(markers={3: self.center, 4: Target(-20, 30, 99)}), 5)
        self.assertEqual(self.m.stage, "DROP")
        self.assertEqual(self.tick(count=5).move, ("down", 25))
        self.m.moved(self.now)
        self.drone.tof = self.drone.h = 55
        self.assertEqual(self.tick(count=5).move, ("forward", self.cfg.under_cm))
        self.m.moved(self.now)
        self.assertEqual(self.m.stage, "DOLL2")

    def test_line_end_needs_last_leg(self):
        self.m.jump("LINE", 0)
        view = View(markers={2: self.center}, mask=np.zeros((288, 384), np.uint8))
        self.assertEqual(self.tick(view, 6).rc, HOVER)
        self.assertEqual(self.m.stage, "LINE")
        self.m.wall.leg = 6
        self.tick(view, 3)
        self.assertEqual(self.m.stage, "ID2")

    def test_dry_never_sends(self):
        link = Link(self.cfg)
        link.drone = Mock()
        link.airborne = link.armed = True
        link.send((0, 0, 10, 0))
        link.brake()
        with self.assertRaises(RuntimeError):
            link.start("takeoff")
        link.close()
        self.assertEqual([call[0] for call in link.drone.method_calls], ["end"])

    def test_move_requires_real_clearance(self):
        self.m.enter("OVER", 0)
        self.assertTrue(self.tick(count=6).stop)
        self.m.enter("UNDER", self.now)
        self.m.drop_start = 85
        self.drone.tof = 80
        self.assertTrue(self.tick(count=6).stop)

    def test_live_sdk_is_serialized_with_fake_drone(self):
        link = Link(arguments(["--fly"]))
        link.drone = Mock()
        try:
            link.start("takeoff")
            link.pending.result()
            self.assertEqual(link.poll(), "takeoff")
            link.start("down", 25)
            with self.assertRaises(RuntimeError):
                link.start("down", 25)
            self.assertEqual(link.send((0, 10, 0, 0)), HOVER)
            link.pending.result()
            self.assertEqual(link.poll(), "down 25")
            link.drone.move_down.assert_called_once_with(25)
        finally:
            link.close()
        link.drone.land.assert_called_once()


class VisualTests(unittest.TestCase):
    @staticmethod
    def wall_frame(position):
        # 實際牆上同時有兩條路，黑線寬度約 16 工作像素。
        mask = np.zeros((288, 384), np.uint8)
        for path in ([(500, 190), (500, 0), (-500, 0)],
                     [(260, 0), (130, -160), (240, -160), (0, -330),
                      (-240, -160), (-130, -160), (-260, 0)],
                     [(0, 0), (0, -330)]):
            pts = np.rint(np.array(path)-position+[192, 144]).astype(np.int32)
            cv2.polylines(mask, [pts], False, 255, 16)
        return View(mask=mask)

    def test_both_routes_through_full_wall(self):
        for name in ROUTES:
            with self.subTest(route=name), patch("time.monotonic") as clock:
                wall = Wall(name, 50)
                pos = np.array([500., 100.])
                turns = []
                for i in range(270):
                    clock.return_value = .05*i
                    leg = wall.leg
                    plan, _ = wall.update(self.wall_frame(pos))
                    if leg != wall.leg:
                        turns.append(pos.copy())
                    lr, _, ud, _ = plan.rc
                    pos += np.array([lr, -ud])*.55
                    if pos[0] < -450:
                        break
                self.assertLess(pos[0], -450)
                self.assertEqual(len(turns), 6)
                self.assertAlmostEqual(turns[1][0], 0 if name == "snorlax" else 260, delta=30)
                self.assertLess(min(t[1] for t in turns), -285)

    def test_real_lab8_photo_and_missed_frame(self):
        v = Vision(arguments([]))
        photo = cv2.imread(str(ROOT / "lab8/test.jpg"))
        for _ in range(3):
            view = v.read(photo, "FACE1")
        self.assertIsNotNone(view.face)
        self.assertIsNone(v.read(np.zeros_like(photo), "FACE1").face)
        self.assertIsNone(v.dolls)

    def test_real_lab9_weights(self):
        v = Vision(arguments([]))
        sheet = cv2.imread(str(ROOT / "lab9/runs/train/yolov7-lab09/test_batch0_labels.jpg"))
        for photo, stage, expected in ((sheet[640:960, :186], "DOLL1", "snorlax"),
                                       (sheet[320:640, :186], "DOLL2", "ginger")):
            view = v.read(photo, stage)
            self.assertEqual(view.doll, expected)
            self.assertGreater(view.confidence, .35)

    def test_marker_pose_and_width(self):
        v = Vision(arguments([]))
        im = np.full((720, 960, 3), 255, np.uint8)
        generate = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
        im[201:480, 382:661] = generate(v.dictionary, 1, 279)[:, :, None]
        cv2.line(im, (521, 0), (521, 170), (0, 0, 0), 40)
        view = v.read(im, "LINE_START")
        self.assertAlmostEqual(view.markers[1].z, 50, delta=1)
        wall = Wall("snorlax", 50)
        wall.calibrate(view, view.markers[1].z)
        plan, z = wall.update(view)
        self.assertGreater(plan.rc[2], 0)
        self.assertAlmostEqual(z, 50, delta=3)

    def test_headless_record(self):
        results = Path(__file__).resolve().parent / "results"
        temp = results / ("test_" + uuid4().hex)
        temp.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, temp)
        clip = temp / "test.avi"
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 480))
        self.assertTrue(writer.isOpened())
        for _ in range(6):
            writer.write(np.full((480, 640, 3), 200, np.uint8))
        writer.release()
        main(["--dry-run", "--headless", "--source", str(clip), "--results", str(temp)])
        folder = next(temp.glob("*_final_v1"))
        with (folder/"telemetry.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(r["fb"] == "0" and r["mode"] == "DRY" for r in rows))
        output = cv2.VideoCapture(str(folder/"record.mp4"))
        ok, frame = output.read()
        output.release()
        self.assertTrue(ok)
        self.assertEqual(frame.shape[:2], (480, 1280))
        self.assertTrue(any((folder/"frames").glob("*.jpg")))


if __name__ == "__main__":
    unittest.main()
