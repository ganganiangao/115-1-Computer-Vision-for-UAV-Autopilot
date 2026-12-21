"""Final 期末賽道 (EAB06) 四階段全自動飛控程式 — v12 (針對 2026-12-21-2010_final_v11 分析：Stage 2 預判煞車防過衝 + 斜線限速 + 亂序假岔口過濾)

承繼 v11（2010 實飛 0 手動 90.1s 完賽，Stage 1/3/4 幾近完美：S3 6.6s 精準停於 M2=392cm 且鎖臉 108cm、S4 18.8s 零退讓零過衝），專攻 Stage 2 過彎慣性衝過頭問題：
1. [115px (~0.9s) 預判式轉角／岔口線性煞車 (`corner_brake=True`)] 根除 2010 `RIGHT->UP-LEFT`、`>` 與 `PEAK->DOWN` 衝出 140px：
   - 舊版僅在距岔口 `36px` (~0.3s) 或彎角 `66px` (~0.5s) 才降速，高速 `RC=28` 下慣性來不及煞車導致衝出並失線 3.5s
   - v12 提前 `115px` (~0.9s) 偵測前方轉角與合法三岔口，由 `Cruise=26` 平順線性減速至 `Slow=17`（近彎 <=36px 再降至 `15`），進彎貼線零衝出
2. [斜線專用巡航上限 (`22`) + 總合速度夾限 (`30`) + 法向限幅 (`15`)]：
   - 解決 2010 `F:1095` 斜線疊加法向修正暴衝 `UD=+35` 撞進頂棚失線問題，斜線穩健順滑不飄移
3. [亂序假岔口過濾 (`_is_fork_allowed_for_seg`)]：
   - 拒絕與當前賽段不符的岔口（如 2010 `F:715` 在 `Seg1` Marker 1 黑框誤鎖屬於 `Seg6` 的 `BASE -> LEFT`！）
4. [終點 Marker 2 進場預減速]：
   - `S7_LEFT_END` 遠見 Marker 2 (`|X|<=70cm`) 即降為 `Slow=17` 平順煞停入位，省去 2010 過衝 `X:+16cm` 的 `2.5s` 倒退回正
5. [v11 獨立完整保留]：`config_v11.py` 與 `wall_follower_v11.py` 已獨立封存並綁定給 `final_v11_rec.py`

用法範例：
    conda activate uav
    python final_autopilot/final_v12_rec.py --exp final_v12_run1
    python final_autopilot/final_v12_rec.py --exp stage2_test --start-state 5 --route gingerbread

快捷鍵：
  [1] 起飛   [2] 降落   [3] 急停鎖定懸停   [g] 恢復自動   [t] 地面模擬(Dry-Run)
  [k] 暫停/恢復錄影   [r] 重置任務回 Stage 1   [n/b] 跳下一/上一個子狀態
  [7] Stage 1 起點   [8] Stage 1 降高掃娃娃/Marker 1   [9] Stage 3 後退   [0] Stage 4 轉 90°
  [o] 手動鎖定卡比獸 (Snorlax)   [p] 手動鎖定薑餅人 (gingerbread man)   [m] 標記人工介入(翻轉/接住)
  [5] 查高度/ToF/Yaw   [6] 查電量/溫度/姿態健康   [w/s/a/d/x/z/c/v] 手動微調   [ESC] 同步急降
"""

import argparse
import logging
import math
import os
import sys
import threading
import time
from typing import List, Optional, Tuple

import cv2
import cv2.aruco as aruco
import numpy as np
from djitellopy import Tello

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

try:
    from . import config_v12 as cfg
    from .doll_detector import AsyncDollDetector
    from .face_detector import FaceDetector
    from .final_recorder import FinalDebugRecorder
    from .tello_cmd import TelloCommandLink
    from .wall_follower_v12 import (
        AstraLineFollower,
        centerlines,
        estimate_line_width,
        extract_markers_2d,
        get_fork_arms_for_route,
        make_work_mask,
        preprocess_wall_line,
    )
except ImportError:
    import config_v12 as cfg
    from doll_detector import AsyncDollDetector
    from face_detector import FaceDetector
    from final_recorder import FinalDebugRecorder
    from tello_cmd import TelloCommandLink
    from wall_follower_v12 import (
        AstraLineFollower,
        centerlines,
        estimate_line_width,
        extract_markers_2d,
        get_fork_arms_for_route,
        make_work_mask,
        preprocess_wall_line,
    )

logging.getLogger("djitellopy").setLevel(logging.WARNING)

# ==========================================
# 四階段子狀態定義（對齊最新 Final Lab11 (1).pdf）
# ==========================================
S1_SEARCH_FACE = 0        # Stage 1: 前進並以 Lab8 偵測人臉
S1_CLIMB_BOARD = 1        # Stage 1: 快速爬升至 200cm 安全越過白板
S1_CROSS_BOARD = 2        # Stage 1: 高空前進並透過 ToF 驟降/回升確認越過白板
S1_DESCEND_SCAN_DOLL = 3  # Stage 1: 過板後優先降高至 ToF≈100cm、Z≈135cm 清楚辨識下方娃娃
S1_ALIGN_M1 = 4           # Stage 1->2: 鎖定路線後以 Y-優先 3D 對齊 Marker 1
S2_WALL_TRACK = 5         # Stage 2: 依娃娃路線追蹤牆上黑線 (Marker 1 -> Marker 2)
S2_ALIGN_M2 = 6           # Stage 2->3: 3D 對齊終點 Marker 2（不降落）
S3_BACKUP_FACE = 7        # Stage 3: 持續後退 (~300cm) 飛越桌子並看到桌後人臉
S4_ROTATE_90 = 8          # Stage 4: 順時針右轉 90°（維持高度方便搜尋板前 Marker 3）
S4_ALIGN_M3 = 9           # Stage 4: 偵測並對齊板子前方 Marker 3（X/Z/Yaw 對準）
S4_DESCEND_BOARD = 10     # Stage 4: 對齊 Marker 3 後下降至低空 ToF<=55cm 準備鑽板子
S4_UNDER_BOARD = 11       # Stage 4: 低空前進鑽過板子下方
S4_DETECT_DOLL = 12       # Stage 4: 辨識第四段娃娃（卡比獸=左 / 薑餅人=右）
S4_CLIMB_SCAN_M4 = 13     # Stage 4: 快速垂直上升至 145cm 一次看雙 Marker 4（嚴禁轉向）
S4_APPROACH_M4 = 14       # Stage 4: 純左右橫移鎖定目標側 Marker 4 並 3D 對齊降落
MISSION_DONE = 15         # 降落完成

STATE_NAMES = {
    S1_SEARCH_FACE: "S1_SEARCH_FACE",
    S1_CLIMB_BOARD: "S1_CLIMB_BOARD",
    S1_CROSS_BOARD: "S1_CROSS_BOARD",
    S1_DESCEND_SCAN_DOLL: "S1_DESCEND_SCAN_DOLL",
    S1_ALIGN_M1: "S1_ALIGN_M1",
    S2_WALL_TRACK: "S2_WALL_TRACK",
    S2_ALIGN_M2: "S2_ALIGN_M2",
    S3_BACKUP_FACE: "S3_BACKUP_FACE",
    S4_ROTATE_90: "S4_ROTATE_90",
    S4_ALIGN_M3: "S4_ALIGN_M3",
    S4_DESCEND_BOARD: "S4_DESCEND_BOARD",
    S4_UNDER_BOARD: "S4_UNDER_BOARD",
    S4_DETECT_DOLL: "S4_DETECT_DOLL",
    S4_CLIMB_SCAN_M4: "S4_CLIMB_SCAN_M4",
    S4_APPROACH_M4: "S4_APPROACH_M4",
    MISSION_DONE: "MISSION_DONE",
}

ARUCO_ACTIVE_STATES = {
    S1_CROSS_BOARD,
    S1_DESCEND_SCAN_DOLL,
    S1_ALIGN_M1,
    S2_WALL_TRACK,
    S2_ALIGN_M2,
    S3_BACKUP_FACE,
    S4_ROTATE_90,
    S4_ALIGN_M3,
    S4_DETECT_DOLL,
    S4_CLIMB_SCAN_M4,
    S4_APPROACH_M4,
}


def state_to_stage(state: int) -> int:
    if state <= S1_ALIGN_M1:
        return 1
    if state <= S2_ALIGN_M2:
        return 2
    if state <= S3_BACKUP_FACE:
        return 3
    return 4


def wrap_deg(angle: float) -> float:
    return ((angle + 180.0) % 360.0) - 180.0


def safe_get(func, default=0):
    try:
        return func()
    except Exception:
        return default


# ==========================================
# PID 與 ArUco 多 Marker 工具
# ==========================================
class SimplePID:
    """ArUco 3D 對齊與偏航旋轉 PID（克服 Tello 死區 + D 阻尼防超調）。"""

    def __init__(self, kp, ki, kd, min_output=0, max_output=25, deadband=3.0, integral_limit=50.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.min_output = min_output
        self.max_output = max_output
        self.deadband = deadband
        self.integral_limit = integral_limit
        self.prev_error = None
        self.integral = 0.0
        self.prev_time = None

    def reset(self):
        self.prev_error = None
        self.integral = 0.0
        self.prev_time = None

    def update(self, error, custom_max=None):
        now = time.time()
        if self.prev_time is None or self.prev_error is None:
            dt = 0.033
            derivative = 0.0
        else:
            raw_dt = now - self.prev_time
            if raw_dt > 0.5 or raw_dt <= 0.0:
                dt = 0.033
                derivative = 0.0
            else:
                dt = max(0.005, raw_dt)
                derivative = (error - self.prev_error) / dt

        self.prev_error = error
        self.prev_time = now

        if abs(error) <= self.deadband:
            return 0

        if self.ki != 0.0:
            self.integral = max(
                -self.integral_limit,
                min(self.integral_limit, self.integral + error * dt),
            )
        output = (self.kp * error) + (self.ki * self.integral) + (self.kd * derivative)

        if self.min_output > 0:
            if 0 < output < self.min_output:
                output = self.min_output
            elif -self.min_output < output < 0:
                output = -self.min_output

        max_lim = custom_max if custom_max is not None else self.max_output
        return int(max(-max_lim, min(max_lim, round(output))))


def make_aruco_params():
    if hasattr(aruco, "DetectorParameters_create"):
        return aruco.DetectorParameters_create()
    return aruco.DetectorParameters()


def draw_aruco_axis(frame, intrinsic, distortion, rvec, tvec, length=10):
    if hasattr(aruco, "drawAxis"):
        aruco.drawAxis(frame, intrinsic, distortion, rvec, tvec, length)
    elif hasattr(cv2, "drawFrameAxes"):
        cv2.drawFrameAxes(frame, intrinsic, distortion, rvec, tvec, length)


def load_tello_calibration(path: str = cfg.CALIB_XML):
    if not os.path.exists(path):
        return None, None
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    intrinsic = fs.getNode("intrinsic").mat()
    distortion = fs.getNode("distortion").mat()
    fs.release()
    if intrinsic is not None and distortion is not None:
        print(f"[CALIB] Loaded Tello calibration from: {path}")
        return intrinsic.astype(np.float64), distortion.astype(np.float64)
    return None, None


def get_all_marker_poses(corners, ids, target_id, marker_length, intrinsic, distortion):
    results = []
    if ids is None or len(corners) == 0:
        return results
    flat_ids = ids.flatten()
    matches = np.where(flat_ids == target_id)[0]
    for m in matches:
        idx = int(m)
        rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(
            [corners[idx]], marker_length, intrinsic, distortion
        )
        rvec, tvec = rvecs[0][0], tvecs[0][0]
        x_err, y_err, dist = float(tvec[0]), float(-tvec[1]), float(tvec[2])
        R, _ = cv2.Rodrigues(rvec)
        z_prime = np.dot(R, np.array([0.0, 0.0, 1.0]))
        yaw_deg = math.degrees(math.atan2(z_prime[0], z_prime[2]))
        pts = corners[idx].reshape(4, 2)
        cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        results.append(
            {
                "idx": idx,
                "cx": cx,
                "cy": cy,
                "rvec": rvec,
                "tvec": tvec,
                "x_err": x_err,
                "y_err": y_err,
                "dist": dist,
                "yaw_deg": yaw_deg,
                "corner": corners[idx],
            }
        )
    return results


def select_marker_pose(corners, ids, target_id, marker_length, intrinsic, distortion, pick="closest"):
    poses = get_all_marker_poses(corners, ids, target_id, marker_length, intrinsic, distortion)
    if not poses:
        return None, 0
    if pick == "left":
        poses.sort(key=lambda p: p["cx"])
    elif pick == "right":
        poses.sort(key=lambda p: p["cx"], reverse=True)
    else:
        poses.sort(key=lambda p: p["dist"])
    return poses[0], len(poses)


def height_hold_rc(
    current_cm: float,
    target_cm: float,
    tol_cm: float = 8.0,
    kp: float = 0.75,
    min_rc: int = 13,
    max_rc: int = 24,
) -> int:
    """高度保持控制器（v2 提高 min_rc=13 徹底突破 Tello 垂直靜摩擦死區，不再卡在 UD=-9）。"""
    err = target_cm - current_cm
    if abs(err) <= tol_cm:
        return 0
    cmd = int(round(err * kp))
    if 0 <= cmd < min_rc and err > 0:
        cmd = min_rc
    elif -min_rc < cmd <= 0 and err < 0:
        cmd = -min_rc
    return int(max(-max_rc, min(max_rc, cmd)))


def baro_alt_over_obstacle(height_cm: int, tof_cm: int, baro_offset_cm: float = 0.0) -> float:
    """飛越桌子或障礙物上方時以校正後氣壓高度估計真實離地高度：
    - 障礙物只會讓 ToF 變小，絕不會讓 ToF 變大；因此當有效 ToF > corr_baro 時直接取 ToF。
    - 解決 1937 氣壓漂移 -55cm 導致 S4_CLIMB_SCAN_M4 看到雙 M4 (ToF=135cm) 仍誤判 Baro=80cm 狂衝至 183cm！
    """
    corr_baro = float(height_cm) + float(baro_offset_cm)
    if 25 < tof_cm < 350 and float(tof_cm) > corr_baro:
        return float(tof_cm)
    if corr_baro >= 25.0:
        return corr_baro
    return float(tof_cm if 0 < tof_cm < 450 else height_cm)


def safe_aruco_yaw_cmd(
    dist_cm: float,
    marker_yaw_diff: float,
    curr_yaw: float,
    imu_target_yaw: float,
    yaw_pid: SimplePID,
) -> int:
    """防止遠距 ArUco 平面 PnP 鏡像翻轉亂甩機頭（見 2113 F:3720..3920）：
    - Z > 130cm、|marker_yaw_diff| > 32°、或機身已偏離 IMU 目標 > 22° 時，一律改由 IMU 穩定向前。
    - 僅於近距 Z <= 130cm 且數值合理時交由 Marker yaw_pid 微調（限幅 ±15）。
    """
    imu_err = wrap_deg(imu_target_yaw - curr_yaw)
    if (
        dist_cm > cfg.ARUCO_YAW_USE_DIST_CM
        or abs(marker_yaw_diff) > cfg.ARUCO_YAW_MAX_FLIP_DEG
        or abs(imu_err) > cfg.ARUCO_YAW_IMU_GUARD_DEG
    ):
        yaw_pid.reset()
        return int(max(-20, min(20, round(imu_err * cfg.YAW_HOLD_KP))))
    return yaw_pid.update(marker_yaw_diff, custom_max=cfg.ARUCO_YAW_MAX_RC)


# ==========================================
# 全域狀態物件
# ==========================================
class MissionContext:
    def __init__(self, start_state: int = S1_SEARCH_FACE, preset_route: Optional[str] = None):
        self.is_flying = False
        self.is_busy_cmd = False
        self.land_requested = False
        self.dry_run = False
        self.manual_hold = False
        self.recording_on = True
        self.manual_cmd_until = 0.0

        self.selected_start_state = start_state
        self.preset_route = preset_route
        self.state = start_state
        self.state_enter_time = time.time()
        self.mission_start_time = 0.0
        self.track_start_time = 0.0

        self.start_yaw = 0.0
        self.wall_yaw = 0.0
        self.stage4_yaw = 90.0

        self.wall_route: Optional[str] = preset_route
        self.stage4_doll: Optional[str] = None
        self.land_side: Optional[str] = None

        self.confirm_counter = 0
        self.end_detect_counter = 0

        # Stage 1 過板 ToF 偵測與降高掃描娃娃紀錄
        self.s1_face_trig_dist_cm = 135.0
        self.board_tof_dipped = False
        self.board_dip_frames = 0
        self.board_cleared_frames = 0
        self.board_cleared_since: Optional[float] = None
        self.doll_scan_low_since: Optional[float] = None
        self.s1_yolo_active_since: Optional[float] = None
        self.s1_scan_reset_time = time.time()
        self.last_m1_x_err = 0.0
        self.last_m1_y_err = -20.0   # 預設 Marker 1 可能偏下方

        self.s3_face_seen_time: Optional[float] = None
        self.s3_table_dipped = False
        self.s3_table_cleared_frames = 0
        self.s3_table_cleared_ts: Optional[float] = None
        self.s3_m2_last_dist_cm = 0.0
        self.s3_m2_lost_frames = 0
        self.s3_m2_reach_frames = 0
        self.s3_m2_arrived_ts: Optional[float] = None

        self.s4_m3_align_dist_cm: Optional[float] = None
        self.s4_under_board_started = False
        self.s4_under_board_done = False
        self.s4_under_board_error: Optional[str] = None
        self.s4_under_board_move_cm = 0
        self.s4_doll_manual_lock = False
        self.s4_vantage_reached_ts: Optional[float] = None
        self.s4_lane_locked = False
        self.s4_shift_start: Optional[float] = None
        self.last_m4_dist_cm: Optional[float] = None
        self.last_m4_over_table = False

        self.last_lost_x_err = 0.0
        self.last_lost_y_err = 0.0
        self.lost_marker_frames = 0

        self.ref_line_width = cfg.LINE_WIDTH_DEFAULT_PX
        self.smooth_line_width = cfg.LINE_WIDTH_DEFAULT_PX

        # §6 手動介入按鍵與真正送出 RC 追蹤
        self.last_key, self.prev_key, self.prev_key_t = "", "", 0.0
        self.sent_rc = (0, 0, 0, 0)
        self.takeoff_error_msg = ""
        self.baro_offset_cm: Optional[float] = None

    def update_baro_offset(self, height_cm: int, tof_cm: int) -> float:
        """於開闊地上空即時估計氣壓高度偏置 (ToF - H)，自動拒收飛越桌/板/椅時的 ToF 驟降。"""
        if self.is_flying and not self.dry_run and 25 < tof_cm < 350:
            diff = float(tof_cm - height_cm)
            if self.baro_offset_cm is None:
                if height_cm >= 20:
                    self.baro_offset_cm = float(
                        np.clip(diff, cfg.V11_BARO_OFFSET_MIN_CM, cfg.V11_BARO_OFFSET_MAX_CM)
                    )
            elif diff >= self.baro_offset_cm:
                self.baro_offset_cm = float(
                    np.clip(
                        0.85 * self.baro_offset_cm + 0.15 * diff,
                        cfg.V11_BARO_OFFSET_MIN_CM,
                        cfg.V11_BARO_OFFSET_MAX_CM,
                    )
                )
            elif diff >= self.baro_offset_cm - cfg.V11_BARO_OBS_REJECT_CM:
                self.baro_offset_cm = float(
                    np.clip(
                        0.94 * self.baro_offset_cm + 0.06 * diff,
                        cfg.V11_BARO_OFFSET_MIN_CM,
                        cfg.V11_BARO_OFFSET_MAX_CM,
                    )
                )
        return self.baro_offset_cm if self.baro_offset_cm is not None else 0.0

    def enter_state(self, new_state: int, now: float, reason: str = ""):
        old_name = STATE_NAMES.get(self.state, str(self.state))
        new_name = STATE_NAMES.get(new_state, str(new_state))
        self.state = new_state
        self.state_enter_time = now
        self.confirm_counter = 0
        self.end_detect_counter = 0
        self.lost_marker_frames = 0
        if new_state == S1_CROSS_BOARD:
            self.board_tof_dipped = False
            self.board_dip_frames = 0
            self.board_cleared_frames = 0
            self.board_cleared_since = None
        elif new_state == S1_DESCEND_SCAN_DOLL:
            self.doll_scan_low_since = None
            self.s1_yolo_active_since = None
            self.s1_scan_reset_time = now
        elif new_state == S3_BACKUP_FACE:
            self.s3_face_seen_time = None
            self.s3_table_dipped = False
            self.s3_table_cleared_frames = 0
            self.s3_table_cleared_ts = None
            self.s3_m2_last_dist_cm = 0.0
            self.s3_m2_lost_frames = 0
            self.s3_m2_reach_frames = 0
            self.s3_m2_arrived_ts = None
        elif new_state == S4_ALIGN_M3:
            self.s4_m3_align_dist_cm = None
        elif new_state == S4_UNDER_BOARD:
            self.s4_under_board_started = False
            self.s4_under_board_done = False
            self.s4_under_board_error = None
            self.s4_under_board_move_cm = 0
            self.s4_doll_manual_lock = False
        elif new_state == S4_CLIMB_SCAN_M4:
            self.s4_vantage_reached_ts = None
            self.s4_lane_locked = False
        elif new_state == S4_APPROACH_M4:
            self.s4_lane_locked = False
            self.s4_shift_start = None
            self.last_m4_dist_cm = None
            self.last_m4_over_table = False
        print(f"\n[TRANSITION] {old_name} -> {new_name}" + (f" | {reason}" if reason else ""))

    def reset(
        self,
        follower: AstraLineFollower,
        aruco_pids: list,
        face_det: FaceDetector,
        doll_det: AsyncDollDetector,
        start_state: Optional[int] = None,
        keep_preset_route: bool = True,
    ):
        now = time.time()
        self.state = self.selected_start_state if start_state is None else start_state
        self.state_enter_time = now
        self.track_start_time = now
        self.confirm_counter = 0
        self.end_detect_counter = 0
        self.s1_face_trig_dist_cm = 135.0
        self.board_tof_dipped = False
        self.board_dip_frames = 0
        self.board_cleared_frames = 0
        self.board_cleared_since = None
        self.doll_scan_low_since = None
        self.s1_yolo_active_since = None
        self.s1_scan_reset_time = now
        self.last_m1_x_err = 0.0
        self.last_m1_y_err = -20.0
        self.s3_face_seen_time = None
        self.s3_table_dipped = False
        self.s3_table_cleared_frames = 0
        self.s3_table_cleared_ts = None
        self.s3_m2_last_dist_cm = 0.0
        self.s3_m2_lost_frames = 0
        self.s3_m2_reach_frames = 0
        self.s3_m2_arrived_ts = None
        self.s4_m3_align_dist_cm = None
        self.s4_under_board_started = False
        self.s4_under_board_done = False
        self.s4_under_board_error = None
        self.s4_under_board_move_cm = 0
        self.s4_vantage_reached_ts = None
        self.s4_lane_locked = False
        self.s4_shift_start = None
        self.last_m4_dist_cm = None
        self.last_m4_over_table = False
        self.last_lost_x_err = 0.0
        self.last_lost_y_err = 0.0
        self.lost_marker_frames = 0
        self.ref_line_width = cfg.LINE_WIDTH_DEFAULT_PX
        self.smooth_line_width = cfg.LINE_WIDTH_DEFAULT_PX
        self.wall_route = self.preset_route if keep_preset_route else None
        self.stage4_doll = None
        self.land_side = None
        self.s4_doll_manual_lock = False
        self.baro_offset_cm = None

        follower.reset()
        face_det.reset()
        doll_det.reset_votes()
        for p in aruco_pids:
            p.reset()


def reset_all_pids(aruco_pids, follower):
    for p in aruco_pids:
        p.reset()
    follower.interrupt()


# ==========================================
# 安全起降、Tello 健康診斷與鍵盤操作
# ==========================================
def format_tello_health(drone) -> str:
    """回傳 Tello 完整感測器健康資訊，便於排錯起飛拒絕 ('error') 的硬體原因。"""
    st = safe_get(drone.get_current_state, {}) or {}
    if isinstance(st, dict) and st:
        bat = st.get("bat", safe_get(drone.get_battery, "?"))
        tl = st.get("templ", "?")
        th = st.get("temph", "?")
        pitch = st.get("pitch", "?")
        roll = st.get("roll", "?")
        yaw = st.get("yaw", "?")
        tof = st.get("tof", "?")
        h = st.get("h", "?")
        return f"Bat={bat}% Temp={tl}~{th}°C Pitch={pitch}° Roll={roll}° Yaw={yaw}° H={h}cm ToF={tof}cm"
    return (
        f"Bat={safe_get(drone.get_battery)}% Temp={safe_get(drone.get_temperature)}°C "
        f"H={safe_get(drone.get_height)}cm ToF={safe_get(drone.get_distance_tof)}cm Yaw={safe_get(drone.get_yaw)}°"
    )


def diagnose_takeoff_failure(drone):
    """起飛遭 Tello 韌體回傳 'error' 時，輸出詳細診斷建議。"""
    st = safe_get(drone.get_current_state, {}) or {}
    print(f"[DIAG] Tello 狀態: {format_tello_health(drone)}")
    hints = []
    if isinstance(st, dict) and st:
        pitch = abs(float(st.get("pitch", 0) or 0))
        roll = abs(float(st.get("roll", 0) or 0))
        temph = float(st.get("temph", 0) or 0)
        bat = float(st.get("bat", 100) or 100)
        if pitch > 8 or roll > 8:
            hints.append(f"機身傾角過大或 IMU 異常 (pitch={st.get('pitch')}°, roll={st.get('roll')}°)，請放平或用手機 Tello App 做 IMU 校準")
        if temph >= 85:
            hints.append(f"主板高溫保護 (temph={temph}°C)，請散熱 1~2 分鐘再飛")
        if bat < 15:
            hints.append(f"電量過低 ({bat}%)，請更換電池")
    if not hints:
        hints.append("Tello 韌體主動拒絕起飛 (非電腦/程式問題)：請檢查 (1) 電池是否接觸不良或壓降，換另一顆電池測試 (2) 拔電池斷電 10 秒重開解除翻機保護 (3) 勿放於光滑無紋理桌面 (4) 開手機 Tello App 查看具體錯誤碼")
    for h in hints:
        print(f"[DIAG] -> {h}")


def async_takeoff(drone, ctx: MissionContext, follower, aruco_pids, face_det, doll_det, cmd_link: Optional[TelloCommandLink] = None):
    if ctx.is_busy_cmd or ctx.is_flying:
        print(f"[WARN] 忽略起飛指令 (is_busy_cmd={ctx.is_busy_cmd}, is_flying={ctx.is_flying})")
        return
    ctx.is_busy_cmd = True
    ctx.land_requested = False
    ctx.takeoff_error_msg = ""
    link = cmd_link or TelloCommandLink(drone)
    try:
        ctx.manual_hold = False
        # §3.5 保留起飛前按 [o]/[p] 指定的路線與降落側（依起飛狀態決定是否套用）
        saved = (ctx.wall_route, ctx.stage4_doll, ctx.land_side)
        ctx.reset(follower, aruco_pids, face_det, doll_det, start_state=ctx.selected_start_state)
        if ctx.state >= S1_ALIGN_M1:                 # 已經過了辨識娃娃①的狀態
            ctx.wall_route = saved[0] or ctx.preset_route
        if ctx.state >= S4_CLIMB_SCAN_M4:            # 已經過了辨識娃娃②的狀態
            ctx.stage4_doll, ctx.land_side = saved[1], saved[2]
        print(f"[CMD] 發送 takeoff 指令中... ({link.format_health()})")
        ok, hud_msg, raw_resp = link.safe_takeoff()
        if not ok:
            ctx.is_flying = False
            ctx.takeoff_error_msg = hud_msg
            print(f"[Takeoff Error] takeoff 未起飛 (raw='{raw_resp}') | {hud_msg}")
            return
        curr_yaw = float(safe_get(drone.get_yaw, 0))
        ctx.start_yaw = curr_yaw
        ctx.wall_yaw = curr_yaw
        # 若直接起飛於 S4_ALIGN_M3 之後（已面向第四段板子），不可再加 +90° 以免起飛就往右亂轉！
        ctx.stage4_yaw = curr_yaw if ctx.state >= S4_ALIGN_M3 else wrap_deg(curr_yaw + cfg.S4_TURN_DEG)
        ctx.mission_start_time = time.time()
        ctx.state_enter_time = ctx.mission_start_time
        ctx.track_start_time = ctx.mission_start_time
        ctx.is_flying = True
        ctx.takeoff_error_msg = ""
        print(
            f"[INFO] Takeoff complete | StartState={STATE_NAMES[ctx.state]} | "
            f"Wall={ctx.wall_route or '?'} | S4={ctx.stage4_doll or '?'}({ctx.land_side or '?'}) | "
            f"Height={safe_get(drone.get_height)}cm | ToF={safe_get(drone.get_distance_tof)}cm | Yaw={curr_yaw:.1f}°"
        )
        # v7: 若起飛途中操作者已按 [2] 緊急取消，起飛完成瞬間立刻降落，不衝進任務（解決 1837 狂按 [2] 被擋）
        if ctx.land_requested:
            ctx.manual_hold = True
            print("[INFO] 偵測到起飛期間已請求降落，立即執行自動降落...")
            landed, _ = link.safe_land()
            if landed:
                ctx.is_flying = False
            ctx.land_requested = False
            print("[INFO] Deferred Land complete")
    except Exception as e:
        ctx.is_flying = False
        ctx.takeoff_error_msg = f"Takeoff Exception: {e}"
        print(f"[Takeoff Error] {e}")
        diagnose_takeoff_failure(drone)
    finally:
        ctx.is_busy_cmd = False


def async_move_forward_under_board(drone, ctx: MissionContext, dist_cm: int, cmd_link: Optional[TelloCommandLink] = None):
    """§2.3 使用 Tello SDK 單次定距移動穿過板子 B（清舊回應、不重試），確保機身完全離開板後。"""
    dist_cm = int(max(20, min(500, round(dist_cm))))
    ctx.is_busy_cmd = True
    link = cmd_link or TelloCommandLink(drone)
    try:
        print(f"[CMD] 發送 SDK move_forward({dist_cm}cm) 穿過板子 B 下方...")
        ok, resp = link.safe_move_forward(dist_cm)
        link.send_rc_zero()
        if ok:
            ctx.s4_under_board_done = True
            print(f"[INFO] SDK move_forward({dist_cm}cm) 完成！機身已完全穿過板子 B。")
        else:
            ctx.s4_under_board_error = resp
            ctx.manual_hold = True
            print(f"[ERROR] SDK move_forward({dist_cm}cm) 失敗: {resp} -> 已鎖定懸停保護，嚴禁撞板上升！")
    except Exception as e:
        ctx.s4_under_board_error = str(e)
        ctx.manual_hold = True
        link.send_rc_zero()
        print(f"[ERROR] SDK move_forward({dist_cm}cm) 失敗: {e} -> 已鎖定懸停保護，嚴禁撞板上升！")
    finally:
        ctx.is_busy_cmd = False


def async_land(drone, ctx: MissionContext, cmd_link: Optional[TelloCommandLink] = None):
    if ctx.is_busy_cmd:
        if not ctx.land_requested:
            ctx.land_requested = True
            ctx.manual_hold = True
            print("[WARN] 指令執行中 (is_busy_cmd=True)，已排程完成後立即自動降落！")
        return
    ctx.is_busy_cmd = True
    ctx.manual_hold = True
    ctx.land_requested = False
    link = cmd_link or TelloCommandLink(drone)
    try:
        print("[CMD] 發送 land 指令中...")
        landed, resp = link.safe_land()
        if landed:
            ctx.is_flying = False
            if ctx.mission_start_time > 0:
                total_t = time.time() - ctx.mission_start_time
                print(f"[INFO] Land complete | Total flight time: {total_t:.1f}s")
            else:
                print("[INFO] Land complete")
        else:
            print(f"[Land Error] land 回應異常: {resp}")
    except Exception as e:
        print(f"[Land Error] {e}")
    finally:
        ctx.is_busy_cmd = False


def sync_emergency_land(drone, ctx: MissionContext, cmd_link: Optional[TelloCommandLink] = None):
    ctx.manual_hold = True
    ctx.land_requested = True
    link = cmd_link or TelloCommandLink(drone)
    try:
        link.send_rc_zero()
        time.sleep(0.15)
        airborne, _, _ = link.is_physically_airborne()
        if ctx.is_flying or airborne:
            print("[EMERGENCY] ESC 觸發同步急降...")
            link.safe_land()
            ctx.is_flying = False
    except Exception as e:
        print(f"[Emergency Land Error] {e}")


def async_sdk_refresh(ctx: MissionContext, cmd_link: TelloCommandLink):
    """[f] 地面強制重送 SDK command 並回報完整機況/序號，排除閒置斷線或殘留回應。"""
    if ctx.is_busy_cmd or ctx.is_flying:
        print("[WARN] 飛行中或指令忙碌中，略過 SDK 重連")
        return
    ctx.is_busy_cmd = True
    try:
        resp = cmd_link.ensure_sdk_ready()
        cmd_link.query_identity()
        ctx.takeoff_error_msg = ""
        print(f"[SDK] 手動重連 'command' -> '{resp}' | {cmd_link.format_health()}")
    except Exception as e:
        print(f"[SDK] 手動重連失敗: {e}")
    finally:
        ctx.is_busy_cmd = False


MOVE_KEYS = {
    "w": "前進", "s": "後退", "a": "左移", "d": "右移",
    "x": "上升", "z": "下降", "c": "右轉", "v": "左轉",
}
OTHER_KEYS = {
    "1": "起飛", "2": "降落", "3": "急停懸停", "g": "恢復自動",
    "t": "切換模擬", "k": "切換錄影", "r": "重置任務", "f": "SDK重連診斷",
    "n": "下一個狀態", "b": "上一個狀態",
    "7": "跳Stage1", "8": "跳S1掃娃娃", "9": "跳Stage3", "0": "跳Stage4",
    "o": "指定卡比獸", "p": "指定薑餅人",
    "5": "查姿態", "6": "查電量",
    "m": "人工介入(翻轉/接住)", "\x1b": "ESC 緊急降落",
}


def log_key(ctx: MissionContext, recorder: FinalDebugRecorder, key: int):
    """§6 記錄手動按鍵；按住移動鍵不放時，0.5 秒內只印一次。"""
    ch = chr(key).lower() if 0 <= key <= 255 else ""
    now = time.time()
    ctx.last_key = ch if (ch and ch.isprintable()) else ("ESC" if key == 27 else f"0x{key:02x}")
    repeated = ch in MOVE_KEYS and ch == ctx.prev_key and (now - ctx.prev_key_t) < 0.5
    ctx.prev_key, ctx.prev_key_t = ch, now
    if repeated:
        return
    name = MOVE_KEYS.get(ch) or OTHER_KEYS.get(ch) or "其他"
    st_name = STATE_NAMES.get(ctx.state, str(ctx.state))
    print(f"[KEY] F:{recorder.frame_idx} {ctx.last_key} = {name} | 狀態 {st_name}")
    recorder.manual_events.append((recorder.frame_idx, ctx.last_key, name, st_name))


def track_sent_rc(drone, ctx: MissionContext):
    """§6 包住 send_rc_control，記下真正送出的 RC。"""
    original = drone.send_rc_control

    def send(lr, fb, ud, yaw):
        ctx.sent_rc = (int(lr), int(fb), int(ud), int(yaw))
        return original(lr, fb, ud, yaw)

    drone.send_rc_control = send


def handle_keyboard(drone, key, ctx: MissionContext, follower, aruco_pids, face_det, doll_det, cmd_link: Optional[TelloCommandLink] = None):
    fb_speed = 40
    lf_speed = 40
    ud_speed = 45
    yaw_spd = 45
    now = time.time()

    if key == ord("1"):
        threading.Thread(
            target=async_takeoff,
            args=(drone, ctx, follower, aruco_pids, face_det, doll_det, cmd_link),
            daemon=True,
        ).start()
    elif key == ord("2"):
        threading.Thread(target=async_land, args=(drone, ctx, cmd_link), daemon=True).start()
    elif key == ord("f"):
        if cmd_link is not None:
            threading.Thread(target=async_sdk_refresh, args=(ctx, cmd_link), daemon=True).start()
    elif key == ord("3"):
        ctx.manual_hold = True
        ctx.manual_cmd_until = 0.0
        drone.send_rc_control(0, 0, 0, 0)
        follower.interrupt()
        print("[MANUAL] Emergency Hover Locked (RC=0,0,0,0) | Press [g] to Resume or [2] Land")
    elif key == ord("m"):
        ctx.manual_hold = True
        ctx.manual_cmd_until = 0.0
        drone.send_rc_control(0, 0, 0, 0)
        follower.interrupt()
        print("[MANUAL] 已標記人工介入(翻轉/接住)並鎖定懸停，請按 [ESC] 結束或 [g] 恢復")
    elif key == ord("g"):
        if ctx.manual_hold:
            ctx.manual_hold = False
            reset_all_pids(aruco_pids, follower)
            print("[INFO] Resumed automatic control")
    elif key == ord("t"):
        ctx.dry_run = not ctx.dry_run
        ctx.manual_hold = False
        curr_yaw = float(safe_get(drone.get_yaw, 0))
        ctx.start_yaw = curr_yaw
        ctx.wall_yaw = curr_yaw
        saved = (ctx.wall_route, ctx.stage4_doll, ctx.land_side)
        ctx.reset(follower, aruco_pids, face_det, doll_det, start_state=ctx.selected_start_state)
        if ctx.state >= S1_ALIGN_M1:
            ctx.wall_route = saved[0] or ctx.preset_route
        if ctx.state >= S4_CLIMB_SCAN_M4:
            ctx.stage4_doll, ctx.land_side = saved[1], saved[2]
        ctx.stage4_yaw = curr_yaw if ctx.state >= S4_ALIGN_M3 else wrap_deg(curr_yaw + cfg.S4_TURN_DEG)
        print(
            f"\n[TEST] 地面模擬模式 (Dry-Run): {'開啟' if ctx.dry_run else '關閉'} "
            f"| StartState={STATE_NAMES[ctx.state]} | Wall={ctx.wall_route or '?'} | S4={ctx.land_side or '?'}\n"
        )
    elif key == ord("k"):
        ctx.recording_on = not ctx.recording_on
        print(f"[REC] 除錯錄影: {'開啟' if ctx.recording_on else '暫停'}")
    elif key == ord("r"):
        ctx.manual_hold = False
        ctx.selected_start_state = S1_SEARCH_FACE
        ctx.reset(follower, aruco_pids, face_det, doll_det, start_state=S1_SEARCH_FACE)
        print("[INFO] Reset mission to S1_SEARCH_FACE")
    elif key == ord("n"):
        # §2.1 飛行中禁止按 [n] 進入 MISSION_DONE
        max_st = S4_APPROACH_M4 if ctx.is_flying else MISSION_DONE
        nxt = min(max_st, ctx.state + 1)
        if nxt == ctx.state:
            print("[WARN] 飛行中禁止按 [n] 進入 MISSION_DONE（請按 [2] 降落或 [3] 懸停）")
            return
        reset_all_pids(aruco_pids, follower)
        curr_yaw = float(safe_get(drone.get_yaw, 0))
        if nxt == S1_DESCEND_SCAN_DOLL:
            ctx.wall_route = None
            doll_det.reset_votes()
            print("[INFO] 進入 S1 掃描娃娃：已清除 wall_route 並重置 YOLO 投票")
        elif nxt == S2_WALL_TRACK:
            if ctx.wall_route is None:
                ctx.wall_route = "snorlax"
                print("[WARN] 尚未鎖定娃娃路線，暫預設 snorlax (按 [p] 可切 gingerbread)")
            follower.reset()
            ctx.track_start_time = now
            ctx.wall_yaw = curr_yaw
        elif nxt == S4_ROTATE_90:
            ctx.wall_yaw = curr_yaw
            ctx.stage4_yaw = wrap_deg(ctx.wall_yaw + cfg.S4_TURN_DEG)
        elif nxt >= S4_ALIGN_M3:
            # 手動跳入 S4_ALIGN_M3 之後任一狀態：飛機已面向第四段，鎖定當前航向絕不誤加 +90°！
            ctx.stage4_yaw = curr_yaw
            if nxt in (S4_UNDER_BOARD, S4_DETECT_DOLL):
                ctx.stage4_doll = None
                ctx.land_side = None
                doll_det.reset_votes()
                print("[INFO] 進入 S4 掃描娃娃：已清除 stage4_doll 並鎖定當前航向 stage4_yaw")
        ctx.selected_start_state = nxt
        ctx.enter_state(nxt, now, "Manual [n]")
    elif key == ord("b"):
        prv = max(S1_SEARCH_FACE, ctx.state - 1)
        reset_all_pids(aruco_pids, follower)
        curr_yaw = float(safe_get(drone.get_yaw, 0))
        if prv == S1_DESCEND_SCAN_DOLL:
            ctx.wall_route = None
            doll_det.reset_votes()
            print("[INFO] 退回 S1 掃描娃娃：已清除 wall_route 並重置 YOLO 投票")
        elif prv >= S4_ALIGN_M3:
            ctx.stage4_yaw = curr_yaw
            if prv in (S4_UNDER_BOARD, S4_DETECT_DOLL):
                ctx.stage4_doll = None
                ctx.land_side = None
                doll_det.reset_votes()
                print("[INFO] 退回 S4 掃描娃娃：已清除 stage4_doll 並鎖定當前航向 stage4_yaw")
        ctx.selected_start_state = prv
        ctx.enter_state(prv, now, "Manual [b]")
    elif key in (ord("7"), ord("8"), ord("9"), ord("0")):
        stage_map = {
            ord("7"): S1_SEARCH_FACE,
            ord("8"): S1_DESCEND_SCAN_DOLL,
            ord("9"): S3_BACKUP_FACE,
            ord("0"): S4_ROTATE_90,
        }
        target_st = stage_map[key]
        ctx.selected_start_state = target_st
        reset_all_pids(aruco_pids, follower)
        face_det.reset()
        doll_det.reset_votes()
        if target_st in (S1_SEARCH_FACE, S1_DESCEND_SCAN_DOLL):
            ctx.wall_route = None
        if target_st == S4_ROTATE_90:
            ctx.stage4_doll = None
            ctx.land_side = None
            ctx.s4_doll_manual_lock = False
        curr_yaw = float(safe_get(drone.get_yaw, 0))
        ctx.start_yaw = curr_yaw
        ctx.wall_yaw = curr_yaw
        ctx.stage4_yaw = wrap_deg(curr_yaw + cfg.S4_TURN_DEG)
        ctx.enter_state(target_st, now, f"Stage Hotkey [{chr(key)}]")
    elif key == ord("o"):
        if state_to_stage(ctx.state) <= 2:
            ctx.wall_route = "snorlax"
            print("[MANUAL] 手動鎖定牆面路線 = 卡比獸 (snorlax)")
        else:
            ctx.stage4_doll = "snorlax"
            ctx.land_side = "left"
            ctx.s4_doll_manual_lock = True
            print("[MANUAL] 手動鎖定第四段娃娃 = 卡比獸 (snorlax) -> 降落桌子左邊 (left Marker 4)")
    elif key == ord("p"):
        if state_to_stage(ctx.state) <= 2:
            ctx.wall_route = "gingerbread"
            print("[MANUAL] 手動鎖定牆面路線 = 薑餅人 (gingerbread)")
        else:
            ctx.stage4_doll = "gingerbread"
            ctx.land_side = "right"
            ctx.s4_doll_manual_lock = True
            print("[MANUAL] 手動鎖定第四段娃娃 = 薑餅人 (gingerbread) -> 降落桌子右邊 (right Marker 4)")
    elif key == ord("w"):
        ctx.manual_cmd_until = now + cfg.MANUAL_CMD_HOLD_S
        ctx.s1_scan_reset_time = now
        drone.send_rc_control(0, fb_speed, 0, 0)
    elif key == ord("s"):
        ctx.manual_cmd_until = now + cfg.MANUAL_CMD_HOLD_S
        ctx.s1_scan_reset_time = now
        drone.send_rc_control(0, -fb_speed, 0, 0)
    elif key == ord("a"):
        ctx.manual_cmd_until = now + cfg.MANUAL_CMD_HOLD_S
        ctx.s1_scan_reset_time = now
        drone.send_rc_control(-lf_speed, 0, 0, 0)
    elif key == ord("d"):
        ctx.manual_cmd_until = now + cfg.MANUAL_CMD_HOLD_S
        ctx.s1_scan_reset_time = now
        drone.send_rc_control(lf_speed, 0, 0, 0)
    elif key == ord("x"):
        ctx.manual_cmd_until = now + cfg.MANUAL_CMD_HOLD_S
        ctx.s1_scan_reset_time = now
        drone.send_rc_control(0, 0, ud_speed, 0)
    elif key == ord("z"):
        ctx.manual_cmd_until = now + cfg.MANUAL_CMD_HOLD_S
        ctx.s1_scan_reset_time = now
        drone.send_rc_control(0, 0, -ud_speed, 0)
    elif key == ord("c"):
        ctx.manual_cmd_until = now + cfg.MANUAL_CMD_HOLD_S
        drone.send_rc_control(0, 0, 0, yaw_spd)
    elif key == ord("v"):
        ctx.manual_cmd_until = now + cfg.MANUAL_CMD_HOLD_S
        drone.send_rc_control(0, 0, 0, -yaw_spd)
    elif key == ord("5"):
        print(
            f"[QUERY] Height:{safe_get(drone.get_height)}cm | "
            f"ToF:{safe_get(drone.get_distance_tof)}cm | Yaw:{safe_get(drone.get_yaw)}°"
        )
    elif key == ord("6"):
        print(f"[QUERY] {cmd_link.format_health() if cmd_link is not None else format_tello_health(drone)}")


# ==========================================
# 視覺化疊加與右側儀表板
# ==========================================
def draw_wall_overlay(display_frame, tracks, plan, work_scale, rc, center_only_off):
    h, w = display_frame.shape[:2]
    inv_scale = 1.0 / work_scale
    center = (w // 2, h // 2)

    def to_full(p):
        return (int(round(p[0] * inv_scale)), int(round(p[1] * inv_scale)))

    cv2.circle(display_frame, center, int(round(center_only_off * inv_scale)), (90, 90, 90), 1)

    for tr in tracks:
        pts = np.rint(tr.points * inv_scale).astype(np.int32)
        cv2.polylines(display_frame, [pts], False, (200, 120, 40), 1)
        for fi, _ in tr.forks:
            if 0 <= fi < len(tr.points):
                cv2.circle(display_frame, to_full(tr.points[fi]), 8, (0, 165, 255), 1)

    if plan is not None:
        if plan.path is not None:
            pts = np.rint(plan.path * inv_scale).astype(np.int32)
            cv2.polylines(display_frame, [pts], False, (25, 235, 55), 3)
        if plan.junction is not None:
            cv2.circle(display_frame, to_full(plan.junction), 16, (0, 220, 255), 3)
        if plan.anchor is not None:
            cv2.circle(display_frame, to_full(plan.anchor), 6, (255, 255, 255), -1)
        if plan.target is not None:
            cv2.circle(display_frame, to_full(plan.target), 8, (255, 0, 255), 2)

    cv2.drawMarker(display_frame, center, (0, 255, 0), cv2.MARKER_CROSS, 22, 2)
    lr, _, ud, _ = rc
    if lr or ud:
        tip = (center[0] + 5 * lr, center[1] - 5 * ud)
        cv2.arrowedLine(display_frame, center, tip, (255, 215, 0), 3, tipLength=0.25)


def build_dashboard_panel(
    ctx: MissionContext,
    mode_tag: str,
    status_text: str,
    faces,
    doll_dets,
    doll_votes,
    infer_ms: float,
    ids_seen: List[int],
    rc: Tuple[int, int, int, int],
    height_cm: int,
    tof_cm: int,
    curr_yaw: float,
    loop_fps: float = 0.0,
    yolo_every: int = cfg.YOLO_EVERY_N_FRAMES,
    face_every: int = cfg.FACE_EVERY_N_FRAMES,
    panel_w: int = 640,
    panel_h: int = 480,
) -> np.ndarray:
    panel = np.full((panel_h, panel_w, 3), 18, dtype=np.uint8)
    y = 56

    def put(txt, color=(230, 230, 230), scale=0.56, step=27):
        nonlocal y
        cv2.putText(panel, txt, (18, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        y += step

    st_name = STATE_NAMES.get(ctx.state, str(ctx.state))
    put(f"MODE: {mode_tag} | STG{state_to_stage(ctx.state)}:{st_name} | {loop_fps:.1f}FPS", (0, 255, 255), 0.54, 30)
    put(f"STATUS: {status_text[:58]}", (120, 255, 120), 0.49, 28)
    cv2.line(panel, (15, y - 10), (panel_w - 15, y - 10), (60, 60, 60), 1)

    put(f"WALL ROUTE (S2): {ctx.wall_route or 'PENDING'}", (255, 200, 80), 0.56, 26)
    put(
        f"STAGE4 DOLL    : {ctx.stage4_doll or 'PENDING'} -> LAND SIDE: {ctx.land_side or 'PENDING'}",
        (255, 180, 120), 0.54, 28,
    )
    yolo_fps_str = f"{1000.0 / infer_ms:.1f}FPS" if infer_ms > 0.1 else "--"
    put(
        f"YOLO (1/{yolo_every}f)   : Snorlax={doll_votes.get('snorlax', 0)}/{cfg.DOLL_CONFIRM_HITS}  "
        f"Ginger={doll_votes.get('gingerbread', 0)}/{cfg.DOLL_CONFIRM_HITS}  ({infer_ms:.0f}ms/{yolo_fps_str})",
        (200, 220, 255), 0.48, 26,
    )
    if doll_dets:
        top = doll_dets[0]
        put(f"YOLO TOP BOX   : {top.raw_name} conf={top.conf:.2f} {top.xyxy}", (120, 230, 255), 0.48, 25)
    else:
        put("YOLO TOP BOX   : (none)", (130, 130, 130), 0.48, 25)

    cv2.line(panel, (15, y - 8), (panel_w - 15, y - 8), (60, 60, 60), 1)
    if faces:
        f0 = faces[0]
        put(
            f"FACE (1/{face_every}f)   : dist={f0.dist_cm:.1f}cm  cx={f0.cx:.0f}  hits={f0.hits}",
            (80, 255, 80), 0.52, 26,
        )
    else:
        put(f"FACE (1/{face_every}f)   : (none)", (130, 130, 130), 0.50, 26)

    put(f"ARUCO IDs SEEN : {ids_seen}", (255, 230, 100), 0.54, 26)
    put(
        f"POSE / HEIGHT  : H={height_cm}cm  ToF={tof_cm}cm  Yaw={curr_yaw:.0f}deg",
        (220, 220, 220), 0.54, 26,
    )
    put(
        f"YAW TARGETS    : start={ctx.start_yaw:.0f}  wall={ctx.wall_yaw:.0f}  s4={ctx.stage4_yaw:.0f}",
        (190, 190, 190), 0.50, 26,
    )
    lr, fb, ud, yaw = rc
    put(f"RC OUTPUT      : LR={lr:+d}  FB={fb:+d}  UD={ud:+d}  YAW={yaw:+d}", (0, 230, 255), 0.56, 26)
    if ctx.takeoff_error_msg:
        put(f"TAKEOFF ERR    : {ctx.takeoff_error_msg[:54]}", (80, 90, 255), 0.45, 22)
    put("HOTKEYS: [1]TO [2]LND [3]HLD [g]GO [f]SDK [m]INTV [t]DRY [o/p]DOLL", (150, 150, 150), 0.42, 22)
    return panel


# ==========================================
# 主程式
# ==========================================
def parse_args():
    ap = argparse.ArgumentParser(description="Final Course (EAB06) Autopilot v12")
    ap.add_argument("--exp", type=str, default="final_v12", help="實驗名稱（輸出至 results/YYYY-MM-DD-HHMM_<exp>/）")
    ap.add_argument(
        "--start-state",
        type=int,
        default=S1_SEARCH_FACE,
        choices=list(STATE_NAMES.keys()),
        help="起始子狀態 (0=S1起點, 3=降高掃娃娃, 4=對齊Marker1, 7=S3後退, 8=S4右轉90度, 9=對齊Marker3)",
    )
    ap.add_argument(
        "--route",
        type=str,
        default=None,
        choices=["snorlax", "gingerbread"],
        help="選用：預先指定第二段牆面路線（方便單獨測試 Stage 2）",
    )
    ap.add_argument("--yolo-size", type=int, default=cfg.YOLO_IMG_SIZE, help="YOLOv7 推論輸入尺寸 (預設 640)")
    ap.add_argument("--conf", type=float, default=cfg.YOLO_CONF_THRES, help="YOLOv7 共通預設信心門檻")
    ap.add_argument("--conf-snorlax", type=float, default=cfg.YOLO_CONF_SNORLAX, help="Snorlax (class 0) 專用門檻")
    ap.add_argument("--conf-ginger", type=float, default=cfg.YOLO_CONF_GINGER, help="gingerbread man (class 1) 專用門檻")
    ap.add_argument("--iou", type=float, default=cfg.YOLO_IOU_THRES, help="YOLOv7 NMS IoU 門檻 (預設 0.65)")
    ap.add_argument("--yolo-every", type=int, default=cfg.YOLO_EVERY_N_FRAMES, help="每幾幀才做一次 YOLOv7 娃娃推論 (預設 6)")
    ap.add_argument("--face-every", type=int, default=cfg.FACE_EVERY_N_FRAMES, help="每幾幀才做一次人臉辨識 (預設 2)")
    ap.add_argument("--no-yolo", action="store_true", help="停用 YOLOv7（單測用）")
    return ap.parse_args()


def main():
    args = parse_args()
    recorder = FinalDebugRecorder(exp_name=args.exp, panel_w=640, panel_h=480, fps=25.0)

    intrinsic, distortion = load_tello_calibration(cfg.CALIB_XML)
    if intrinsic is None or distortion is None:
        print(f"[ERROR] 無法讀取無人機相機校正檔: {cfg.CALIB_XML}")
        recorder.close()
        return

    face_det = FaceDetector(
        intrinsic,
        distortion,
        cascade_path=cfg.HAAR_CASCADE_XML,
        every_n_frames=args.face_every,
        proc_scale=cfg.V10_FACE_PROC_SCALE,
        min_neighbors=cfg.V10_FACE_MIN_NEIGHBORS,
    )
    doll_det = AsyncDollDetector(
        weights_path=cfg.YOLO_WEIGHTS,
        yolo_repo_dir=cfg.YOLO_REPO_DIR,
        img_size=args.yolo_size,
        conf_thres=args.conf,
        conf_snorlax=args.conf_snorlax,
        conf_ginger=args.conf_ginger,
        iou_thres=args.iou,
        every_n_frames=args.yolo_every,
        enabled=not args.no_yolo,
    )

    # ArUco 3D 對齊 PID（v11 強化 x_pid 阻尼防對齊左右擺盪、提升轉向尾段最小出力）
    x_pid = SimplePID(kp=0.62, ki=0.0, kd=0.16, min_output=12, max_output=30, deadband=4.5)
    y_pid = SimplePID(kp=0.85, ki=0.0, kd=0.12, min_output=cfg.S4_Y_PID_MIN_RC, max_output=32, deadband=4.5)
    z_pid = SimplePID(kp=0.85, ki=0.0, kd=0.12, min_output=11, max_output=30, deadband=5.0)
    yaw_pid = SimplePID(kp=1.6, ki=0.0, kd=0.10, min_output=8, max_output=22, deadband=4.0)
    turn_yaw_pid = SimplePID(
        kp=1.7, ki=0.0, kd=0.12,
        min_output=cfg.V11_S4_YAW_MIN_RC, max_output=cfg.V11_S4_YAW_MAX_RC, deadband=cfg.S4_YAW_TOL_DEG,
    )
    aruco_pids = [x_pid, y_pid, z_pid, yaw_pid, turn_yaw_pid]

    follower = AstraLineFollower(start_id=cfg.ARUCO_ID_WALL_START, end_id=cfg.ARUCO_ID_WALL_END)
    ctx = MissionContext(start_state=args.start_state, preset_route=args.route)

    aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    aruco_params = make_aruco_params()

    cv2.namedWindow("Final v12 Tuning")
    cv2.createTrackbar("BlackThresh", "Final v12 Tuning", cfg.BLACK_THRESH, 150, lambda _: None)
    cv2.createTrackbar("MorphKernel", "Final v12 Tuning", cfg.MORPH_KERNEL, 21, lambda _: None)
    cv2.createTrackbar("CruiseSpd", "Final v12 Tuning", cfg.V12_CRUISE_RC, 34, lambda _: None)
    cv2.createTrackbar("SlowSpd", "Final v12 Tuning", cfg.V12_SLOW_RC, 26, lambda _: None)
    cv2.createTrackbar("OffsetTol", "Final v12 Tuning", cfg.V8_CENTER_ONLY_OFFSET, 130, lambda _: None)
    cv2.createTrackbar("ArUcoPad%", "Final v12 Tuning", cfg.ARUCO_PAD_PCT, 80, lambda _: None)
    cv2.createTrackbar("AdaptBin", "Final v12 Tuning", 0, 1, lambda _: None)
    cv2.createTrackbar("Kp x100", "Final v12 Tuning", round(100 * cfg.LINE_KP), 120, lambda _: None)
    cv2.createTrackbar("Ki x100", "Final v12 Tuning", round(100 * cfg.LINE_KI), 50, lambda _: None)
    cv2.createTrackbar("Kd x1000", "Final v12 Tuning", round(1000 * cfg.LINE_KD), 350, lambda _: None)

    drone = Tello()
    drone.connect()
    track_sent_rc(drone, ctx)
    cmd_link = TelloCommandLink(drone)
    cmd_link.query_identity()
    print("=" * 78)
    print(f"[SYSTEM] Tello Connected | {cmd_link.format_health()}")
    print(
        f"[FINAL v12] StartState={STATE_NAMES[ctx.state]} | BaroAutoCalib=ON | Face(scale={cfg.V10_FACE_PROC_SCALE},mn={cfg.V10_FACE_MIN_NEIGHBORS}) "
        f"| S2(C={cfg.V12_CRUISE_RC},Diag={cfg.V12_DIAG_CRUISE_RC},S={cfg.V12_SLOW_RC},Max={cfg.V12_MAX_TOTAL_RC},brake={cfg.V12_BRAKE_LOOKAHEAD_PX}px,dwell={cfg.V12_SEG_DWELL_SCALE:.2f}x) "
        f"| S3(bk={cfg.V11_S3_BACKUP_FAST_RC}->{cfg.V11_S3_BACKUP_SLOW_RC}@{cfg.V11_S3_DECEL_DIST_CM:.0f},stop={cfg.V11_S3_STOP_DIST_CM:.0f}) "
        f"| S4(yaw={cfg.V11_S4_YAW_MIN_RC}..{cfg.V11_S4_YAW_MAX_RC},desc={cfg.V11_S4_DESCEND_RC},climb={cfg.V11_S4_VANTAGE_CLIMB_RC}) "
        f"| YOLO={'OK(' + doll_det.device.upper() + f' 1/{args.yolo_every}f)' if doll_det.available else 'DISABLED'}"
    )
    print("快捷鍵: [1]起飛 [2]降落 [3]急停 [g]恢復 [f]SDK重連 [m]人工介入 [r]重置 [t]模擬 [7/8/9/0]切階段 [o]卡比獸 [p]薑餅人 [n/b]切狀態 [ESC]急降")
    print("=" * 78)
    drone.streamon()
    cmd_link.clear_responses()
    time.sleep(2)
    frame_read = drone.get_frame_read()

    prev_frame = None
    last_process_time = 0.0
    last_rc_time = 0.0
    last_debug_print = 0.0
    loop_fps = 0.0
    min_frame_dt = 1.0 / cfg.MAX_PROCESS_HZ

    try:
        while True:
            now = time.time()
            cmd_link.tick_idle_keepalive(ctx.is_flying, ctx.dry_run, ctx.is_busy_cmd, now)
            frame = frame_read.frame

            if frame is None or frame is prev_frame or (now - last_process_time) < min_frame_dt:
                key = cv2.waitKey(5) & 0xFF
                if key != 255 and key != -1:
                    log_key(ctx, recorder, key)
                    if key == 27:
                        sync_emergency_land(drone, ctx, cmd_link)
                        break
                    handle_keyboard(drone, key, ctx, follower, aruco_pids, face_det, doll_det, cmd_link)
                elif (
                    ctx.is_flying and not ctx.dry_run and not ctx.is_busy_cmd
                    and ctx.manual_hold and now > ctx.manual_cmd_until and (now - last_rc_time) >= 0.1
                ):
                    drone.send_rc_control(0, 0, 0, 0)
                    last_rc_time = now
                continue

            if last_process_time > 0.0:
                inst_fps = 1.0 / max(1e-3, now - last_process_time)
                loop_fps = inst_fps if loop_fps <= 0.0 else (0.85 * loop_fps + 0.15 * inst_fps)
            prev_frame = frame
            last_process_time = now

            display_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)
            h_img, w_img = display_frame.shape[:2]

            curr_yaw = float(safe_get(drone.get_yaw, 0))
            height_cm = int(safe_get(drone.get_height, 0))
            tof_cm = int(safe_get(drone.get_distance_tof, 999))
            baro_off = ctx.update_baro_offset(height_cm, tof_cm)
            corr_baro = float(height_cm) + baro_off
            cur_alt = tof_cm if (25 < tof_cm < 350) else int(round(corr_baro))
            # v11: 使用校正後氣壓 corr_baro 偵測 ToF 是否掃到 175cm 板頂，解決氣壓漂移 -50cm 誤判問題
            s1_baro_fallback = (
                corr_baro >= 70.0 and 0 < tof_cm < 350 and (corr_baro - tof_cm) >= cfg.S1_DESCEND_BARO_DIFF_CM
            )
            s1_safe_alt = int(round(corr_baro)) if s1_baro_fallback else cur_alt
            state_elapsed = now - ctx.state_enter_time
            active_auto = ctx.is_flying or ctx.dry_run

            doll_dets, doll_votes, doll_winner, infer_ms = doll_det.get_state()
            # v11: 過板降高至 <=150cm（經氣壓防呆）即啟動 Stage 1 娃娃 YOLO 投票
            need_yolo = (
                (ctx.state == S1_DESCEND_SCAN_DOLL and ctx.wall_route is None and s1_safe_alt <= cfg.V11_S1_DOLL_SCAN_START_ALT_CM)
                or (ctx.state == S4_UNDER_BOARD and not ctx.s4_doll_manual_lock and doll_winner is None)
                or (ctx.state == S4_DETECT_DOLL and ctx.stage4_doll is None)
            )
            if need_yolo:
                is_s4_yolo = ctx.state in (S4_UNDER_BOARD, S4_DETECT_DOLL)
                doll_det.submit(
                    display_frame,
                    close_up=is_s4_yolo,
                    fast=(ctx.state in (S1_DESCEND_SCAN_DOLL, S4_UNDER_BOARD)),
                )

            if ctx.state in ARUCO_ACTIVE_STATES:
                corners, ids, _ = aruco.detectMarkers(gray, aruco_dict, parameters=aruco_params)
                if ids is not None:
                    aruco.drawDetectedMarkers(display_frame, corners, ids)
            else:
                corners, ids = [], None
            ids_seen_list = [int(x) for x in ids.flatten()] if ids is not None else []

            thresh_val = cv2.getTrackbarPos("BlackThresh", "Final v12 Tuning")
            morph_size = cv2.getTrackbarPos("MorphKernel", "Final v12 Tuning")
            cruise_spd_cfg = max(12, cv2.getTrackbarPos("CruiseSpd", "Final v12 Tuning"))
            slow_spd_cfg = max(10, cv2.getTrackbarPos("SlowSpd", "Final v12 Tuning"))
            offset_tol_cfg = max(25, cv2.getTrackbarPos("OffsetTol", "Final v12 Tuning"))
            aruco_pad_pct = cv2.getTrackbarPos("ArUcoPad%", "Final v12 Tuning")
            adapt_mode = cv2.getTrackbarPos("AdaptBin", "Final v12 Tuning")
            gains = (
                cv2.getTrackbarPos("Kp x100", "Final v12 Tuning") / 100.0,
                cv2.getTrackbarPos("Ki x100", "Final v12 Tuning") / 100.0,
                cv2.getTrackbarPos("Kd x1000", "Final v12 Tuning") / 1000.0,
            )
            if gains != follower.pid.gains:
                follower.pid.gains = gains
                follower.pid.reset()

            lr_speed, fwd_speed, up_speed, yaw_cmd = 0, 0, 0, 0
            status_text = "Waiting..."
            debug_detail = ""
            plan = None
            tracks = []
            work_mask = None
            work_scale = 1.0
            faces = []
            if (need_yolo or ctx.state == S4_UNDER_BOARD) and doll_dets:
                AsyncDollDetector.draw(display_frame, doll_dets)

            # ==========================================================
            # STAGE 1: 新版 face1.py 人臉 -> 高空 210cm 過 175cm 板 -> 降高 68/50cm 掃娃娃 -> Y 優先對齊 90cm Marker 1
            # ==========================================================
            if ctx.state == S1_SEARCH_FACE:
                faces = face_det.detect(display_frame)
                FaceDetector.draw(display_frame, faces, rejected=face_det.last_rejected)
                yaw_err = wrap_deg(ctx.start_yaw - curr_yaw)
                yaw_cmd = int(max(-20, min(20, round(yaw_err * cfg.YAW_HOLD_KP))))

                if faces:
                    f0 = faces[0]
                    px_err = f0.cx - (w_img / 2.0)
                    raw_lr = int(round(px_err * cfg.S1_FACE_CENTER_KP))
                    if abs(px_err) > cfg.S1_FACE_LR_DEADBAND_PX:
                        raw_lr = max(cfg.S1_FACE_LR_MIN, abs(raw_lr)) * (1 if px_err > 0 else -1)
                    lr_speed = int(max(-cfg.S1_FACE_LR_MAX, min(cfg.S1_FACE_LR_MAX, raw_lr)))

                    top_y = f0.box[1]
                    trig_by_dist = f0.dist_cm <= cfg.S1_FACE_TRIGGER_CM
                    trig_by_top_crop = (
                        top_y <= cfg.S1_FACE_TOP_CROP_Y_PX
                        and f0.dist_cm <= cfg.S1_FACE_TOP_CROP_MAX_DIST_CM
                    )
                    if trig_by_dist or trig_by_top_crop:
                        fwd_speed = 0
                        lr_speed = 0
                        trig_why = (
                            f"{f0.dist_cm:.0f}cm<={cfg.S1_FACE_TRIGGER_CM:.0f}cm"
                            if trig_by_dist
                            else f"top_y={top_y}px<={cfg.S1_FACE_TOP_CROP_Y_PX}px ({f0.dist_cm:.0f}cm)"
                        )
                        status_text = (
                            f"S1 Face Triggered ({trig_why}) -> Climb {cfg.V8_S1_BOARD_CLEAR_HEIGHT_CM}cm!"
                        )
                        debug_detail = (
                            f"Face dist={f0.dist_cm:.1f}cm y={top_y}px s={f0.score:.1f} "
                            f"sk={f0.skin:.0%} hits={f0.hits}"
                        )
                        if active_auto:
                            ctx.s1_face_trig_dist_cm = float(f0.dist_cm)
                            face_det.reset()
                            ctx.enter_state(S1_CLIMB_BOARD, now, f"Face triggered ({trig_why})")
                    else:
                        # 人臉偏邊超過 180px 時減速前進，避免還沒拉回中央就滑出左右邊框
                        fwd_speed = 14 if abs(px_err) > cfg.S1_FACE_EDGE_SLOW_PX else cfg.V10_S1_FWD_RC
                        status_text = (
                            f"S1 Approach Face: {f0.dist_cm:.0f}cm y={top_y} (s={f0.score:.1f} sk={f0.skin:.0%})"
                        )
                        debug_detail = f"Face dist={f0.dist_cm:.1f}cm px_err={px_err:+.0f} y={top_y}"
                else:
                    if active_auto and state_elapsed >= cfg.S1_SEARCH_MAX_S:
                        fwd_speed = 0
                        status_text = "S1 Face Search Timeout -> Hovering safely (press [n] to climb)"
                        debug_detail = f"Face search timeout ({state_elapsed:.1f}s)"
                    else:
                        fwd_speed = cfg.V10_S1_FWD_RC if active_auto else 0
                        status_text = f"S1 Searching Face... ({state_elapsed:.1f}s/{cfg.S1_SEARCH_MAX_S:.0f}s)"
                        debug_detail = f"Forwarding to find face ({state_elapsed:.1f}s)"

            elif ctx.state == S1_CLIMB_BOARD:
                yaw_err = wrap_deg(ctx.start_yaw - curr_yaw)
                yaw_cmd = int(max(-20, min(20, round(yaw_err * cfg.YAW_HOLD_KP))))
                if cur_alt >= cfg.V8_S1_BOARD_CLEAR_HEIGHT_CM:
                    ctx.confirm_counter += 1
                    up_speed = 0
                else:
                    ctx.confirm_counter = max(0, ctx.confirm_counter - 1)
                    up_speed = cfg.V10_S1_CLIMB_RC

                status_text = f"S1 Climbing Board: Alt={cur_alt}cm / {cfg.V8_S1_BOARD_CLEAR_HEIGHT_CM}cm ({state_elapsed:.1f}s)"
                debug_detail = f"Climb H={height_cm} ToF={tof_cm} cnt={ctx.confirm_counter}"

                if active_auto and (ctx.confirm_counter >= 2 or state_elapsed >= cfg.S1_CLIMB_MAX_S):
                    ctx.enter_state(S1_CROSS_BOARD, now, f"Alt={cur_alt}cm reached ({state_elapsed:.1f}s)")

            elif ctx.state == S1_CROSS_BOARD:
                # v11: 以校正後氣壓 corr_baro 穩守 202cm，徹底杜絕 1937 因氣壓偏低 -50cm 狂爬到 ToF=247cm！
                yaw_err = wrap_deg(ctx.start_yaw - curr_yaw)
                yaw_cmd = int(max(-20, min(20, round(yaw_err * cfg.YAW_HOLD_KP))))
                cross_timed_out = state_elapsed >= cfg.S1_CROSS_MAX_S
                fwd_speed = 0 if cross_timed_out else cfg.V10_S1_CROSS_RC
                up_speed = height_hold_rc(
                    corr_baro, cfg.V8_S1_BOARD_CLEAR_HEIGHT_CM, tol_cm=12.0, kp=0.6, min_rc=13, max_rc=18
                )

                if state_elapsed >= cfg.S1_CROSS_DIP_MIN_S and 0 < tof_cm < cfg.S1_BOARD_DIP_TOF_CM:
                    ctx.board_dip_frames += 1
                    if ctx.board_dip_frames >= cfg.S1_CROSS_DIP_CONFIRM_FRAMES:
                        if not ctx.board_tof_dipped:
                            print(f"[S1] 偵測到白板正上方 (ToF={tof_cm}cm, H={height_cm}cm, t={state_elapsed:.1f}s)")
                        ctx.board_tof_dipped = True
                        ctx.board_cleared_frames = 0
                        ctx.board_cleared_since = None
                else:
                    ctx.board_dip_frames = 0
                    if ctx.board_tof_dipped and tof_cm >= cfg.S1_BOARD_CLEAR_TOF_CM:
                        ctx.board_cleared_frames += 1
                        if ctx.board_cleared_frames >= 4 and ctx.board_cleared_since is None:
                            ctx.board_cleared_since = now

                m1_pose, _ = select_marker_pose(
                    corners, ids, cfg.ARUCO_ID_WALL_START, cfg.MARKER_LENGTH, intrinsic, distortion, pick="closest"
                )
                if m1_pose is not None:
                    draw_aruco_axis(display_frame, intrinsic, distortion, m1_pose["rvec"], m1_pose["tvec"], 10)

                post_clear_s = (now - ctx.board_cleared_since) if ctx.board_cleared_since is not None else 0.0
                dip_tag = (
                    f"CLR+{post_clear_s:.1f}s"
                    if ctx.board_cleared_since is not None
                    else (f"DIP->CLR({ctx.board_cleared_frames}/4)" if ctx.board_tof_dipped else "PRE-BOARD")
                )
                if cross_timed_out:
                    status_text = (
                        f"S1 Cross Timeout ({state_elapsed:.1f}s) -> HOVERING [{dip_tag}] (Wait ToF/M1 or [n])"
                    )
                else:
                    status_text = (
                        f"S1 Crossing Board [{dip_tag}] ({state_elapsed:.1f}s/{cfg.S1_CROSS_MAX_S:.0f}s) | "
                        f"M{cfg.ARUCO_ID_WALL_START}:{'Z=' + str(int(m1_pose['dist'])) if m1_pose else 'none'}"
                    )
                debug_detail = f"Cross t={state_elapsed:.1f}s H={height_cm} ToF={tof_cm} {dip_tag}"

                cleared_by_tof = (
                    ctx.board_tof_dipped
                    and ctx.board_cleared_since is not None
                    and post_clear_s >= cfg.V10_S1_CROSS_POST_CLEAR_S
                    and state_elapsed >= cfg.V10_S1_CROSS_MIN_S
                )
                cleared_by_m1 = (
                    m1_pose is not None
                    and state_elapsed >= cfg.V10_S1_CROSS_MIN_S
                    and m1_pose["dist"] <= cfg.S1_MARKER1_CAPTURE_DIST_CM
                    and not (0 < tof_cm < cfg.S1_BOARD_DIP_TOF_CM)
                )
                if active_auto and (cleared_by_tof or cleared_by_m1):
                    reset_all_pids(aruco_pids, follower)
                    doll_det.reset_votes()
                    clear_src = "ToF dip->clear+buf" if cleared_by_tof else f"M1 Z={m1_pose['dist']:.0f}cm"
                    ctx.enter_state(
                        S1_DESCEND_SCAN_DOLL, now,
                        f"Board cleared by {clear_src} (t={state_elapsed:.1f}s, H={height_cm}cm, ToF={tof_cm}cm)",
                    )

            elif ctx.state == S1_DESCEND_SCAN_DOLL:
                # 過板後優先降高至 68/50cm 辨識娃娃；§3.3 若 h - ToF >= 50cm（ToF 掃到板頂 29cm），改看氣壓高度 h
                alt_src = "BARO" if s1_baro_fallback else "TOF"
                if ctx.wall_route is None and doll_winner is not None:
                    ctx.wall_route = doll_winner
                    print(f"\n[YOLO] 鎖定牆面娃娃路線 = {ctx.wall_route} (votes={doll_votes}, Alt={s1_safe_alt}cm/{alt_src})\n")

                m1_pose, _ = select_marker_pose(
                    corners, ids, cfg.ARUCO_ID_WALL_START, cfg.MARKER_LENGTH, intrinsic, distortion, pick="closest"
                )
                if m1_pose is not None:
                    ctx.last_m1_x_err = m1_pose["x_err"]
                    ctx.last_m1_y_err = m1_pose["y_err"]
                    draw_aruco_axis(display_frame, intrinsic, distortion, m1_pose["rvec"], m1_pose["tvec"], 10)
                    yaw_diff = wrap_deg(m1_pose["yaw_deg"] - 180.0)
                    lr_speed = x_pid.update(m1_pose["x_err"])
                    yaw_cmd = safe_aruco_yaw_cmd(m1_pose["dist"], yaw_diff, curr_yaw, ctx.start_yaw, yaw_pid)
                    # 維持理想掃描距離 Z≈145cm；高度未降到 150cm 前禁止前衝逼近！
                    z_err = m1_pose["dist"] - cfg.S1_DOLL_SCAN_DIST_CM
                    if s1_safe_alt > cfg.V11_S1_DOLL_SCAN_START_ALT_CM:
                        fwd_speed = min(0, z_pid.update(z_err))
                    else:
                        fwd_speed = z_pid.update(z_err, custom_max=16)
                else:
                    yaw_err = wrap_deg(ctx.start_yaw - curr_yaw)
                    yaw_cmd = int(max(-20, min(20, round(yaw_err * cfg.YAW_HOLD_KP))))
                    # 若已降到低空超過 3.5s 仍沒看到娃娃，稍微後退拉寬視野
                    if ctx.doll_scan_low_since is not None and 3.5 <= (now - ctx.doll_scan_low_since) <= 5.0:
                        fwd_speed = -12
                    else:
                        fwd_speed = 0

                # 強勁下降至娃娃高度：先降到 68cm（同時涵蓋椅上 55cm、Marker 1 90cm、地上 15cm）；
                # 若在低空待超過 2.2s 仍未鎖定（可能娃娃坐地上 15cm），自動再下探至 50cm！
                if s1_safe_alt <= cfg.S1_DOLL_SCAN_ALT_CM + 16 and ctx.doll_scan_low_since is None:
                    ctx.doll_scan_low_since = now
                low_wait = (now - ctx.doll_scan_low_since) if ctx.doll_scan_low_since is not None else 0.0
                target_scan_alt = (
                    cfg.S1_DOLL_SCAN_LOW_ALT_CM
                    if (ctx.wall_route is None and low_wait >= 1.8)
                    else cfg.S1_DOLL_SCAN_ALT_CM
                )
                up_speed = height_hold_rc(
                    float(s1_safe_alt), float(target_scan_alt),
                    tol_cm=8.0, kp=1.0, min_rc=16, max_rc=cfg.V11_S1_DESCEND_RC,
                )

                # v11: 降到 <=150cm 啟動 YOLO 後開始倒數掃描超時
                if s1_safe_alt <= cfg.V11_S1_DOLL_SCAN_START_ALT_CM:
                    if ctx.s1_yolo_active_since is None:
                        ctx.s1_yolo_active_since = now
                elif now <= ctx.manual_cmd_until + 0.5:
                    ctx.s1_yolo_active_since = None

                yolo_active_s = (now - ctx.s1_yolo_active_since) if ctx.s1_yolo_active_since is not None else 0.0
                scan_grace_s = now - ctx.s1_scan_reset_time
                s1_scan_timed_out = (
                    (ctx.s1_yolo_active_since is not None and yolo_active_s >= cfg.S1_DOLL_SCAN_ACTIVE_TIMEOUT_S)
                    or (scan_grace_s >= cfg.S1_DOLL_SCAN_MAX_S)
                )

                yolo_tag = (
                    f"ACTIVE {yolo_active_s:.1f}s"
                    if s1_safe_alt <= cfg.V11_S1_DOLL_SCAN_START_ALT_CM
                    else f"WAIT_ALT<={cfg.V11_S1_DOLL_SCAN_START_ALT_CM}"
                )
                status_text = (
                    f"S1 Descend & Scan Doll [{yolo_tag}] {alt_src}:{s1_safe_alt}->{target_scan_alt}cm | "
                    f"Votes:{doll_votes} | Route:{ctx.wall_route or '?'}"
                )
                m1_z_str = f"Z={m1_pose['dist']:.0f}" if m1_pose is not None else "none"
                debug_detail = (
                    f"ScanDoll {alt_src}={s1_safe_alt} H={height_cm} ToF={tof_cm} "
                    f"M1={m1_z_str} Votes={doll_votes}"
                )

                if active_auto and ctx.wall_route is not None:
                    reset_all_pids(aruco_pids, follower)
                    ctx.enter_state(S1_ALIGN_M1, now, f"Doll locked: {ctx.wall_route} (Alt={s1_safe_alt}cm/{alt_src}) -> Align M1")
                elif active_auto and s1_scan_timed_out:
                    lr_speed, fwd_speed, up_speed = 0, 0, 0
                    status_text = "S1 Doll Scan Timeout -> Hovering (press [o]=Snorlax or [p]=Gingerbread)"

            elif ctx.state == S1_ALIGN_M1:
                full_mask = preprocess_wall_line(
                    gray, corners, thresh_val, morph_size,
                    adapt_mode=adapt_mode, aruco_pad_pct=aruco_pad_pct,
                )
                work_mask, work_scale = make_work_mask(full_mask)
                tracks = centerlines(work_mask, get_fork_arms_for_route(ctx.wall_route or "snorlax"))

                m1_pose, m1_cnt = select_marker_pose(
                    corners, ids, cfg.ARUCO_ID_WALL_START, cfg.MARKER_LENGTH, intrinsic, distortion, pick="closest"
                )
                if m1_pose is not None:
                    ctx.lost_marker_frames = 0
                    ctx.last_m1_x_err = m1_pose["x_err"]
                    ctx.last_m1_y_err = m1_pose["y_err"]
                    draw_aruco_axis(display_frame, intrinsic, distortion, m1_pose["rvec"], m1_pose["tvec"], 10)
                    x_err = m1_pose["x_err"]
                    y_err = m1_pose["y_err"]
                    dist = m1_pose["dist"]
                    yaw_diff = wrap_deg(m1_pose["yaw_deg"] - 180.0)
                    z_err = dist - cfg.WALL_TARGET_DIST

                    lr_speed = x_pid.update(x_err)
                    up_speed = y_pid.update(y_err)
                    yaw_cmd = safe_aruco_yaw_cmd(dist, yaw_diff, curr_yaw, ctx.start_yaw, yaw_pid)

                    # Y-優先保護：高度誤差仍大 (|Y| > 16cm) 時不前衝過近，防止 Marker 1 掉出畫面上下緣
                    raw_fb = z_pid.update(z_err)
                    if abs(y_err) > cfg.S1_Y_PRIORITY_ERR_CM:
                        if dist < 145.0:
                            fwd_speed = min(0, raw_fb)
                        else:
                            fwd_speed = min(12, raw_fb)
                    else:
                        fwd_speed = raw_fb

                    ok_z = abs(z_err) <= 12.0
                    ok_x = abs(x_err) <= 10.0
                    ok_y = abs(y_err) <= 10.0
                    ok_yaw = abs(yaw_diff) <= 8.0
                    if active_auto and ok_z and ok_x and ok_y and ok_yaw:
                        ctx.confirm_counter = min(cfg.V10_ALIGN_CONFIRM_FRAMES, ctx.confirm_counter + 1)
                    else:
                        ctx.confirm_counter = max(0, ctx.confirm_counter - 1)

                    y_gate = " [Y-PRIO]" if abs(y_err) > cfg.S1_Y_PRIORITY_ERR_CM else ""
                    status_text = (
                        f"S1 Align M{cfg.ARUCO_ID_WALL_START}{y_gate} Z:{dist:.0f} X:{x_err:+.0f} Y:{y_err:+.0f} "
                        f"Yaw:{yaw_diff:+.0f} ({ctx.confirm_counter}/{cfg.V10_ALIGN_CONFIRM_FRAMES}) | Route:{ctx.wall_route}"
                    )
                    debug_detail = (
                        f"M1(n={m1_cnt}) Z:{dist:.1f} X:{x_err:+.1f} Y:{y_err:+.1f} Yaw:{yaw_diff:+.1f} Route:{ctx.wall_route}"
                    )

                    if active_auto and ctx.confirm_counter >= cfg.V10_ALIGN_CONFIRM_FRAMES:
                        reset_all_pids(aruco_pids, follower)
                        follower.reset()
                        ctx.wall_yaw = wrap_deg(curr_yaw + yaw_diff)
                        ctx.track_start_time = now
                        est_w = estimate_line_width(work_mask)
                        if est_w is not None and 5.0 <= est_w <= 22.0:
                            ctx.ref_line_width = max(cfg.LINE_WIDTH_MIN_REF_PX, est_w)
                            ctx.smooth_line_width = ctx.ref_line_width
                        else:
                            ctx.ref_line_width = cfg.LINE_WIDTH_DEFAULT_PX
                            ctx.smooth_line_width = cfg.LINE_WIDTH_DEFAULT_PX
                        ctx.enter_state(
                            S2_WALL_TRACK, now,
                            f"M1 aligned! wall_yaw={ctx.wall_yaw:.1f}°, route={ctx.wall_route}, ref_w={ctx.ref_line_width:.1f}px",
                        )
                else:
                    # 失鎖 Marker 1：先微退拉開視野 + 以夠力 UD (>=14) 往 Marker 1 方向尋回，不再卡 UD=-9 死區！
                    ctx.lost_marker_frames += 1
                    ctx.confirm_counter = max(0, ctx.confirm_counter - 1)
                    yaw_err = wrap_deg(ctx.start_yaw - curr_yaw)
                    yaw_cmd = int(max(-20, min(20, round(yaw_err * cfg.YAW_HOLD_KP))))
                    if active_auto:
                        if ctx.lost_marker_frames <= 60:
                            fwd_speed = -12 if ctx.lost_marker_frames <= 40 else 0
                            if ctx.last_m1_y_err < -10.0 and cur_alt > 65:
                                up_speed = -18
                            elif ctx.last_m1_y_err > 10.0 and cur_alt < 150:
                                up_speed = 18
                            else:
                                up_speed = height_hold_rc(
                                    cur_alt, float(cfg.M1_HEIGHT_CM), tol_cm=10.0, kp=0.8, min_rc=14, max_rc=20
                                )
                            if abs(ctx.last_m1_x_err) > 8.0:
                                lr_speed = 12 if ctx.last_m1_x_err > 0 else -12
                        else:
                            lr_speed, fwd_speed, up_speed = 0, 0, 0
                    status_text = (
                        f"S1 Re-acquiring M{cfg.ARUCO_ID_WALL_START} ({ctx.lost_marker_frames}/60) Alt:{cur_alt}cm | "
                        f"lastY:{ctx.last_m1_y_err:+.0f} | Route:{ctx.wall_route}"
                    )
                    debug_detail = status_text

            # ==========================================================
            # STAGE 2: 牆上黑線追蹤（依娃娃路線：卡比獸 / 薑餅人）
            # ==========================================================
            elif ctx.state == S2_WALL_TRACK:
                route = ctx.wall_route or "snorlax"
                fork_table = get_fork_arms_for_route(route)
                full_mask = preprocess_wall_line(
                    gray, corners, thresh_val, morph_size,
                    adapt_mode=adapt_mode, aruco_pad_pct=aruco_pad_pct,
                )
                work_mask, work_scale = make_work_mask(full_mask)
                markers_2d = extract_markers_2d(corners, ids, work_scale)
                tracks = centerlines(work_mask, fork_arms_table=fork_table)

                elapsed = now - ctx.track_start_time
                dist_scale = 1.0
                if ctx.smooth_line_width > 2.0:
                    dist_scale = float(np.clip(ctx.ref_line_width / ctx.smooth_line_width, 0.55, 1.45))

                m2_pose, _ = select_marker_pose(
                    corners, ids, cfg.ARUCO_ID_WALL_END, cfg.MARKER_LENGTH, intrinsic, distortion, pick="closest"
                )
                # v12: 終點 Marker 2 進入視野 (|X|<=70cm) 即提前減速進場，避免高速衝過 M2 多花 2.5s 回正
                eff_s2_cruise = (
                    min(cruise_spd_cfg, slow_spd_cfg)
                    if (elapsed >= cfg.MIN_TRACK_TIME_S and m2_pose is not None and abs(m2_pose["x_err"]) <= 70.0)
                    else cruise_spd_cfg
                )

                plan, reached_end_geom = follower.update(
                    tracks, work_mask.shape, markers_2d,
                    eff_s2_cruise, slow_spd_cfg, offset_tol_cfg,
                    dist_scale=dist_scale,
                    route=route,
                    no_backtrack=True,
                    drone_alt_cm=float(cur_alt),
                    segment_guard=True,
                    min_move_rc=cfg.V12_MIN_MOVE_RC,
                    max_total_rc=cfg.V12_MAX_TOTAL_RC,
                    dwell_scale=cfg.V12_SEG_DWELL_SCALE,
                    unlock_speed=True,
                    bypass_unknown_frames=cfg.V11_UNKNOWN_FORK_BYPASS_FRAMES,
                    smart_blocked_start=True,
                    corner_brake=True,
                    diag_cruise_rc=cfg.V12_DIAG_CRUISE_RC,
                    corr_limit_override=cfg.V12_CORRECTION_LIMIT,
                )

                # v7: 開放 TRACE / TRACE BRAKE / TRACE SLOW（只要不在岔口）皆更新線寬與啟用距離保護
                is_track_dist_ok = (plan.anchor is not None and plan.junction is None and ("TRACE" in plan.status))
                if is_track_dist_ok:
                    cur_w = estimate_line_width(work_mask, anchor=plan.anchor)
                    if cur_w is not None and 4.0 <= cur_w <= 35.0:
                        ctx.smooth_line_width = 0.88 * ctx.smooth_line_width + 0.12 * cur_w

                entering_m2 = False
                if elapsed >= cfg.MIN_TRACK_TIME_S and m2_pose is not None:
                    end_in_zone = (
                        abs(m2_pose["x_err"]) <= cfg.END_CAPTURE_XY_CM
                        and abs(m2_pose["y_err"]) <= cfg.END_CAPTURE_XY_CM
                    )
                    end_at_tail = reached_end_geom or ("LINE END" in plan.status)
                    if end_in_zone or end_at_tail:
                        ctx.end_detect_counter += 1
                    else:
                        ctx.end_detect_counter = max(0, ctx.end_detect_counter - 1)

                    if ctx.end_detect_counter >= cfg.END_CONFIRM_FRAMES or (end_at_tail and ctx.end_detect_counter >= 2):
                        reset_all_pids(aruco_pids, follower)
                        ctx.last_lost_x_err = m2_pose["x_err"]
                        ctx.last_lost_y_err = m2_pose["y_err"]
                        ctx.enter_state(
                            S2_ALIGN_M2, now,
                            f"Reached Wall End M{cfg.ARUCO_ID_WALL_END} (Z:{m2_pose['dist']:.1f}cm, TrackTime:{elapsed:.1f}s)",
                        )
                        entering_m2 = True
                        status_text = f"S2->Align M{cfg.ARUCO_ID_WALL_END} (braking)"
                        debug_detail = "Transitioning to S2_ALIGN_M2"
                else:
                    ctx.end_detect_counter = max(0, ctx.end_detect_counter - 1)

                if not entering_m2:
                    yaw_hold_err = wrap_deg(ctx.wall_yaw - curr_yaw)
                    yaw_cmd = int(max(-20, min(20, round(yaw_hold_err * cfg.YAW_HOLD_KP))))
                    lr_speed, fwd_speed, up_speed, _ = plan.rc

                    w_ratio = ctx.smooth_line_width / max(4.0, ctx.ref_line_width)
                    if is_track_dist_ok:
                        if w_ratio > cfg.LINE_WIDTH_VERY_NEAR:
                            fwd_speed = cfg.FB_VERY_NEAR_RC
                        elif w_ratio > cfg.LINE_WIDTH_NEAR_RATIO:
                            fwd_speed = cfg.FB_NEAR_RC
                        elif w_ratio < cfg.LINE_WIDTH_FAR_RATIO:
                            fwd_speed = cfg.FB_FAR_RC
                    elif "LOST RECOVER" in plan.status and w_ratio >= cfg.LINE_WIDTH_LOST_BACK_RATIO:
                        # v7: 貼牆丟線時自動微微後退拉寬視野，免手動狂按 [s] (見 1843 F:2559/3409/3601)
                        fwd_speed = -10

                    seg_label = follower.current_segment_label(route)
                    status_text = (
                        f"S2[{route.upper()}|{seg_label}|{plan.status}] Cross:{plan.cross_error:+.1f} "
                        f"W:{ctx.smooth_line_width:.1f}/{ctx.ref_line_width:.1f}"
                    )
                    debug_detail = (
                        f"T:{elapsed:.1f}s {route} {seg_label} {plan.status} | Trk:{len(tracks)} "
                        f"Cross:{plan.cross_error:+.1f} Corr:{plan.correction:+.1f} "
                        f"W:{ctx.smooth_line_width:.1f}/{ctx.ref_line_width:.1f}(x{dist_scale:.2f}) YawErr:{yaw_hold_err:+.1f}"
                    )

            elif ctx.state == S2_ALIGN_M2:
                m2_pose, _ = select_marker_pose(
                    corners, ids, cfg.ARUCO_ID_WALL_END, cfg.MARKER_LENGTH, intrinsic, distortion, pick="closest"
                )
                if m2_pose is not None:
                    ctx.lost_marker_frames = 0
                    ctx.last_lost_x_err = m2_pose["x_err"]
                    ctx.last_lost_y_err = m2_pose["y_err"]
                    draw_aruco_axis(display_frame, intrinsic, distortion, m2_pose["rvec"], m2_pose["tvec"], 10)
                    z_err = m2_pose["dist"] - cfg.WALL_TARGET_DIST
                    yaw_diff = wrap_deg(m2_pose["yaw_deg"] - 180.0)

                    lr_speed = x_pid.update(m2_pose["x_err"])
                    up_speed = y_pid.update(m2_pose["y_err"])
                    fwd_speed = z_pid.update(z_err)
                    yaw_cmd = safe_aruco_yaw_cmd(m2_pose["dist"], yaw_diff, curr_yaw, ctx.wall_yaw, yaw_pid)

                    is_aligned = (
                        abs(m2_pose["x_err"]) <= 10.0
                        and abs(m2_pose["y_err"]) <= 10.0
                        and abs(z_err) <= 15.0
                        and abs(yaw_diff) <= 8.0
                    )
                    if is_aligned:
                        ctx.confirm_counter = min(cfg.V10_ALIGN_CONFIRM_FRAMES, ctx.confirm_counter + 1)
                    else:
                        ctx.confirm_counter = max(0, ctx.confirm_counter - 1)

                    status_text = (
                        f"S2 Align M{cfg.ARUCO_ID_WALL_END} Z:{m2_pose['dist']:.0f} X:{m2_pose['x_err']:+.0f} "
                        f"Y:{m2_pose['y_err']:+.0f} ({ctx.confirm_counter}/{cfg.V10_ALIGN_CONFIRM_FRAMES})"
                    )
                    debug_detail = f"M2 Z:{m2_pose['dist']:.1f} X:{m2_pose['x_err']:+.1f} Y:{m2_pose['y_err']:+.1f} cnt={ctx.confirm_counter}"

                    if active_auto and ctx.confirm_counter >= cfg.V10_ALIGN_CONFIRM_FRAMES:
                        reset_all_pids(aruco_pids, follower)
                        face_det.reset()
                        ctx.wall_yaw = wrap_deg(curr_yaw + yaw_diff)
                        ctx.stage4_yaw = wrap_deg(ctx.wall_yaw + cfg.S4_TURN_DEG)
                        ctx.enter_state(
                            S3_BACKUP_FACE, now,
                            f"M2 aligned! Refresh wall_yaw={ctx.wall_yaw:.1f}°, s4_yaw={ctx.stage4_yaw:.1f}°",
                        )
                else:
                    ctx.lost_marker_frames += 1
                    ctx.confirm_counter = max(0, ctx.confirm_counter - 1)
                    if ctx.lost_marker_frames <= 40:
                        if abs(ctx.last_lost_x_err) > 5.0:
                            lr_speed = 12 if ctx.last_lost_x_err > 0 else -12
                        if abs(ctx.last_lost_y_err) > 5.0:
                            up_speed = 14 if ctx.last_lost_y_err > 0 else -14
                        if ctx.lost_marker_frames >= 10:
                            fwd_speed = -12
                        status_text = f"S2 Re-acquiring M{cfg.ARUCO_ID_WALL_END} ({ctx.lost_marker_frames}/40)"
                    else:
                        status_text = f"S2 Lost M{cfg.ARUCO_ID_WALL_END} -> Hover"
                    debug_detail = status_text

            # ==========================================================
            # STAGE 3: v10 過桌後主動降高至 100cm 讓桌緣人臉進入中央 + M2 測距至 400cm + 抵點掃臉確認後右轉
            # ==========================================================
            elif ctx.state == S3_BACKUP_FACE:
                raw_faces = face_det.detect(display_frame)
                # v10 Stage 3 人臉濾波：中央區 (22%~78% 寬)、膚色 >=42%、連續命中 >=2（1834 實測 0 誤報）
                faces = [
                    f for f in raw_faces
                    if (cfg.V10_S3_FACE_CENTER_X_MIN * w_img <= f.cx <= cfg.V10_S3_FACE_CENTER_X_MAX * w_img)
                    and f.skin >= cfg.V10_S3_FACE_MIN_SKIN
                    and f.hits >= cfg.V10_S3_FACE_MIN_HITS
                ]
                FaceDetector.draw(display_frame, faces, rejected=face_det.last_rejected)

                # §3.2 即時追蹤 Marker 2 距離（300cm 桌後緣 + 100cm = 400cm 對齊 Marker 3 中心線）
                m2_pose, _ = select_marker_pose(
                    corners, ids, cfg.ARUCO_ID_WALL_END, cfg.MARKER_LENGTH, intrinsic, distortion, pick="closest"
                )
                if m2_pose is not None:
                    draw_aruco_axis(display_frame, intrinsic, distortion, m2_pose["rvec"], m2_pose["tvec"], 10)
                    ctx.s3_m2_last_dist_cm = float(m2_pose["dist"])
                    ctx.s3_m2_lost_frames = 0
                    if m2_pose["dist"] >= cfg.V11_S3_STOP_DIST_CM and state_elapsed >= 3.0:
                        ctx.s3_m2_reach_frames += 1
                    else:
                        ctx.s3_m2_reach_frames = max(0, ctx.s3_m2_reach_frames - 1)
                else:
                    ctx.s3_m2_lost_frames += 1
                    ctx.s3_m2_reach_frames = max(0, ctx.s3_m2_reach_frames - 1)

                yaw_err = wrap_deg(ctx.wall_yaw - curr_yaw)
                yaw_cmd = int(max(-20, min(20, round(yaw_err * cfg.YAW_HOLD_KP))))

                # §3.2 看不到 Marker 2 超過 12 幀 (~0.4s) 先懸停穩定畫面重抓，不繼續盲退！
                m2_hover_wait = (m2_pose is None and ctx.s3_m2_lost_frames > cfg.S3_M2_LOST_HOVER_FRAMES)

                # ToF 偵測飛越 95cm 桌子（過桌時 ToF 驟降 <75cm，離開桌後緣回升 >=105cm）
                if state_elapsed >= 2.0 and 0 < tof_cm < cfg.S3_TABLE_DIP_TOF_CM:
                    if not ctx.s3_table_dipped:
                        print(f"[S3] 偵測到 95cm 桌子正上方 (ToF={tof_cm}cm, H={height_cm}cm, M2={ctx.s3_m2_last_dist_cm:.0f}cm, t={state_elapsed:.1f}s)")
                    ctx.s3_table_dipped = True
                    ctx.s3_table_cleared_frames = 0
                elif ctx.s3_table_dipped and ctx.s3_table_cleared_ts is None and tof_cm >= cfg.S3_TABLE_CLEAR_TOF_CM:
                    ctx.s3_table_cleared_frames += 1
                    if ctx.s3_table_cleared_frames >= 3:
                        ctx.s3_table_cleared_ts = now
                        print(f"[S3] 已飛越桌子後緣 (t={state_elapsed:.1f}s, ToF={tof_cm}cm, M2={ctx.s3_m2_last_dist_cm:.0f}cm)，開始降高至 {cfg.V10_S3_POST_TABLE_FACE_ALT_CM}cm 掃桌緣人臉並退至 ~400cm！")

                # 若因故未抓到 ToF 落差，且已透過 M2 看到離牆 >=315cm 或滿保底時間，標記已過桌
                if ctx.s3_table_cleared_ts is None and (
                    (m2_pose is not None and m2_pose["dist"] >= 315.0)
                    or (not m2_hover_wait and state_elapsed >= cfg.S3_TABLE_FALLBACK_S)
                ):
                    ctx.s3_table_cleared_ts = now
                    print(f"[S3] 確認已過桌後緣 (t={state_elapsed:.1f}s, M2={ctx.s3_m2_last_dist_cm:.0f}cm)，降高掃桌緣人臉")

                post_table_s = (now - ctx.s3_table_cleared_ts) if ctx.s3_table_cleared_ts is not None else 0.0
                table_cleared = ctx.s3_table_cleared_ts is not None

                # 安全判斷下方是否仍有 95cm 桌面（改用校正後氣壓 corr_baro，免疫氣壓漂移且不於 100cm 空地誤彈）
                over_table_now = (
                    (0 < tof_cm < cfg.S3_TABLE_DIP_TOF_CM)
                    or (corr_baro >= 105.0 and 0 < tof_cm < 300 and (corr_baro - tof_cm) >= 45.0)
                )

                # 標記已抵 M2 >= 388cm（提前 7cm 煞停使慣性正好落於 ~395~400cm 正對 M3，消除 1937 滑衝至 423cm！）
                if ctx.s3_m2_arrived_ts is None and ctx.s3_m2_reach_frames >= cfg.V10_S3_M2_REACH_CONFIRM_FRAMES:
                    ctx.s3_m2_arrived_ts = now
                    print(
                        f"[S3] 已抵煞停線 M2={ctx.s3_m2_last_dist_cm:.0f}cm >= {cfg.V11_S3_STOP_DIST_CM:.0f}cm "
                        f"(face={'Y' if ctx.s3_face_seen_time else 'SCANNING'})"
                    )

                # v11 平穩高度控制：過桌前/中以 corr_baro 穩守 132cm（不再因氣壓偏低爬至 173cm）；過桌 0.25s 後以 max_rc=28 順降至 100/95cm 掃臉！
                if table_cleared and post_table_s >= 0.25 and not over_table_now:
                    s3_target_alt = (
                        cfg.V10_S3_FACE_SCAN_ALT_CM
                        if ctx.s3_m2_arrived_ts is not None
                        else cfg.V10_S3_POST_TABLE_FACE_ALT_CM
                    )
                    up_speed = height_hold_rc(
                        float(cur_alt), float(s3_target_alt),
                        tol_cm=8.0, kp=0.85, min_rc=16, max_rc=cfg.V11_S3_POST_TBL_DESC_MAX_RC,
                    )
                else:
                    s3_target_alt = cfg.V11_S3_HOLD_ALT_CM
                    up_speed = height_hold_rc(
                        corr_baro, s3_target_alt, tol_cm=10.0, kp=0.65, min_rc=13, max_rc=18
                    )

                # 記錄桌後合法中央人臉（配合提速將時間門檻由 6.5s 放寬為過桌且 t>=3.5s 或 M2>=300cm）
                if table_cleared and (state_elapsed >= 3.5 or ctx.s3_m2_last_dist_cm >= 300.0) and faces:
                    f0 = faces[0]
                    if ctx.s3_face_seen_time is None:
                        ctx.s3_face_seen_time = now
                        print(
                            f"[S3] 偵測到中央合法桌後人臉 (dist={f0.dist_cm:.1f}cm, sk={f0.skin:.0%}, "
                            f"M2={ctx.s3_m2_last_dist_cm:.0f}cm, Alt={cur_alt}cm, post_tbl={post_table_s:.1f}s)"
                        )

                should_turn = False
                reason = ""
                if ctx.s3_m2_arrived_ts is not None:
                    # 已抵達 400cm 線：停步懸停，看到臉立刻右轉（0 秒延遲）；尚未看到臉則降至 95cm 掃最多 2.5s
                    fwd_speed = 0
                    face_wait_s = now - ctx.s3_m2_arrived_ts
                    if ctx.s3_face_seen_time is not None:
                        should_turn = True
                        reason = (
                            f"M2={ctx.s3_m2_last_dist_cm:.0f}cm + Table Face CONFIRMED "
                            f"(t={state_elapsed:.1f}s, wait={face_wait_s:.1f}s, Alt={cur_alt}cm)"
                        )
                    elif face_wait_s >= cfg.V10_S3_FACE_WAIT_MAX_S:
                        should_turn = True
                        reason = (
                            f"M2={ctx.s3_m2_last_dist_cm:.0f}cm + Face scan timeout "
                            f"({face_wait_s:.1f}s, Alt={cur_alt}cm, face=N)"
                        )
                else:
                    # v11 分段減速後退：M2<340cm 全速 -34 過桌；M2>=340cm 降至 -20 平順煞停，消除 28cm 滑行過衝！
                    if m2_hover_wait:
                        fwd_speed = 0
                    elif ctx.s3_m2_last_dist_cm >= cfg.V11_S3_DECEL_DIST_CM:
                        fwd_speed = -cfg.V11_S3_BACKUP_SLOW_RC
                    else:
                        fwd_speed = -cfg.V11_S3_BACKUP_FAST_RC
                    # 備援條件：若已退到 >=365cm 且過桌後 Marker 2 因極遠淡出，由人臉/計時備援觸發右轉
                    if (
                        m2_hover_wait
                        and table_cleared
                        and ctx.s3_m2_last_dist_cm >= cfg.S3_M2_NEAR_FINISH_DIST_CM
                        and (
                            post_table_s >= cfg.S3_POST_TABLE_AUTO_S
                            or (ctx.s3_face_seen_time is not None and post_table_s >= 1.5)
                        )
                    ):
                        should_turn = True
                        reason = (
                            f"M2 near 400cm ({ctx.s3_m2_last_dist_cm:.0f}cm) faded + table cleared "
                            f"(post_tbl={post_table_s:.1f}s, face={'Y' if ctx.s3_face_seen_time else 'N'})"
                        )
                    elif state_elapsed >= cfg.S3_MAX_BACKUP_S:
                        if ctx.s3_m2_last_dist_cm >= cfg.S3_M2_NEAR_FINISH_DIST_CM or (
                            table_cleared and post_table_s >= cfg.S3_POST_TABLE_AUTO_S
                        ):
                            should_turn = True
                            reason = f"Backup timeout near target (M2={ctx.s3_m2_last_dist_cm:.0f}cm, t={state_elapsed:.1f}s)"
                        else:
                            fwd_speed = 0

                m2_tag = (
                    f"M2:{m2_pose['dist']:.0f}/{cfg.V11_S3_STOP_DIST_CM:.0f}cm"
                    if m2_pose is not None
                    else f"M2:LOST({ctx.s3_m2_lost_frames}f,last={ctx.s3_m2_last_dist_cm:.0f})"
                )
                tbl_tag = f"POST-TBL {post_table_s:.1f}s" if table_cleared else ("OVER-TBL" if ctx.s3_table_dipped else "PRE-TBL")
                face_tag = (
                    f"CONFIRMED({faces[0].dist_cm:.0f}cm)"
                    if (ctx.s3_face_seen_time is not None and faces)
                    else ("CONFIRMED" if ctx.s3_face_seen_time is not None else (f"{faces[0].dist_cm:.0f}cm" if faces else "none"))
                )
                if ctx.s3_m2_arrived_ts is not None and not should_turn:
                    face_wait_s = now - ctx.s3_m2_arrived_ts
                    status_text = (
                        f"S3 Scan Table Face [{m2_tag}|wait={face_wait_s:.1f}/{cfg.V10_S3_FACE_WAIT_MAX_S:.1f}s] "
                        f"Alt:{cur_alt}->{s3_target_alt}cm | Face:{face_tag}"
                    )
                elif m2_hover_wait and not should_turn:
                    status_text = f"S3 HOVER (M2 Lost) [{m2_tag}|{tbl_tag}] Alt:{cur_alt}->{s3_target_alt}cm"
                else:
                    status_text = (
                        f"S3 Backing [{m2_tag}|{tbl_tag}] ({state_elapsed:.1f}s) | "
                        f"Face:{face_tag} | Alt:{cur_alt}->{s3_target_alt}cm"
                    )
                debug_detail = status_text

                if active_auto and should_turn:
                    face_det.reset()
                    turn_yaw_pid.reset()
                    ctx.stage4_yaw = wrap_deg(ctx.wall_yaw + cfg.S4_TURN_DEG)
                    ctx.enter_state(
                        S4_ROTATE_90, now,
                        f"{reason} -> Rotate CW 90° to {ctx.stage4_yaw:.1f}° (seek M{cfg.ARUCO_ID_S4_BOARD})",
                    )

            # ==========================================================
            # STAGE 4: 右轉 90° 並降至 ~88cm -> 對齊 85cm Marker 3 -> 降 25~30cm 至 ToF<=56cm 鑽過板下 -> 看娃娃 -> 90~165cm 雙 Marker 4 降落
            # ==========================================================
            elif ctx.state == S4_ROTATE_90:
                yaw_err = wrap_deg(ctx.stage4_yaw - curr_yaw)
                yaw_cmd = turn_yaw_pid.update(yaw_err)
                # 旋轉同時微調至 88cm，剛好迎面正對離地 85cm 的板前 Marker 3！
                up_speed = height_hold_rc(
                    cur_alt, cfg.S3_POST_FACE_ALT_CM, tol_cm=10.0, kp=0.8, min_rc=14, max_rc=22
                )

                if abs(yaw_err) <= cfg.S4_YAW_TOL_DEG:
                    ctx.confirm_counter += 1
                else:
                    ctx.confirm_counter = max(0, ctx.confirm_counter - 1)

                status_text = (
                    f"S4 Rotate CW 90: Curr={curr_yaw:.0f} -> Target={ctx.stage4_yaw:.0f} "
                    f"(Err={yaw_err:+.0f}, {ctx.confirm_counter}/{cfg.V10_S4_YAW_CONFIRM_FRAMES})"
                )
                debug_detail = status_text

                if active_auto and (ctx.confirm_counter >= cfg.V10_S4_YAW_CONFIRM_FRAMES or state_elapsed >= 5.0):
                    reset_all_pids(aruco_pids, follower)
                    ctx.enter_state(
                        S4_ALIGN_M3, now,
                        f"Rotated to {curr_yaw:.1f}° -> Detect & align board Marker {cfg.ARUCO_ID_S4_BOARD}",
                    )

            elif ctx.state == S4_ALIGN_M3:
                m3_pose, _ = select_marker_pose(
                    corners, ids, cfg.ARUCO_ID_S4_BOARD, cfg.MARKER_LENGTH, intrinsic, distortion, pick="closest"
                )
                if m3_pose is not None:
                    ctx.s4_m3_align_dist_cm = float(m3_pose["dist"])
                    draw_aruco_axis(display_frame, intrinsic, distortion, m3_pose["rvec"], m3_pose["tvec"], 10)
                    z_err = m3_pose["dist"] - cfg.S4_M3_ALIGN_DIST_CM
                    yaw_diff = wrap_deg(m3_pose["yaw_deg"] - 180.0)

                    lr_speed = x_pid.update(m3_pose["x_err"])
                    fwd_speed = z_pid.update(z_err)
                    up_speed = y_pid.update(m3_pose["y_err"])
                    yaw_cmd = safe_aruco_yaw_cmd(m3_pose["dist"], yaw_diff, curr_yaw, ctx.stage4_yaw, yaw_pid)

                    ok_m3 = (
                        abs(m3_pose["x_err"]) <= cfg.V9_S4_M3_X_TOL_CM
                        and abs(z_err) <= cfg.V9_S4_M3_Z_TOL_CM
                        and abs(yaw_diff) <= cfg.V9_S4_M3_YAW_TOL_DEG
                    )
                    if ok_m3:
                        ctx.confirm_counter = min(cfg.V9_S4_M3_CONFIRM_FRAMES, ctx.confirm_counter + 1)
                    else:
                        ctx.confirm_counter = max(0, ctx.confirm_counter - 1)

                    status_text = (
                        f"S4 Align Board M{cfg.ARUCO_ID_S4_BOARD} Z:{m3_pose['dist']:.0f} "
                        f"X:{m3_pose['x_err']:+.0f} Yaw:{yaw_diff:+.0f} ({ctx.confirm_counter}/{cfg.V9_S4_M3_CONFIRM_FRAMES})"
                    )
                    debug_detail = status_text

                    if active_auto and ctx.confirm_counter >= cfg.V9_S4_M3_CONFIRM_FRAMES:
                        ctx.s4_m3_align_dist_cm = float(m3_pose["dist"])
                        ctx.stage4_yaw = wrap_deg(curr_yaw + yaw_diff)
                        reset_all_pids(aruco_pids, follower)
                        ctx.enter_state(
                            S4_DESCEND_BOARD, now,
                            f"Board M{cfg.ARUCO_ID_S4_BOARD} aligned (Z={m3_pose['dist']:.0f}cm, s4_yaw={ctx.stage4_yaw:.1f}°) -> Descend to ToF {cfg.S3_LOW_TARGET_TOF_CM}cm",
                        )
                else:
                    ctx.confirm_counter = max(0, ctx.confirm_counter - 1)
                    yaw_err = wrap_deg(ctx.stage4_yaw - curr_yaw)
                    yaw_cmd = int(max(-20, min(20, round(yaw_err * cfg.YAW_HOLD_KP))))
                    if state_elapsed >= cfg.V8_S4_M3_TIMEOUT_S:
                        # §2.2 沒看到 Marker 3 逾時改為安全懸停，絕不盲降穿板！
                        lr_speed, fwd_speed, up_speed = 0, 0, 0
                        status_text = (
                            f"S4 M{cfg.ARUCO_ID_S4_BOARD} Timeout ({state_elapsed:.1f}s) -> HOVERING (manual adjust or [n])"
                        )
                    else:
                        up_speed = height_hold_rc(
                            cur_alt, float(cfg.S4_BOARD_HEIGHT_CM), tol_cm=10.0, kp=0.7,
                            min_rc=cfg.V8_S4_DESCEND_MIN_RC, max_rc=18,
                        )
                        # v11: 若已看到板後的 Marker 4 卻沒看到板前 Marker 3，快速後退並提早於 0.5s 微左尋回 M3
                        if cfg.ARUCO_ID_LAND in ids_seen_list:
                            fwd_speed = -18 if state_elapsed < 4.0 else 0
                            lr_speed = -14 if (0.5 <= state_elapsed < 4.0) else 0
                            search_tag = "BACKOFF(see M4)"
                        else:
                            fwd_speed = 10 if state_elapsed < 3.0 else 0
                            search_tag = "FWD"
                        status_text = (
                            f"S4 Searching Board M{cfg.ARUCO_ID_S4_BOARD} [{search_tag}] "
                            f"({state_elapsed:.1f}s/{cfg.V8_S4_M3_TIMEOUT_S:.1f}s) | IDs:{ids_seen_list}"
                        )
                    debug_detail = status_text

            elif ctx.state == S4_DESCEND_BOARD:
                # §2.2 板子 B 實測：橫桿 33cm、板下緣 72cm、洞高 39cm -> 目標 ToF=53cm，嚴格要求 46<=ToF<=58cm 才准穿洞！
                yaw_err = wrap_deg(ctx.stage4_yaw - curr_yaw)
                yaw_cmd = int(max(-20, min(20, round(yaw_err * cfg.YAW_HOLD_KP))))
                in_hole_window = cfg.S4_LOW_HOLD_MIN_TOF <= tof_cm <= cfg.S4_LOW_HOLD_MAX_TOF
                descend_timed_out = state_elapsed >= cfg.S3_DESCEND_MAX_S

                if in_hole_window:
                    ctx.confirm_counter += 1
                    up_speed = 0
                elif descend_timed_out:
                    # §2.2 逾時改為懸停等待，絕不在 ToF>58cm 或 <46cm 時強行穿洞！
                    ctx.confirm_counter = max(0, ctx.confirm_counter - 1)
                    up_speed = 0
                elif 0 < tof_cm < 300:
                    ctx.confirm_counter = max(0, ctx.confirm_counter - 1)
                    up_speed = height_hold_rc(
                        float(tof_cm), float(cfg.S3_LOW_TARGET_TOF_CM),
                        tol_cm=4.0, kp=1.05, min_rc=cfg.V11_S4_DESCEND_MIN_RC, max_rc=cfg.V11_S4_DESCEND_RC,
                    )
                else:
                    ctx.confirm_counter = max(0, ctx.confirm_counter - 1)
                    up_speed = -cfg.V11_S4_DESCEND_RC

                if descend_timed_out and not in_hole_window:
                    status_text = (
                        f"S4 Descend Timeout -> HOVERING (ToF={tof_cm}cm NOT in {cfg.S4_LOW_HOLD_MIN_TOF}..{cfg.S4_LOW_HOLD_MAX_TOF})"
                    )
                else:
                    status_text = (
                        f"S4 Descend Board Hole: ToF={tof_cm}cm->{cfg.S3_LOW_TARGET_TOF_CM}cm "
                        f"[{cfg.S4_LOW_HOLD_MIN_TOF}..{cfg.S4_LOW_HOLD_MAX_TOF}] ({ctx.confirm_counter}/{cfg.V10_S4_DESCEND_CONFIRM_FRAMES})"
                    )
                debug_detail = f"DescendBoard ToF={tof_cm} H={height_cm} inWin={in_hole_window} t={state_elapsed:.1f}s"

                if active_auto and in_hole_window and ctx.confirm_counter >= cfg.V10_S4_DESCEND_CONFIRM_FRAMES:
                    doll_det.reset_votes()
                    ctx.stage4_doll = None
                    ctx.land_side = None
                    ctx.enter_state(
                        S4_UNDER_BOARD, now,
                        f"Hole ToF={tof_cm}cm verified in [{cfg.S4_LOW_HOLD_MIN_TOF}..{cfg.S4_LOW_HOLD_MAX_TOF}] -> SDK move_forward under board",
                    )

            elif ctx.state == S4_UNDER_BOARD:
                # §2.3 改用 SDK 定距 move_forward(int(對齊時 M3 距離 + 45))，背景執行並鎖 is_busy_cmd，確認完全離開板子才切下一狀態！
                # 2137 實測：過板中距視窗 (F:919..945) 遠比過板後椅前近拍清晰；只要過板期間發現合法娃娃立刻存進 ctx.stage4_doll，
                # 同時保留過板剩餘時間讓後續清晰影格補強投票（3 票鎖定或手動 [o]/[p] 即定案），過板完成就能 0 秒直接爬升！
                lr_speed, fwd_speed, up_speed, yaw_cmd = 0, 0, 0, 0
                if not ctx.s4_doll_manual_lock:
                    chosen_doll = None
                    chosen_src = ""
                    s_v = doll_votes.get("snorlax", 0)
                    g_v = doll_votes.get("gingerbread", 0)
                    if doll_winner is not None:
                        chosen_doll = doll_winner
                        chosen_src = f"3票確認 Votes={doll_votes}"
                    elif doll_dets:
                        top_det = doll_dets[0]
                        if s_v > g_v:
                            chosen_doll = "snorlax"
                        elif g_v > s_v:
                            chosen_doll = "gingerbread"
                        else:
                            chosen_doll = top_det.kind
                        chosen_src = f"conf={top_det.conf:.2f} Votes={doll_votes}"
                    elif s_v > g_v:
                        chosen_doll = "snorlax"
                        chosen_src = f"Votes={doll_votes}"
                    elif g_v > s_v:
                        chosen_doll = "gingerbread"
                        chosen_src = f"Votes={doll_votes}"

                    if chosen_doll is not None and chosen_doll != ctx.stage4_doll:
                        ctx.stage4_doll = chosen_doll
                        ctx.land_side = "left" if chosen_doll == "snorlax" else "right"
                        print(
                            f"[YOLO] Stage 4 過板期間偵測到娃娃直接保存 = {ctx.stage4_doll} "
                            f"-> side={ctx.land_side} ({chosen_src})"
                        )

                if active_auto and not ctx.manual_hold and not ctx.s4_under_board_started and not ctx.is_busy_cmd:
                    base_dist = (
                        ctx.s4_m3_align_dist_cm
                        if ctx.s4_m3_align_dist_cm is not None
                        else cfg.S4_M3_ALIGN_DIST_CM
                    )
                    move_cm = int(round(np.clip(
                        base_dist + cfg.S4_UNDER_BOARD_EXTRA_CM,
                        cfg.S4_UNDER_BOARD_MIN_MOVE_CM,
                        cfg.S4_UNDER_BOARD_MAX_MOVE_CM,
                    )))
                    ctx.s4_under_board_started = True
                    ctx.s4_under_board_move_cm = move_cm
                    if ctx.dry_run:
                        print(
                            f"[DRY-RUN] 模擬 SDK move_forward({move_cm}cm) "
                            f"(m3_dist={base_dist:.0f}cm + {cfg.S4_UNDER_BOARD_EXTRA_CM:.0f}cm)"
                        )
                    else:
                        ctx.is_busy_cmd = True
                        threading.Thread(
                            target=async_move_forward_under_board,
                            args=(drone, ctx, move_cm, cmd_link),
                            daemon=True,
                        ).start()

                if ctx.dry_run and ctx.s4_under_board_started and not ctx.s4_under_board_done and state_elapsed >= 2.5:
                    ctx.s4_under_board_done = True

                if ctx.s4_under_board_error:
                    status_text = f"S4 SDK move_forward FAILED -> HOLD ({ctx.s4_under_board_error})"
                else:
                    status_text = (
                        f"S4 SDK move_forward({ctx.s4_under_board_move_cm}cm) ({state_elapsed:.1f}s) | "
                        f"Busy:{ctx.is_busy_cmd} ToF:{tof_cm}cm | Doll:{ctx.stage4_doll or '?'}"
                    )
                debug_detail = status_text

                if active_auto and ctx.s4_under_board_done:
                    ctx.enter_state(
                        S4_DETECT_DOLL, now,
                        f"Cleared board via SDK move_forward({ctx.s4_under_board_move_cm}cm) ({state_elapsed:.1f}s)",
                    )

            elif ctx.state == S4_DETECT_DOLL:
                yaw_err = wrap_deg(ctx.stage4_yaw - curr_yaw)
                yaw_cmd = int(max(-20, min(20, round(yaw_err * cfg.YAW_HOLD_KP))))
                s4_alt = baro_alt_over_obstacle(height_cm, tof_cm, baro_off)
                up_speed = height_hold_rc(
                    s4_alt, cfg.S4_SCAN_HEIGHT_CM, tol_cm=8.0, kp=0.7, min_rc=13, max_rc=18
                )

                if ctx.stage4_doll is None and doll_winner is not None:
                    ctx.stage4_doll = doll_winner
                    ctx.land_side = "left" if doll_winner == "snorlax" else "right"
                    print(f"\n[YOLO] 第四段鎖定娃娃 = {ctx.stage4_doll} -> 降落側 = {ctx.land_side} (Marker {cfg.ARUCO_ID_LAND})\n")

                # 過板後已非常靠近娃娃椅，原位穩停辨識絕不再往前推（避免更近切框或撞椅）
                fwd_speed = 0

                status_text = (
                    f"S4 Detecting Doll ({state_elapsed:.1f}s) | Votes:{doll_votes} | "
                    f"Baro:{s4_alt:.0f}cm"
                )
                debug_detail = status_text

                if active_auto and ctx.stage4_doll is not None:
                    reset_all_pids(aruco_pids, follower)
                    ctx.enter_state(
                        S4_CLIMB_SCAN_M4, now,
                        f"Doll={ctx.stage4_doll} ({ctx.land_side}) -> Quick climb {cfg.V11_S4_VANTAGE_HEIGHT_CM}cm to see both M{cfg.ARUCO_ID_LAND}!",
                    )
                elif active_auto and state_elapsed >= cfg.S4_DOLL_TIMEOUT_S:
                    fwd_speed = 0
                    status_text = "S4 Doll Timeout -> Hovering (press [o]=Snorlax/Left or [p]=Ginger/Right)"

            elif ctx.state == S4_CLIMB_SCAN_M4:
                # v11: 使用氣壓校正高度 s4_alt 快速上升至 140cm，看到雙 M4 且實高 >=115cm 立即切入對齊（不再因氣壓偏低衝到 183cm！）
                side = ctx.land_side or "left"
                s4_alt = baro_alt_over_obstacle(height_cm, tof_cm, baro_off)
                yaw_err = wrap_deg(ctx.stage4_yaw - curr_yaw)
                yaw_cmd = int(max(-20, min(20, round(yaw_err * cfg.YAW_HOLD_KP))))
                lr_speed, fwd_speed = 0, 0

                if s4_alt < cfg.V11_S4_VANTAGE_HEIGHT_CM - 10:
                    up_speed = cfg.V11_S4_VANTAGE_CLIMB_RC
                else:
                    if ctx.s4_vantage_reached_ts is None:
                        ctx.s4_vantage_reached_ts = now
                    up_speed = height_hold_rc(
                        s4_alt, cfg.V11_S4_VANTAGE_HEIGHT_CM, tol_cm=8.0, kp=0.7, min_rc=13, max_rc=18
                    )

                m4_pose, m4_cnt = select_marker_pose(
                    corners, ids, cfg.ARUCO_ID_LAND, cfg.MARKER_LENGTH, intrinsic, distortion, pick=side
                )
                if m4_pose is not None:
                    draw_aruco_axis(display_frame, intrinsic, distortion, m4_pose["rvec"], m4_pose["tvec"], 10)
                    cv2.circle(display_frame, (int(m4_pose["cx"]), int(m4_pose["cy"])), 24, (0, 255, 255), 3)

                hold_s = (now - ctx.s4_vantage_reached_ts) if ctx.s4_vantage_reached_ts is not None else 0.0
                status_text = (
                    f"S4 Quick Climb & Scan Both M{cfg.ARUCO_ID_LAND} ({side.upper()}) | "
                    f"Alt:{s4_alt:.0f}->{cfg.V11_S4_VANTAGE_HEIGHT_CM}cm | Seen:{m4_cnt} ({hold_s:.1f}s)"
                )
                debug_detail = status_text

                if active_auto and m4_cnt >= 2 and s4_alt >= cfg.S4_VANTAGE_MIN_BOTH_ALT_CM:
                    reset_all_pids(aruco_pids, follower)
                    ctx.enter_state(
                        S4_APPROACH_M4, now,
                        f"Saw BOTH M{cfg.ARUCO_ID_LAND} at Alt={s4_alt:.0f}cm -> Direct {side.upper()} strafe align!",
                    )
                    ctx.s4_lane_locked = True
                elif active_auto and (hold_s >= cfg.S4_VANTAGE_SCAN_HOLD_S or state_elapsed >= cfg.S4_VANTAGE_MAX_S):
                    reset_all_pids(aruco_pids, follower)
                    ctx.enter_state(
                        S4_APPROACH_M4, now,
                        f"Vantage scan done (Alt={s4_alt:.0f}cm, M4x{m4_cnt}) -> Lateral shift {side.upper()}",
                    )
                    ctx.s4_lane_locked = (m4_cnt >= 2)

            elif ctx.state == S4_APPROACH_M4:
                side = ctx.land_side or "left"
                s4_alt = baro_alt_over_obstacle(height_cm, tof_cm, baro_off)
                m4_pose, m4_cnt = select_marker_pose(
                    corners, ids, cfg.ARUCO_ID_LAND, cfg.MARKER_LENGTH, intrinsic, distortion, pick=side
                )
                if m4_cnt >= 2 and not ctx.s4_lane_locked:
                    ctx.s4_lane_locked = True
                    print(f"[S4] 同時偵測到 {m4_cnt} 個 Marker {cfg.ARUCO_ID_LAND}，依 {ctx.stage4_doll} 鎖定 {side} 側 Marker！")

                if not ctx.s4_lane_locked:
                    if ctx.s4_shift_start is None:
                        ctx.s4_shift_start = now
                    shift_elapsed = now - ctx.s4_shift_start
                    yaw_err = wrap_deg(ctx.stage4_yaw - curr_yaw)
                    yaw_cmd = int(max(-20, min(20, round(yaw_err * cfg.YAW_HOLD_KP))))
                    up_speed = height_hold_rc(
                        s4_alt, cfg.S4_CRUISE_HEIGHT_CM, tol_cm=10.0, kp=0.7, min_rc=13, max_rc=18
                    )
                    lr_speed = -cfg.S4_SIDE_SHIFT_RC if side == "left" else cfg.S4_SIDE_SHIFT_RC
                    status_text = (
                        f"S4 Shifting to {side.upper()} Lane ({shift_elapsed:.1f}s/{cfg.S4_SIDE_SHIFT_TIME_S:.1f}s) "
                        f"| M{cfg.ARUCO_ID_LAND}x{m4_cnt}"
                    )
                    debug_detail = status_text
                    if shift_elapsed >= cfg.S4_SIDE_SHIFT_TIME_S:
                        ctx.s4_lane_locked = True
                        reset_all_pids(aruco_pids, follower)
                else:
                    if m4_pose is not None:
                        ctx.lost_marker_frames = 0
                        ctx.last_lost_x_err = m4_pose["x_err"]
                        ctx.last_lost_y_err = m4_pose["y_err"]
                        ctx.last_m4_dist_cm = float(m4_pose["dist"])
                        draw_aruco_axis(display_frame, intrinsic, distortion, m4_pose["rvec"], m4_pose["tvec"], 10)
                        cv2.circle(display_frame, (int(m4_pose["cx"]), int(m4_pose["cy"])), 24, (0, 255, 255), 3)

                        z_err = m4_pose["dist"] - cfg.S4_LAND_TARGET_DIST
                        yaw_diff = wrap_deg(m4_pose["yaw_deg"] - 180.0)
                        imu_yaw_err = wrap_deg(ctx.stage4_yaw - curr_yaw)

                        lr_speed = x_pid.update(m4_pose["x_err"])
                        up_speed = y_pid.update(m4_pose["y_err"])
                        # v11: 近距分級限速 (<=110cm限18, <=80cm限12) + 保留 XY 優先對齊，兼顧速度與防切底框
                        if m4_pose["dist"] <= cfg.S4_APPROACH_SLOW_DIST_CM:
                            raw_fb = z_pid.update(z_err, custom_max=cfg.V11_S4_APPROACH_SLOW_MAX)
                        elif m4_pose["dist"] <= cfg.S4_APPROACH_NEAR_DIST_CM:
                            raw_fb = z_pid.update(z_err, custom_max=cfg.V11_S4_APPROACH_NEAR_MAX)
                        else:
                            raw_fb = z_pid.update(z_err)

                        if (
                            abs(m4_pose["x_err"]) > cfg.S4_APPROACH_XY_GATE_X_CM
                            or abs(m4_pose["y_err"]) > cfg.S4_APPROACH_XY_GATE_Y_CM
                        ):
                            fwd_speed = min(10, raw_fb) if m4_pose["dist"] > 105.0 else min(0, raw_fb)
                        else:
                            fwd_speed = raw_fb
                        yaw_cmd = safe_aruco_yaw_cmd(m4_pose["dist"], yaw_diff, curr_yaw, ctx.stage4_yaw, yaw_pid)

                        ok_m4_yaw = (abs(yaw_diff) <= 12.0) or (abs(imu_yaw_err) <= 8.0 and abs(yaw_diff) <= 22.0)
                        # v11: 使用校正後氣壓 corr_baro 偵測桌子 2 桌面 (corr_baro - ToF >= 25cm)，免疫氣壓漂移！
                        over_table = ctx.dry_run or (
                            corr_baro >= 45.0 and 0 < tof_cm <= corr_baro - cfg.S4_TABLE_TOF_DROP_CM
                        )
                        ctx.last_m4_over_table = over_table
                        is_centered = (
                            abs(m4_pose["x_err"]) <= 10.0
                            and abs(m4_pose["y_err"]) <= 12.0
                            and abs(z_err) <= cfg.S4_LAND_Z_TOL_CM
                            and m4_pose["dist"] >= cfg.MIN_LAND_DIST
                            and ok_m4_yaw
                            and over_table
                        )
                        if is_centered:
                            ctx.confirm_counter = min(cfg.V10_LAND_CONFIRM_FRAMES, ctx.confirm_counter + 1)
                        else:
                            ctx.confirm_counter = max(0, ctx.confirm_counter - 1)

                        tbl_ok_str = "Tbl:OK" if over_table else f"Tbl:NO(cH-T={int(round(corr_baro)) - tof_cm})"
                        status_text = (
                            f"S4 Align {side.upper()} M{cfg.ARUCO_ID_LAND}(x{m4_cnt}) Z:{m4_pose['dist']:.0f}/{cfg.S4_LAND_TARGET_DIST:.0f} "
                            f"X:{m4_pose['x_err']:+.0f} Y:{m4_pose['y_err']:+.0f} {tbl_ok_str} ({ctx.confirm_counter}/{cfg.V10_LAND_CONFIRM_FRAMES})"
                        )
                        debug_detail = status_text

                        if active_auto and ctx.confirm_counter >= cfg.V10_LAND_CONFIRM_FRAMES:
                            lr_speed, fwd_speed, up_speed, yaw_cmd = 0, 0, 0, 0
                            ctx.enter_state(
                                MISSION_DONE, now,
                                f"Landed at {side} Marker {cfg.ARUCO_ID_LAND} (Z={m4_pose['dist']:.0f}cm, H={height_cm}, ToF={tof_cm}, doll={ctx.stage4_doll})",
                            )
                            if ctx.dry_run:
                                print(f"\n[DRY-RUN] 完成期末賽道！模擬降落於 {side} 側 Marker {cfg.ARUCO_ID_LAND}！\n")
                            else:
                                threading.Thread(target=async_land, args=(drone, ctx, cmd_link), daemon=True).start()
                    else:
                        ctx.lost_marker_frames += 1
                        ctx.confirm_counter = max(0, ctx.confirm_counter - 1)
                        yaw_err = wrap_deg(ctx.stage4_yaw - curr_yaw)
                        yaw_cmd = int(max(-20, min(20, round(yaw_err * cfg.YAW_HOLD_KP))))
                        # v7 關鍵防撞板保護：若曾於 <=115cm 近距看到 M4 後失鎖，嚴禁再 FB>0 往前盲衝撞板！(1843 F:4959..5309)
                        seen_close_m4 = (
                            ctx.last_m4_dist_cm is not None
                            and ctx.last_m4_dist_cm <= cfg.S4_LOST_NO_FWD_DIST_CM
                        )
                        if seen_close_m4:
                            if ctx.lost_marker_frames <= 45:
                                # <=85cm 失鎖時先微後退拉寬視野，並沿最後 Y/X 誤差以夠力速度尋回 M4
                                if ctx.last_m4_dist_cm <= cfg.S4_LOST_BACKOFF_DIST_CM and ctx.lost_marker_frames <= 25:
                                    fwd_speed = -12
                                else:
                                    fwd_speed = 0
                                if ctx.last_lost_y_err < -5.0:
                                    up_speed = -18
                                elif ctx.last_lost_y_err > 5.0:
                                    up_speed = 18
                                else:
                                    up_speed = height_hold_rc(
                                        s4_alt, cfg.S4_CRUISE_HEIGHT_CM, tol_cm=10.0, kp=0.7, min_rc=14, max_rc=18
                                    )
                                if abs(ctx.last_lost_x_err) > 6.0 and ctx.lost_marker_frames <= 30:
                                    lr_speed = 14 if ctx.last_lost_x_err > 0 else -14
                                status_text = (
                                    f"S4 Re-acq Close M{cfg.ARUCO_ID_LAND} (lastZ={ctx.last_m4_dist_cm:.0f}cm, "
                                    f"lastY={ctx.last_lost_y_err:+.0f}) ({ctx.lost_marker_frames}/45)"
                                )
                            else:
                                lr_speed, fwd_speed, up_speed = 0, 0, 0
                                status_text = (
                                    f"S4 Lost Close M{cfg.ARUCO_ID_LAND} (lastZ={ctx.last_m4_dist_cm:.0f}cm) -> SAFE HOVER"
                                )
                        else:
                            # 尚未看過近距 M4：才允許溫和前探搜尋（上限 75 幀），過桌時以氣壓定高防 ToF 暴衝
                            up_speed = height_hold_rc(
                                s4_alt, cfg.S4_CRUISE_HEIGHT_CM, tol_cm=10.0, kp=0.7, min_rc=14, max_rc=18
                            )
                            if ctx.lost_marker_frames <= cfg.S4_APPROACH_SEEK_MAX_FRAMES:
                                fwd_speed = cfg.S4_APPROACH_FWD_RC
                                if ctx.lost_marker_frames <= 30 and abs(ctx.last_lost_x_err) > 6.0:
                                    lr_speed = 13 if ctx.last_lost_x_err > 0 else -13
                            status_text = f"S4 Seeking {side.upper()} M{cfg.ARUCO_ID_LAND} ({ctx.lost_marker_frames}/{cfg.S4_APPROACH_SEEK_MAX_FRAMES})"
                        debug_detail = status_text

            elif ctx.state == MISSION_DONE:
                status_text = f"MISSION COMPLETE! Wall:{ctx.wall_route} | S4:{ctx.stage4_doll} ({ctx.land_side})"
                debug_detail = status_text

            # ==========================================================
            # 全域高度安全夾限與急停保護
            # ==========================================================
            if up_speed < 0 and 0 < tof_cm < cfg.MIN_SAFE_TOF_CM:
                up_speed = 0
            if up_speed > 0 and corr_baro > cfg.MAX_SAFE_HEIGHT_CM:
                up_speed = 0

            if ctx.manual_hold:
                lr_speed, fwd_speed, up_speed, yaw_cmd = 0, 0, 0, 0
                status_text = "[HOLD] Emergency Hover Locked - Press [g] to Resume or [2] Land"

            rc_out = (lr_speed, fwd_speed, up_speed, yaw_cmd)

            if work_mask is not None:
                draw_wall_overlay(display_frame, tracks, plan, work_scale, rc_out, offset_tol_cfg)
            else:
                cv2.drawMarker(display_frame, (w_img // 2, h_img // 2), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)

            mode_tag = "HOLD" if ctx.manual_hold else ("DRY-RUN" if ctx.dry_run else ("FLYING" if ctx.is_flying else "IDLE"))
            st_name = STATE_NAMES.get(ctx.state, str(ctx.state))
            cv2.putText(
                display_frame,
                f"[{mode_tag}] STG{state_to_stage(ctx.state)}:{st_name} | Wall:{ctx.wall_route or '?'} | S4:{ctx.land_side or '?'} | {loop_fps:.0f}FPS",
                (15, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 200, 0), 2,
            )
            cv2.putText(
                display_frame, status_text,
                (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (0, 255, 0), 2,
            )
            cv2.putText(
                display_frame,
                f"RC:[LR:{lr_speed:+d} FB:{fwd_speed:+d} UD:{up_speed:+d} YAW:{yaw_cmd:+d}] H:{height_cm} ToF:{tof_cm} Yaw:{curr_yaw:.0f}",
                (15, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2,
            )
            if ctx.takeoff_error_msg:
                cv2.rectangle(display_frame, (10, 94), (min(w_img - 10, 940), 124), (20, 20, 170), -1)
                cv2.putText(
                    display_frame,
                    f"[TAKEOFF ERR] {ctx.takeoff_error_msg[:74]}",
                    (16, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2,
                )

            if now - last_debug_print >= cfg.DEBUG_LOG_INTERVAL:
                last_debug_print = now
                mode_s = "HLD" if ctx.manual_hold else ("DRY" if ctx.dry_run else ("FLY" if ctx.is_flying else "IDL"))
                print(
                    f"[{mode_s}|STG{state_to_stage(ctx.state)}:{st_name}] {debug_detail} => "
                    f"RC(LR:{lr_speed:+d}, FB:{fwd_speed:+d}, UD:{up_speed:+d}, YAW:{yaw_cmd:+d})"
                )

            if work_mask is not None:
                right_panel = work_mask
                right_title = f"MASK ({ctx.wall_route or 'init'})"
            else:
                right_panel = build_dashboard_panel(
                    ctx, mode_tag, status_text, faces, doll_dets, doll_votes, infer_ms,
                    ids_seen_list, rc_out, height_cm, tof_cm, curr_yaw,
                    loop_fps=loop_fps,
                    yolo_every=args.yolo_every,
                    face_every=args.face_every,
                )
                right_title = f"DASHBOARD STG{state_to_stage(ctx.state)}"

            if ctx.recording_on:
                ids_str = ",".join(str(x) for x in ids_seen_list)
                if plan is not None and plan.anchor is not None and work_mask is not None:
                    ax_val = f"{plan.anchor[0]:.1f}"
                    ay_val = f"{plan.anchor[1]:.1f}"
                    wc_x = work_mask.shape[1] / 2.0
                    wc_y = work_mask.shape[0] / 2.0
                    off_val = f"{math.hypot(plan.anchor[0] - wc_x, plan.anchor[1] - wc_y):.1f}"
                else:
                    ax_val, ay_val, off_val = "", "", ""
                recorder.record(
                    display_frame,
                    right_panel,
                    {
                        "mode": mode_tag,
                        "stage": state_to_stage(ctx.state),
                        "state": st_name,
                        "status": plan.status if plan is not None else status_text,
                        "wall_route": ctx.wall_route or "",
                        "stage4_doll": ctx.stage4_doll or "",
                        "face_dist_cm": f"{faces[0].dist_cm:.1f}" if faces else "",
                        "doll_top": doll_dets[0].raw_name if doll_dets else "",
                        "doll_conf": f"{doll_dets[0].conf:.2f}" if doll_dets else "",
                        "tracks_n": len(tracks),
                        "ids_seen": ids_str,
                        "lr": lr_speed,
                        "fb": fwd_speed,
                        "ud": up_speed,
                        "yaw": yaw_cmd,
                        "height_cm": height_cm,
                        "tof_cm": tof_cm,
                        "curr_yaw": curr_yaw,
                        "wall_yaw": ctx.wall_yaw,
                        "cross_err": plan.cross_error if plan is not None else 0.0,
                        "corr": plan.correction if plan is not None else 0.0,
                        "anchor_x": ax_val,
                        "anchor_y": ay_val,
                        "offset_px": off_val,
                        "locked_fork": follower.locked_fork or "",
                        "line_w": f"{ctx.smooth_line_width:.1f}",
                        "ref_line_w": f"{ctx.ref_line_width:.1f}",
                        "thresh": thresh_val,
                        "morph": morph_size,
                        "cruise_spd": cruise_spd_cfg,
                        "slow_spd": slow_spd_cfg,
                        "offset_tol": offset_tol_cfg,
                        "aruco_pad_pct": aruco_pad_pct,
                        "key": ctx.last_key,
                        "rc_src": "hold" if ctx.manual_hold else ("manual" if time.time() <= ctx.manual_cmd_until else "auto"),
                        "sent_lr": ctx.sent_rc[0],
                        "sent_fb": ctx.sent_rc[1],
                        "sent_ud": ctx.sent_rc[2],
                        "sent_yaw": ctx.sent_rc[3],
                    },
                    right_title=right_title,
                )
            ctx.last_key = ""

            cv2.imshow("Final v12 REC (EAB06 4-Stage Autopilot)", display_frame)
            if work_mask is not None:
                cv2.imshow("Binary Mask (Stage 2)", work_mask)

            key = cv2.waitKey(1) & 0xFF
            if key != 255 and key != -1:
                log_key(ctx, recorder, key)
                if key == 27:
                    sync_emergency_land(drone, ctx, cmd_link)
                    break
                handle_keyboard(drone, key, ctx, follower, aruco_pids, face_det, doll_det, cmd_link)
            else:
                # §2.1 移除 ctx.state < MISSION_DONE，確保進入完成狀態後仍持續發送 (0,0,0,0) 懸停不失控！
                if ctx.is_flying and not ctx.dry_run and not ctx.is_busy_cmd:
                    if now > ctx.manual_cmd_until:
                        if ctx.manual_hold:
                            drone.send_rc_control(0, 0, 0, 0)
                        else:
                            drone.send_rc_control(lr_speed, fwd_speed, up_speed, yaw_cmd)
                        last_rc_time = now

    except KeyboardInterrupt:
        sync_emergency_land(drone, ctx, cmd_link)
    finally:
        try:
            doll_det.close()
        except Exception:
            pass
        try:
            recorder.close()
        except Exception:
            pass
        try:
            drone.send_rc_control(0, 0, 0, 0)
        except Exception:
            pass
        try:
            drone.streamoff()
        except Exception:
            pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()