"""Thread-safe Tello SDK 指令與安全起降管理模組。

解決 djitellopy 內建 send_control_command / takeoff 在實場反覆出現的三大軟體缺陷：
1. Stale UDP responses queue 未清空（2007 F:1286、2010 F:58、1941、1813）：
   connect() / streamon() / land() 遺留的舊 'ok' 或 'error' 留在 drones[ip]['responses']，
   導致 takeoff 在 0.04s 內誤撿舊 'ok' 印出 "Takeoff complete | Height=0cm | ToF=10cm"，
   立即把 is_flying 設為 True 鎖死 [1] 鍵並原地狂送前進 RC。
2. 內建 4 次連發重試 + time.sleep(diff) Bug：
   失敗時在 0.2s 內連續轟炸 4 筆 takeoff/move_forward 封包，易造成回應錯位或重複前進。
3. 地面閒置逾 15 秒 SDK Watchdog 逾時與無實體離地驗證：
   起飛前先清佇列、送 rc 0 0 0 0 + command 喚醒 SDK，單次乾淨送出 takeoff 並驗證
   實體高度 (H >= 20cm 或 ToF >= 25cm)；若回 'error' 則自動重置 SDK 後重試一次，
   仍失敗則保持 is_flying=False（絕不鎖死 [1]），並輸出完整感測器/序號診斷與畫面警示。
"""

import threading
import time
from typing import Dict, Tuple


def _safe_call(func, default=None):
    try:
        return func()
    except Exception:
        return default


class TelloCommandLink:
    """保護 UDP 8889 指令通道的執行緒安全封裝。"""

    MIN_CMD_INTERVAL_S = 0.12

    def __init__(self, drone):
        self.drone = drone
        self._lock = threading.Lock()
        self._last_cmd_ts = 0.0
        self._last_keepalive_ts = time.time()
        self.drone_sn: str = ""
        self.sdk_ver: str = ""

    def clear_responses(self) -> int:
        """清空 djitellopy UDP 8889 回應緩衝，避免撿到先前指令殘留的 ok / error。"""
        try:
            udp_obj = self.drone.get_own_udp_object()
            resps = udp_obj.get("responses")
            if isinstance(resps, list):
                n = len(resps)
                resps.clear()
                return n
        except Exception:
            pass
        return 0

    def send_cmd(self, cmd: str, timeout: int = 7) -> str:
        """單次乾淨送出 UDP 8889 指令並回傳原始回應字串（不連發重試）。
        注意：djitellopy.Tello 具 @enforce_types，timeout 必須為 int。
        """
        timeout_int = max(1, int(round(timeout)))
        with self._lock:
            wait = self.MIN_CMD_INTERVAL_S - (time.time() - self._last_cmd_ts)
            if wait > 0:
                time.sleep(wait)
            dropped = self.clear_responses()
            if dropped:
                print(f"[SDK] 清除 {dropped} 筆殘留 UDP 回應後送出 '{cmd}'")
            try:
                raw = self.drone.send_command_with_return(cmd, timeout=timeout_int)
                resp = str(raw).strip()
            except Exception as e:
                resp = f"exception: {e}"
            self._last_cmd_ts = time.time()
            return resp

    def send_rc_zero(self) -> None:
        """無回應送出 rc 0 0 0 0（同時可刷新 Tello 15 秒 SDK watchdog，不污染 responses）。"""
        try:
            self.drone.send_rc_control(0, 0, 0, 0)
        except Exception:
            pass

    def tick_idle_keepalive(self, is_flying: bool, dry_run: bool, is_busy_cmd: bool, now: float) -> None:
        """地面待機期間每 8 秒送一次無回應 rc 0 0 0 0，避免 Tello 15 秒閒置退出 SDK 狀態。"""
        if is_flying or dry_run or is_busy_cmd:
            self._last_keepalive_ts = now
            return
        if (now - self._last_keepalive_ts) >= 8.0:
            self._last_keepalive_ts = now
            try:
                # 直接走 send_command_without_return，不影響 sent_rc 統計且不產生 8889 回應封包
                self.drone.send_command_without_return("rc 0 0 0 0")
            except Exception:
                pass

    def get_state_dict(self) -> Dict:
        st = _safe_call(self.drone.get_current_state, {})
        return st if isinstance(st, dict) else {}

    def is_physically_airborne(self) -> Tuple[bool, int, int]:
        """以狀態封包的實際高度 / ToF 判斷無人機是否真的已經離地。"""
        st = self.get_state_dict()
        h = int(st.get("h", _safe_call(self.drone.get_height, 0) or 0))
        tof = int(st.get("tof", _safe_call(self.drone.get_distance_tof, 0) or 0))
        # 在地上時 Tello 固定回報 h=0, tof=10；真正起飛後通常 h>=40~90cm, tof>=50~100cm
        airborne = (h >= 20) or (25 <= tof < 450)
        return airborne, h, tof

    def format_health(self) -> str:
        st = self.get_state_dict()
        if st:
            bat = st.get("bat", "?")
            tl = st.get("templ", "?")
            th = st.get("temph", "?")
            pitch = st.get("pitch", "?")
            roll = st.get("roll", "?")
            yaw = st.get("yaw", "?")
            tof = st.get("tof", "?")
            h = st.get("h", "?")
            agz = st.get("agz", "?")
            sn_part = f" SN={self.drone_sn}" if self.drone_sn else ""
            return (
                f"Bat={bat}% Temp={tl}~{th}°C Pitch={pitch}° Roll={roll}° "
                f"Yaw={yaw}° H={h}cm ToF={tof}cm agz={agz}{sn_part}"
            )
        return (
            f"Bat={_safe_call(self.drone.get_battery, '?')}% "
            f"Temp={_safe_call(self.drone.get_temperature, '?')}°C "
            f"H={_safe_call(self.drone.get_height, '?')}cm "
            f"ToF={_safe_call(self.drone.get_distance_tof, '?')}cm "
            f"Yaw={_safe_call(self.drone.get_yaw, '?')}°"
        )

    def query_identity(self) -> None:
        """查詢 Tello 序號與 SDK 版本（便於現場區分不同機台）。"""
        def _valid(r: str) -> bool:
            low = r.lower()
            return bool(r) and not any(k in low for k in ("error", "abort", "unknown", "exception"))

        if not self.drone_sn:
            r = self.send_cmd("sn?", timeout=2)
            if _valid(r):
                self.drone_sn = r
        if not self.sdk_ver:
            r = self.send_cmd("sdk?", timeout=2)
            if _valid(r):
                self.sdk_ver = r

    def ensure_sdk_ready(self) -> str:
        """送出 rc 0 0 0 0 + command 確保 Tello 處於乾淨的 SDK 待命模式。"""
        self.send_rc_zero()
        time.sleep(0.05)
        resp = self.send_cmd("command", timeout=3)
        return resp

    def _wait_for_liftoff(self, max_wait_s: float = 2.5) -> Tuple[bool, int, int]:
        deadline = time.time() + max_wait_s
        airborne, h, tof = self.is_physically_airborne()
        while not airborne and time.time() < deadline:
            time.sleep(0.1)
            airborne, h, tof = self.is_physically_airborne()
        return airborne, h, tof

    def diagnose_failure(self, raw_resp: str) -> str:
        """輸出詳細診斷並回傳精簡短訊息供 HUD 紅色警示列顯示。"""
        self.query_identity()
        st = self.get_state_dict()
        print(f"[DIAG] Tello 狀態: {self.format_health()} | raw_resp='{raw_resp}'")
        hints = []
        hud_short = f"Takeoff REFUSED ('{raw_resp}')"
        low_resp = raw_resp.lower()

        if st:
            pitch = abs(float(st.get("pitch", 0) or 0))
            roll = abs(float(st.get("roll", 0) or 0))
            temph = float(st.get("temph", 0) or 0)
            bat = float(st.get("bat", 100) or 100)
            agz = float(st.get("agz", -1000) or -1000)
            if pitch > 8 or roll > 8:
                hints.append(f"機身傾角過大/IMU 異常 (pitch={st.get('pitch')}°, roll={st.get('roll')}°)，請放平或用手機 App 做 IMU 校準")
                hud_short = f"IMU/Tilt ERR (P={st.get('pitch')} R={st.get('roll')})"
            if temph >= 88:
                hints.append(f"主板過熱保護 (temph={temph}°C)，請散熱 1~2 分鐘")
                hud_short = f"OVERHEAT ({temph:.0f}C)"
            if bat < 15:
                hints.append(f"電量過低 ({bat}%)，請立即更換電池")
                hud_short = f"LOW BATTERY ({bat:.0f}%)"
            if agz > -600:
                hints.append(f"加速度計 Z 軸異常 (agz={agz}，平放正常約 -1000)，疑似倒置或 IMU 鎖定")
                hud_short = f"IMU LOCK (agz={agz:.0f})"

        if low_resp.startswith("exception:"):
            hints.append(f"程式/SDK 呼叫例外（非無人機硬體問題）：{raw_resp}")
            hud_short = f"SDK EXC: {raw_resp[10:].strip()[:58]}"
        elif "motor" in low_resp:
            hints.append("Tello 回報馬達異常/卡死，請檢查四顆槳葉與馬達是否鬆脫或裝反")
            hud_short = f"MOTOR ERR ({raw_resp})"
        elif "imu" in low_resp:
            hints.append("Tello 回報 IMU 無效，請放平靜置並用手機 Tello App 校正 IMU")
            hud_short = f"IMU INVALID ({raw_resp})"
        elif "battery" in low_resp or "voltage" in low_resp:
            hints.append("Tello 回報電池電壓不足，請更換健康電池")
            hud_short = f"BATT VOLTAGE ERR ({raw_resp})"
        elif "abort" in low_resp:
            hints.append("UDP 8889 無回應逾時，請確認筆電 Wi-Fi 仍連在 Tello 且無其他程式佔用 8889 埠")
            hud_short = "SDK TIMEOUT (check Wi-Fi/8889)"

        if not hints:
            hints.append(
                "Tello 韌體主動拒絕起飛 ('error')，已確認非電腦/程式問題："
                "(1) 優先更換另一顆電池（老化電池待機 60~70% 但起飛瞬間壓降會直接回 error）"
                " (2) 拔電池斷電 10 秒重開解除翻機/保護鎖定"
                " (3) 確認放於有紋理地板（勿放光滑白桌）"
                " (4) 若仍拒飛，開手機 Tello App 可直接看到 DJI 原廠中文錯誤原因"
            )
            hud_short = "TELLO REFUSED ('error'): Swap battery or power-cycle 10s!"

        for h_msg in hints:
            print(f"[DIAG] -> {h_msg}")
        return hud_short

    def safe_takeoff(self) -> Tuple[bool, str, str]:
        """安全起飛：清舊回應 -> 重置 command -> 單次 takeoff -> 實體高度驗證 -> 失敗自動重試 1 次。

        Returns:
            (success, hud_message, raw_response)
        """
        airborne0, h0, tof0 = self.is_physically_airborne()
        if airborne0:
            print(f"[SDK] 無人機已在空中 (H={h0}cm, ToF={tof0}cm)，直接同步為飛行狀態。")
            return True, "", "already_airborne"

        cmd_resp = self.ensure_sdk_ready()
        print(f"[SDK] pre-takeoff 'command' -> '{cmd_resp}' | {self.format_health()}")
        time.sleep(0.15)

        last_resp = ""
        for attempt in (1, 2):
            t0 = time.time()
            resp = self.send_cmd("takeoff", timeout=20)
            dt = time.time() - t0
            last_resp = resp
            print(f"[SDK] takeoff #{attempt} -> '{resp}' ({dt:.2f}s)")

            if "ok" in resp.lower():
                # 關鍵防呆：就算收到 'ok'，也要確認真的離地 (H>=20 或 ToF>=25)，杜絕 0.04s 假起飛！
                airborne, h, tof = self._wait_for_liftoff(max_wait_s=2.5)
                if airborne:
                    self.drone.is_flying = True
                    return True, "", resp
                print(
                    f"[SDK][WARN] takeoff #{attempt} 回傳 'ok' 但機身仍在地面 "
                    f"(H={h}cm, ToF={tof}cm, dt={dt:.2f}s)，判定為假起飛/殘留封包！"
                )
                last_resp = f"ok_but_grounded(H={h},ToF={tof})"
            else:
                # 偶爾 Tello 真的飛起來但 'ok' 封包遺失，用實體高度確認
                airborne, h, tof = self.is_physically_airborne()
                if airborne:
                    print(f"[SDK] takeoff #{attempt} 回傳 '{resp}' 但機身已離地 (H={h}cm, ToF={tof}cm) -> 判定起飛成功！")
                    self.drone.is_flying = True
                    return True, "", resp

            if attempt == 1:
                print(f"[SDK] takeoff #1 失敗 ('{last_resp}')，執行 SDK 復位 (rc0 -> command) 後重試一次...")
                self.send_rc_zero()
                time.sleep(0.2)
                r_cmd = self.send_cmd("command", timeout=3)
                print(f"[SDK] recovery 'command' -> '{r_cmd}'")
                time.sleep(0.35)

        hud_msg = self.diagnose_failure(last_resp)
        return False, hud_msg, last_resp

    def safe_land(self) -> Tuple[bool, str]:
        """安全降落：先停 RC -> 清舊回應 -> 送 land -> 若仍在空中自動補試一次。"""
        last_resp = ""
        for attempt in (1, 2):
            self.send_rc_zero()
            time.sleep(0.15)
            resp = self.send_cmd("land", timeout=12)
            last_resp = resp
            airborne, h, tof = self.is_physically_airborne()
            print(f"[SDK] land #{attempt} -> '{resp}' (H={h}cm, ToF={tof}cm)")
            if ("ok" in resp.lower()) or (not airborne):
                self.drone.is_flying = False
                return True, resp
            if attempt == 1:
                time.sleep(0.25)
        return False, last_resp

    def safe_move_forward(self, dist_cm: int) -> Tuple[bool, str]:
        """安全單次定距前進（清舊回應、不重試，防止重複穿板衝撞）。"""
        dist_cm = int(max(20, min(500, round(dist_cm))))
        self.send_rc_zero()
        time.sleep(0.15)
        timeout = max(8, int(round(dist_cm / 25.0 + 5)))
        resp = self.send_cmd(f"forward {dist_cm}", timeout=timeout)
        print(f"[SDK] forward {dist_cm} -> '{resp}'")
        return ("ok" in resp.lower()), resp
