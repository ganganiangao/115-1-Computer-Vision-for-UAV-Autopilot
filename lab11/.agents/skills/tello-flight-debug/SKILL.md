---
name: tello-flight-debug
description: >-
  End-to-end diagnostic and iteration workflow for DJI Tello UAV vision-based
  autopilot flights (Lab11 / Final wall-line following and ArUco alignment).
  Use this skill whenever the user provides flight recordings in debug_logs/
  (.mp4, .csv, _terminal.log), asks to diagnose flight failures, write or update
  fix.md, or create a new fixed flight script (e.g., lab11_<N>_rec.py).
---

# Tello UAV Flight Debug & Iteration Workflow

Follow this 5-step forensic workflow for every flight test iteration so every
fix is backed by telemetry + visual evidence and verified offline before flying.

## 1. Telemetry & Terminal Log Triage

Given a run prefix `debug_logs/run_<tag>_<YYYYMMDD_HHMMSS>`:

1. Read `*_terminal.log` to check battery, state transitions, and manual overrides (`[CMD] 發送 land`).
2. Run the bundled helper script to summarize state transitions and contiguous State 2 status runs:
   ```powershell
   & 'C:\Users\user\anaconda3\python.exe' .agents/skills/tello-flight-debug/scripts/analyze_flight.py --csv debug_logs/run_<tag>_<ts>.csv
   ```
   *(If running inside a restricted sandbox where Anaconda is blocked, use PowerShell `Import-Csv` for CSV triage and run Anaconda with sandbox bypass only for OpenCV frame extraction / replay.)*
3. Flag all anomalies with exact frame ranges (`F:start..end`) and timestamps (`T=..s`):
   - State 1 / State 3 alignment stalls (> 12s)
   - Repeated `CENTER` ↔ `TRACE SLOW` oscillation cycles
   - `UNKNOWN FORK - HOVER`, `LINE END - HOVER`, `LOST RECOVER`, `LOST LINE - HOVER`
   - Sudden `LR`/`UD` sign reversal (possible backwards track lock)
   - Line width (`W`) drift indicating the drone drifted too close/far from the wall

## 2. Visual Frame Forensics (Mandatory)

Never guess root causes from CSV alone. Extract key frames around every anomaly
from the side-by-side `.mp4` (left: camera + HUD + skeleton, right: Binary Mask):

```powershell
& 'C:\Users\user\anaconda3\python.exe' .agents/skills/tello-flight-debug/scripts/analyze_flight.py `
  --video debug_logs/run_<tag>_<ts>.mp4 `
  --frames 1170 1185 1200 1235 1300 `
  --out-dir <scratch_dir>/frames
```

Inspect the extracted `.jpg` frames with `read_file` and verify:
- Is a sharp acute corner (`>` / `<`) producing a solid black triangle spur (`25–35 px`) that creates a fake 3-arm hub?
- Are wall panel seams or shadows creating short spurs off the tape?
- Did `choose_fork()` misclassify a corner and `reject` the active track?
- Did `match_path()` flip onto the reverse-direction track?
- Did the tape thickness in the mask grow noticeably (wall-distance drift)?

## 3. Write / Append Root-Cause Analysis to `fix.md`

Update `fix.md` (append a new versioned section; preserve previous flight history) with:
1. **Improvement verification table** comparing the current run against the previous version.
2. **Issue summary table** sorted by severity, with exact `F:xxxx` frame ranges and `T=xx.xs` timestamps.
3. **Root-cause breakdown** citing both CSV telemetry numbers and visual frame evidence.
4. **Concrete proposed fixes** for the next version.

> **Important Gate**: If the user says 「先寫 fix.md，先不要改 py」 (analyze first, don't edit `.py` yet), STOP after updating `fix.md` and wait for confirmation.

## 4. Create Non-Destructive Versioned Script

When the user approves applying the fixes:
1. **Never overwrite** the previous flight script (`lab11_2_rec.py`, `lab11_3_rec.py`, etc.). Create the next versioned file (`lab11_<N+1>_rec.py`).
2. Update `DebugRecorder(tag="lab11_v<N+1>", ...)` and window titles so new logs are clearly tagged.
3. Keep `debug_recorder.py` CSV fields compatible with previous runs.

## 5. Offline Verification Before Next Flight

Before finishing, verify the new script without needing the drone:
1. Run `py_compile` on the new `.py` file.
2. Replay the real failure frames from the previous `.mp4` through the new `centerlines()`, `choose_fork()`, and `estimate_line_width()` to confirm:
   - Real forks (`RIGHT -> UP-LEFT`, `PEAK -> DOWN`, `BASE -> LEFT`, `LEFT -> STRAIGHT`) still detect cleanly.
   - False forks / acute-corner spurs / wood-seam spurs are eliminated (`blocked=0`).

---

## Domain Cheatsheet (Hard-Won Tello & Lab11 Lessons)

- **Tello RC Deadzone**: `RC < 8~9` often fails to overcome indoor airflow/static friction (caused 22s stall in State 1). Keep ArUco PID `min_output = 8~9` with `kd >= 0.10`.
- **Lateral Lag & Oscillation**: Tello has `0.3–0.5s` lateral velocity lag. Keep cross-track PD well-damped (`LINE_KP ≈ 0.22–0.28`, `LINE_KD ≈ 0.16–0.20`, `CORRECTION_LIMIT ≈ 11`, `CROSS_DEADBAND ≈ 4px`). Avoid low `CENTER_ONLY_OFFSET` with `pid.reset()` which creates a Bang-Bang limit cycle.
- **Wall-Distance Drift**: Without `FB` control in State 2, drifting closer to the wall thickens the tape in pixels and silently amplifies pixel PID gain. Use `distanceTransform` line-width ratio (`ref_w / curr_w`) for gain scaling and gentle `FB` guard.
- **Acute-Corner Black Triangles**: Two thick tapes meeting at ~25° create a `25–35 px` solid black triangle whose skeleton has a 3-way hub `25–30 px` from the tip. Non-border terminal spur pruning (`SPUR_LENGTH`) and `MIN_FORK_ARM_LEN` must exceed this length, while keeping `MIN_BORDER_SPUR ≈ 10` for border thinning ticks.
- **Bidirectional Tracks & Anti-Reverse**: `centerlines()` emits both forward and reverse `Track` objects for unbranched polylines. Always guard `match_path()` against 180° tangent reversal on straight segments, and never overwrite `self.previous` during `UNKNOWN FORK` / `LINE END` states.
