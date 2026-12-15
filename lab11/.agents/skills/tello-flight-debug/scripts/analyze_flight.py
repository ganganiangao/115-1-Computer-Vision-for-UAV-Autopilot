"""Reusable flight telemetry analyzer & key-frame extractor for Tello debug_logs."""

import argparse
import csv
import os


def summarize_csv(csv_path: str) -> None:
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"Total rows: {len(rows)}")

    prev_s = None
    for r in rows:
        if r["state"] != prev_s:
            print(
                f"State {prev_s} -> {r['state']} at F:{r['frame_idx']} "
                f"t={r['elapsed_s']}s mode={r['mode']} status={r['status']}"
            )
            prev_s = r["state"]

    s2 = [r for r in rows if r["state"] == "2" and r["mode"] == "FLYING"]
    if not s2:
        print("No State 2 FLYING rows found.")
        return

    print(
        f"\n--- State 2 FLYING ({len(s2)} frames: "
        f"F:{s2[0]['frame_idx']}..{s2[-1]['frame_idx']}, "
        f"t={s2[0]['elapsed_s']}s..{s2[-1]['elapsed_s']}s) ---"
    )
    last_cat = None
    run_start = None
    run_count = 0
    prev_r = None

    def flush():
        if last_cat is None or run_start is None or prev_r is None:
            return
        print(
            f"  F:{int(run_start['frame_idx']):4d}..{int(prev_r['frame_idx']):4d} ({run_count:3d}f) "
            f"t={float(run_start['elapsed_s']):6.2f}s | {last_cat:34s} | "
            f"trk={run_start['tracks_n']:>2s} cross={run_start['cross_err']:>6s} "
            f"off={run_start['offset_px']:>5s} "
            f"RC=({run_start['lr']:>3s},{run_start['fb']:>3s},{run_start['ud']:>3s},{run_start['yaw']:>3s}) "
            f"H={run_start['height_cm']} ToF={run_start['tof_cm']}"
        )

    for r in s2:
        cat = r["status"].split("(")[0].strip()
        if cat != last_cat:
            flush()
            last_cat = cat
            run_start = r
            run_count = 1
        else:
            run_count += 1
        prev_r = r
    flush()


def extract_frames(video_path: str, frames: list[int], out_dir: str) -> None:
    import cv2  # lazy import so CSV mode works without OpenCV

    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {video_path} ({total} frames)")
    for fidx in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, fidx - 1))
        ok, img = cap.read()
        if ok:
            out_path = os.path.join(out_dir, f"frame_{fidx:04d}.jpg")
            cv2.imwrite(out_path, img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            print(f"Saved {out_path}")
        else:
            print(f"[WARN] Failed to read frame {fidx}")
    cap.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Tello debug_logs CSV / MP4.")
    parser.add_argument("--csv", help="Path to telemetry CSV file")
    parser.add_argument("--video", help="Path to side-by-side debug MP4 file")
    parser.add_argument("--frames", type=int, nargs="*", default=[], help="1-based frame numbers to extract")
    parser.add_argument("--out-dir", default="extracted_frames", help="Output directory for extracted JPEGs")
    args = parser.parse_args()

    if args.csv:
        summarize_csv(args.csv)
    if args.video and args.frames:
        extract_frames(args.video, args.frames, args.out_dir)


if __name__ == "__main__":
    main()
