# -*- coding: utf-8 -*-
"""
Video burned-in subtitle OCR bridge for the PP-OCR plugin.

The PP-OCRv6 model is image-only; this script turns a video into subtitle text:
  1. ffmpeg streams raw BGR frames over a pipe at a fixed interval — nothing is
     written to disk (no %TEMP% writes, no GB of JPEGs, sandbox-friendly),
  2. only the bottom band (where burned subtitles sit) is kept,
  3. the band is OCR'd with the PP-OCRv6 ONNX engine; the detector resize limit
     defaults to the actual band width so the band is never downscaled,
  4. detection boxes are filtered by geometry / confidence / script so that
     watermark scraps, slide text and single symbols never reach the SRT,
  5. frames that yield no valid box are retried with a slightly taller band,
  6. near-identical consecutive lines are merged into timed segments and an SRT.

Band selection, from most to least precise:
  --band-top / --band-height   absolute pixels (e.g. 915 / 120), the exact way
  --bottom                     fraction of frame height from the bottom (0.25)

Parallelism: --workers OCR threads share one engine whose ONNX sessions are
pinned to --threads threads. Default workers=min(4, cores), threads=1, i.e. the
same shape the retrospective found optimal, without multiprocessing.Pool.

Usage:
  python ocr_video_subs.py <video> [--models DIR] [--interval 0.5]
        [--bottom 0.25 | --band-top Y --band-height H]
        [--start SEC] [--duration SEC] [--det-limit 0] [--pad 0]
        [--workers N] [--threads N] [--rec-w N] [--ffmpeg PATH]
        [--keep-frames DIR] [--json-out FILE] [--srt-out FILE]
        [--stats-out FILE] [--frame-log FILE]

stdout: one UTF-8 JSON object {ok, video, interval, ..., n_segments, segments, srt}
"""
import sys, os, json, argparse, subprocess, shutil, time, re, difflib

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)

import numpy as np
import cv2
import ocr_engine


# Geometry / confidence thresholds (full-frame coordinates). Kept as constants
# on purpose: they are tuned, not user-facing knobs.
MIN_BOX_H_FRAC = 0.030   # box height >= 3% of frame height
MIN_BOX_W_FRAC = 0.100   # box width  >= 10% of frame width
BOTTOM_MIN_FRAC = 0.90   # box bottom edge must be in the lowest 10%
CENTER_L, CENTER_R = 0.18, 0.82
VERT_ASPECT = 2.5        # h > 2.5*w and near bottom => vertical flip artefact
VERT_BOTTOM_FRAC = 0.85
MIN_REC_SCORE = 0.55
FALLBACK_EXTRA = 0.07    # empty frame: retry with a band this much taller
FALLBACK_MAX = 0.35

CJK = re.compile(r"[\u3400-\u9fff\u3040-\u30ff]")


def find_ffmpeg(explicit):
    for c in [explicit, shutil.which("ffmpeg"),
              os.path.join(os.path.dirname(sys.executable), "ffmpeg.exe"),
              os.path.abspath(os.path.join(here, "..", "..", "runtime", "bin", "ffmpeg.exe"))]:
        if c and os.path.exists(c):
            return c
    return None


def find_ffprobe(ffmpeg):
    for c in [os.path.join(os.path.dirname(ffmpeg),
                           "ffprobe.exe" if os.name == "nt" else "ffprobe"),
              shutil.which("ffprobe")]:
        if c and os.path.exists(c):
            return c
    return None


def probe_size(ffprobe, video):
    """(width, height) of the first video stream, or None."""
    if not ffprobe:
        return None
    try:
        r = subprocess.run(
            [ffprobe, "-v", "error", "-protocol_whitelist", "file,pipe", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0", video],
            capture_output=True, text=True, timeout=60)
        line = (r.stdout or "").strip().splitlines()
        if r.returncode == 0 and line:
            w, h = line[0].split(",")[:2]
            return int(w), int(h)
    except Exception:
        pass
    return None


def fmt_ts(sec):
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def clean_text(s):
    s = re.sub(r"\s+", " ", s).strip()
    # drop spaces the CTC decoder inserts between CJK glyphs
    s = re.sub(r"(?<=[\u3400-\u9fff\u3040-\u30ff]) (?=[\u3400-\u9fff\u3040-\u30ff])", "", s)
    s = re.sub(r"(?<=[\u3400-\u9fff]) (?=[，。、！？；：,.!?;:])", "", s)
    return s.strip()


def similar(a, b):
    if a == b:
        return True
    if abs(len(a) - len(b)) > 3:
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.88


def stream_frames(ffmpeg, video, interval, start, duration, w, h):
    """Yield raw BGR frames; nothing touches the filesystem."""
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "file,pipe"]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    if duration > 0:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-i", video, "-vf", f"fps=1/{interval}",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 7)
    fsize = w * h * 3
    try:
        while True:
            buf = proc.stdout.read(fsize)
            if len(buf) < fsize:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
        proc.wait()


def dump_frame(img, t, outdir):
    os.makedirs(outdir, exist_ok=True)
    name = os.path.join(outdir, f"f_{int(t * 1000):07d}.png")
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(name)   # tofile: safe for non-ASCII (Chinese) paths
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--models", default=None,
                    help="model dir (default: DSH_PPOCRV6_MODELS / models.path / bundled models)")
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--bottom", type=float, default=None,
                    help="subtitle band height as a fraction of frame height, from the "
                         "bottom (default 0.25 when no pixel band is given)")
    ap.add_argument("--band-top", type=int, default=None,
                    help="subtitle band top edge in pixels (precise, overrides --bottom)")
    ap.add_argument("--band-height", type=int, default=None,
                    help="subtitle band height in pixels (precise, overrides --bottom)")
    ap.add_argument("--start", type=float, default=0.0, help="seconds into the video")
    ap.add_argument("--duration", type=float, default=0.0,
                    help="only process this many seconds (0 = whole video)")
    ap.add_argument("--det-limit", type=int, default=0,
                    help="max side for detection resize; 0 = auto = the band width, so "
                         "the band is never downscaled")
    ap.add_argument("--pad", type=int, default=0,
                    help="emergency only: add this many black rows under the band (default 0)")
    ap.add_argument("--workers", type=int, default=None,
                    help="OCR threads (default min(4, cores))")
    ap.add_argument("--threads", type=int, default=None,
                    help="ONNX threads per session; default 1 when workers > 1")
    ap.add_argument("--rec-w", type=int, default=640)
    ap.add_argument("--ffmpeg", default=None)
    ap.add_argument("--keep-frames", default=None, metavar="DIR",
                    help="also write every sampled frame here (for eyeballing the band)")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--srt-out", default=None)
    ap.add_argument("--stats-out", default=None)
    ap.add_argument("--frame-log", default=None)
    a = ap.parse_args()

    t_start = time.perf_counter()

    ffmpeg = find_ffmpeg(a.ffmpeg)
    if not ffmpeg:
        print(json.dumps({"ok": False, "error": "ffmpeg not found"}, ensure_ascii=False))
        return
    size = probe_size(find_ffprobe(ffmpeg), a.video)
    if not size:
        hint = "" if os.path.exists(a.video) else f" (file not found: {a.video})"
        print(json.dumps({"ok": False,
                          "error": f"cannot probe video size{hint}"}, ensure_ascii=False))
        return
    W, H = size

    # ---- band geometry (pixels win over fractions) ----
    explicit_band = a.band_height is not None and a.band_height > 0
    if explicit_band and a.band_top is not None and not (0 <= a.band_top < a.band_top + a.band_height <= H):
        print(json.dumps({"ok": False, "error": f"subtitle band must fit within the {H}px video height"}))
        return
    if explicit_band:
        band_h = min(a.band_height, H)
        band_top = a.band_top if a.band_top is not None else H - band_h
        band_top = max(0, min(band_top, H - band_h))
    else:
        bottom = min(0.95, max(0.05, a.bottom if a.bottom is not None else 0.25))
        band_h = max(1, int(round(H * bottom)))
        band_top = H - band_h
    band_bottom = band_top + band_h

    # The detector must see the band at (at least) its native size: any
    # det_limit below the band width downscales it and the glyphs vanish.
    det_limit = a.det_limit if a.det_limit and a.det_limit > 0 else W

    pipe = ocr_engine.Pipeline(a.models, det_limit, rec_w=a.rec_w,
                               num_threads=a.threads, quiet=True)

    def scan(img, y0, y1, pad):
        """Detect subtitle boxes in [y0, y1); returns (kept, band, det_ms)."""
        band = img[y0:y1, :]
        if a.pad > 0:
            band = cv2.copyMakeBorder(band, 0, a.pad, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        td0 = time.perf_counter()
        try:
            boxes = pipe.det(np.ascontiguousarray(band))
        except Exception:
            boxes = []
        dt = (time.perf_counter() - td0) * 1000
        kept = []
        for b in boxes:
            bw = float(np.linalg.norm(b[0, 0] - b[1, 0]))
            bh = float(np.linalg.norm(b[0, 0] - b[3, 0]))
            by_bottom = float(b[:, 0, 1].max()) + y0
            cx = float(np.mean(b[:, 0, 0]))
            if not explicit_band:
                if bh < MIN_BOX_H_FRAC * H or bw < MIN_BOX_W_FRAC * W:
                    continue
                if by_bottom < BOTTOM_MIN_FRAC * H or not (CENTER_L * W < cx < CENTER_R * W):
                    continue
                if bh > VERT_ASPECT * bw and by_bottom > VERT_BOTTOM_FRAC * H:
                    continue   # detector flipped a flat line into a vertical strip
            kept.append((float(b[:, 0, 1].min()) + y0, b))
        kept.sort(key=lambda x: x[0])
        return kept, band, dt

    segments = []
    n_frames = 0
    frames_with_boxes = 0
    frames_with_text = 0
    det_ms_total = 0.0
    rec_ms_total = 0.0
    n_det_calls = 0
    det_samples = []
    frame_rows = []
    dropped_frames = 0

    workers = a.workers if a.workers and a.workers > 0 else min(4, os.cpu_count() or 1)

    # Ordered bounded pipeline: keep at most 2*workers frames in flight so a
    # 2-hour video never sits in RAM, while OCR still overlaps ffmpeg decoding.
    from concurrent.futures import ThreadPoolExecutor

    def recognize(img, t):
        nonlocal n_frames, frames_with_boxes, frames_with_text
        nonlocal det_ms_total, rec_ms_total, n_det_calls
        kept, band, dt = scan(img, band_top, band_bottom, a.pad)
        det_ms_total += dt
        n_det_calls += 1
        det_samples.append(dt)
        if kept:
            frames_with_boxes += 1

        if not kept and not explicit_band:
            # Empty after filtering: retry once with a taller band, which is
            # what reliably catches subtitles that hug the bottom edge.
            extra = int(round(FALLBACK_EXTRA * H))
            alt_h = min(band_h + extra, int(FALLBACK_MAX * H))
            alt_top = max(0, min(band_top - extra, H - alt_h))
            alt_bottom = min(H, alt_top + alt_h)
            kept2, band2, dt2 = scan(img, alt_top, alt_bottom, a.pad)
            det_ms_total += dt2
            n_det_calls += 1
            det_samples.append(dt2)
            if kept2:
                frames_with_boxes += 1
                kept, band = kept2, band2

        parts, scores = [], []
        tr0 = time.perf_counter()
        for _, b in kept:
            crop = ocr_engine.crop_box(band, b)
            if crop.size == 0:
                continue
            txt, sc = pipe.ocr_line(crop)
            txt = clean_text(txt)
            if not txt or sc < MIN_REC_SCORE:
                continue
            if len(txt) < 2 and not CJK.search(txt):
                continue
            parts.append(txt)
            scores.append(sc)
        rec_ms_total += (time.perf_counter() - tr0) * 1000

        text = "\n".join(parts)
        frame_score = float(np.mean(scores)) if scores else 0.0
        if text:
            frames_with_text += 1
        row = {"t": round(t, 2), "text": text.replace("\n", " / "),
               "score": round(frame_score, 4), "kept": len(kept)}
        return t, text, frame_score, row

    t_loop0 = time.perf_counter()
    pending = []

    def drain(upto):
        """Collect finished frames in order and merge them into segments."""
        nonlocal n_frames, dropped_frames
        while pending and (upto is None or len(pending) > upto):
            t, text, frame_score, row = pending.pop(0).result()
            n_frames += 1
            frame_rows.append(row)
            if text:
                if (segments and similar(segments[-1]["text"], text)
                        and t - segments[-1]["to"] <= a.interval * 1.6):
                    segments[-1]["to"] = t + a.interval
                    segments[-1]["score"] = max(segments[-1]["score"], round(frame_score, 4))
                else:
                    segments.append({"from": t, "to": t + a.interval,
                                     "text": text, "score": round(frame_score, 4)})

    if a.keep_frames:
        os.makedirs(a.keep_frames, exist_ok=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            for i, img in enumerate(stream_frames(ffmpeg, a.video, a.interval,
                                                  a.start, a.duration, W, H)):
                t = a.start + i * a.interval
                if a.keep_frames:
                    dump_frame(img, t, a.keep_frames)
                pending.append(pool.submit(recognize, np.ascontiguousarray(img), t))
                drain(2 * workers)
        except BrokenPipeError:
            dropped_frames = 1
        drain(None)
    loop_ms = (time.perf_counter() - t_loop0) * 1000

    # Build SRT
    srt_lines = []
    for k, seg in enumerate(segments, 1):
        srt_lines.append(str(k))
        srt_lines.append(f"{fmt_ts(seg['from'])} --> {fmt_ts(seg['to'])}")
        srt_lines.append(seg["text"])
        srt_lines.append("")
    srt = "\n".join(srt_lines)

    n_chars = sum(len(seg["text"].replace("\n", "")) for seg in segments)
    dets = sorted(det_samples)

    def pct(p):
        if not dets:
            return 0.0
        return round(dets[min(len(dets) - 1, int(len(dets) * p))], 1)

    result = {
        "ok": True,
        "video": a.video,
        "interval": a.interval,
        "band_top": band_top,
        "band_height": band_h,
        "det_limit": det_limit,
        "workers": workers,
        "threads": pipe.num_threads,
        "models": pipe.models_root,
        "models_source": pipe.models_source,
        "n_segments": len(segments),
        "n_chars": n_chars,
        "n_frames": n_frames,
        "frames_with_boxes": frames_with_boxes,
        "frames_with_text": frames_with_text,
        "text_coverage": round(frames_with_text / max(1, n_frames), 3),
        "extract_ms": 0.0,
        "loop_ms": round(loop_ms, 1),
        "wall_ms": round((time.perf_counter() - t_start) * 1000, 1),
        "det_ms_total": round(det_ms_total, 1),
        "rec_ms_total": round(rec_ms_total, 1),
        "avg_det_ms": round(det_ms_total / max(1, n_det_calls), 1),
        "det_p50_ms": pct(0.50),
        "det_p90_ms": pct(0.90),
        "det_p99_ms": pct(0.99),
        "det_max_ms": pct(1.0),
        "segments": segments,
        "srt": srt,
    }

    # Optional diagnostics (never required by the tool contract).
    if a.frame_log:
        import csv
        with open(a.frame_log, "w", encoding="utf-8-sig", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=["t", "text", "score", "kept"])
            wr.writeheader()
            wr.writerows(frame_rows)
    if a.srt_out:
        with open(a.srt_out, "w", encoding="utf-8") as f:
            f.write(srt)
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    if a.stats_out:
        with open(a.stats_out, "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in result.items() if k not in ("segments", "srt")},
                      f, ensure_ascii=False, indent=2)
    sys.stdout.write(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
