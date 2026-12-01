# -*- coding: utf-8 -*-
"""Regression tests for the PP-OCRv6 plugin. Run: python tests/test_ocr.py

Covers the bugs fixed in 0.2.0:
  1. box coordinates were back-mapped with a single isotropic `ratio` that was
     multiplied instead of divided -> crops were shifted/scaled, so text came out
     truncated or empty depending on det_limit (looked like a det_limit problem);
  2. det_limit defaulted to 960 for ocr_image, silently downscaling 1080p+ images;
  3. no thread control -> one session grabbed every core;
  4. the model directory was hardcoded in four places;
  5. video OCR needed %TEMP% writes and had no pixel-level band parameter.
"""
import sys, os, io, json, subprocess, tempfile, contextlib

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN = os.path.dirname(HERE)
sys.path.insert(0, PLUGIN)

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

import ocr_engine

FONT = r"C:\Windows\Fonts\msyh.ttc"
TEXT = "因为你可能就差那块盾或那把剑来救命，它却落在得分区外"
FAILS = []
CHECKS = [0]


def check(name, ok, detail=""):
    CHECKS[0] += 1
    if not ok:
        FAILS.append(f"{name} {detail}")
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")


def make_band(width, height, text_y, px=46):
    pil = Image.new("RGB", (width, height), (8, 8, 8))
    d = ImageDraw.Draw(pil)
    font = ImageFont.truetype(FONT, px)
    bb = d.textbbox((0, 0), TEXT, font=font)
    d.text(((width - (bb[2] - bb[0])) // 2, text_y), TEXT, font=font, fill=(245, 245, 245))
    # ground-truth ink box of the drawn glyphs
    ink = d.textbbox(((width - (bb[2] - bb[0])) // 2, text_y), TEXT, font=font)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR), ink


def run_py(args):
    """Run a python CLI and decode its UTF-8 output (never the GBK console code page)."""
    return subprocess.run([sys.executable, *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def main():
    models, source = ocr_engine.resolve_models_root()
    print(f"models: {models} (via {source})")
    check("models directory resolves", ocr_engine.is_models_root(models), source)
    # one scratch dir for this run, created before any directory snapshot
    scratch = tempfile.mkdtemp(prefix="ocrtest_", dir=PLUGIN)

    # ---- 1. box geometry: y must follow the text, not the 32-px rounding ----
    print("\n[1] box coordinates track the real text position")
    for limit, w, h, text_y in [(0, 1920, 120, 35), (0, 1920, 200, 75),
                                (1280, 1920, 200, 75), (0, 1920, 500, 220)]:
        band, ink = make_band(w, h, text_y)
        det = ocr_engine.TextDetector(os.path.join(models, "PP-OCRv6_small_det", "inference.onnx"),
                                      limit_side_len=limit, num_threads=1)
        boxes = det(band)
        if not boxes:
            check(f"band {w}x{h} limit={limit or 'auto'} detects a box", False)
            continue
        ys = [int(p[1]) for b in boxes for p in b[:, 0, :]]
        got = (min(ys), max(ys))
        # allow the detector's own clip/unclip slack, but not a scale error
        ok = abs(got[0] - ink[1]) <= 10 and abs(got[1] - ink[3]) <= 10
        check(f"band {w}x{h} limit={limit or 'auto'} box y={got} ~ ink {ink[1]}..{ink[3]}", ok)

    # ---- 2. det_limit semantics ----
    print("\n[2] det_limit: 0 = never downscale, and a small value must not corrupt text")
    band, _ = make_band(1920, 120, 35)
    auto = ocr_engine.Pipeline(models, None, num_threads=1, quiet=True)
    check("auto resolves to the image width", auto.det_limit_for(band) == 1920,
          str(auto.det_limit_for(band)))
    for limit in (1920, 1600, 960):
        pipe = ocr_engine.Pipeline(models, limit, num_threads=1, quiet=True)
        lines = pipe.ocr_array(band)
        joined = " ".join(l["text"] for l in lines)
        check(f"det_limit={limit} reads the full line", TEXT in joined, repr(joined[:30]))

    # ---- 3. threads ----
    print("\n[3] thread control")
    default_threads = ocr_engine.resolve_num_threads()
    check("default threads = min(4, cores)", default_threads == min(4, os.cpu_count()),
          str(default_threads))
    os.environ["DSH_PPOCRV6_THREADS"] = "2"
    check("env var overrides", ocr_engine.resolve_num_threads() == 2)
    check("explicit argument wins", ocr_engine.resolve_num_threads(7) == 7)
    del os.environ["DSH_PPOCRV6_THREADS"]
    det = ocr_engine.TextDetector(os.path.join(models, "PP-OCRv6_small_det", "inference.onnx"),
                                  num_threads=1)
    so = det.sess.get_session_options()
    check("session honours num_threads=1", so.intra_op_num_threads == 1,
          str(so.intra_op_num_threads))

    # ---- 4. model resolution ----
    print("\n[4] model directory resolution")
    os.environ["DSH_PPOCRV6_MODELS"] = models
    got, src = ocr_engine.resolve_models_root()
    check("env var is used", src == "DSH_PPOCRV6_MODELS", src)
    del os.environ["DSH_PPOCRV6_MODELS"]
    got, src = ocr_engine.resolve_models_root()
    check("models.path pointer file is used", src == "models.path", src)
    try:
        ocr_engine.resolve_models_root(r"C:\definitely\not\here")
        check("invalid explicit path raises", False, "silently fell back")
    except RuntimeError as e:
        check("invalid explicit path raises (no silent wrong model)",
              "not found" in str(e) and "PP-OCRv6_small_det" in str(e))

    # ---- 5. video pipeline: no temp files, pixel band, windowed ----
    print("\n[5] video pipeline")
    clip = os.path.join(HERE, "subs_test.mp4")
    if not os.path.exists(clip):
        check("test clip present (run tests/make_clip.py)", False)
    else:
        script = os.path.join(PLUGIN, "ocr_video_subs.py")
        started = set(os.listdir(PLUGIN))
        out_json = os.path.join(scratch, "o.json")
        r = run_py([script, clip, "--band-top", "915",
                    "--band-height", "130", "--interval", "0.5",
                    "--workers", "3", "--threads", "1",
                    "--json-out", out_json])
        check("video run succeeds", r.returncode == 0, r.stderr[-200:])
        if r.returncode == 0:
            data = json.load(open(out_json, encoding="utf-8"))
            check("finds all 4 subtitle segments", data["n_segments"] == 4,
                  str(data["n_segments"]))
            check("det_limit defaults to the band width", data["det_limit"] == 1920,
                  str(data["det_limit"]))
            check("band reported in pixels", (data["band_top"], data["band_height"]) == (915, 130))
            first = data["segments"][0]["text"] if data["segments"] else ""
            check("text is exact", first == "因为你可能就差那块盾或那把剑来救命", repr(first))
            check("no scratch directory in the plugin dir",
                  set(os.listdir(PLUGIN)) == set(started))
        # windowed run keeps absolute timestamps
        out_len = os.path.join(scratch, "len.json")
        r = run_py([script, clip, "--start", "4", "--duration", "2",
                    "--interval", "0.5", "--json-out", out_len])
        if r.returncode == 0:
            data = json.load(open(out_len, encoding="utf-8"))
            seg = data["segments"][0]
            check("windowed run keeps absolute timestamps",
                  abs(seg["from"] - 4.0) < 0.01 and abs(seg["to"] - 6.0) < 0.01,
                  f"{seg['from']}-{seg['to']}")

    # ---- 6. batch entry point ----
    print("\n[6] batch entry point")
    batch = os.path.join(PLUGIN, "ocr_batch.py")
    frames_dir = os.path.join(HERE, "frames")
    if os.path.isdir(frames_dir):
        out = os.path.join(scratch, "b.json")
        r = run_py([batch, frames_dir, "--workers", "2", "--out", out])
        check("batch succeeds", r.returncode == 0, r.stderr[-200:])
        if r.returncode == 0:
            rep = json.load(open(out, encoding="utf-8"))
            check("batch reports a throughput", rep["images_per_s"] > 0,
                  f"{rep['images_per_s']}/s")
            check("batch uses 1 thread per worker when parallel", rep["threads"] == 1,
                  str(rep["threads"]))
        single = os.path.join(frames_dir, sorted(os.listdir(frames_dir))[0])
        r = run_py([batch, single, "--sweep", "--sweep-limits", "960,auto"])
        check("sweep runs", r.returncode == 0, r.stderr[-200:])

    # tidy up the scratch dir this run created
    import shutil
    shutil.rmtree(scratch, ignore_errors=True)

    print(f"\n{CHECKS[0] - len(FAILS)}/{CHECKS[0]} checks passed")
    if FAILS:
        print("FAILURES:")
        for f in FAILS:
            print("  -", f)
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sys.exit(main())
