# -*- coding: utf-8 -*-
"""Batch / parameter-sweep OCR entry point for the PP-OCRv6 plugin.

Two modes, both offline and both using the same engine as the `ocr_image` tool:

  # 1. batch a directory of images (or a video's extracted frames)
  python ocr_batch.py frames/ --workers 3 --out results.jsonl

  # 2. parameter sweep: the "参数 x 结果" table, before touching the architecture
  python ocr_batch.py band.png --sweep

Sweep prints, for one image, one row per det-limit / rec-width combination:
lines found, characters, mean score and milliseconds. If the highest limit wins
by a wide margin, the problem is the resize limit — not the pipeline design.

Notes that matter on Windows + a sandboxed agent:
  * never uses multiprocessing.Pool (named pipes are denied in sandboxes);
    parallelism is a thread pool over onnxruntime, which releases the GIL;
  * every session gets DSH_PPOCRV6_THREADS / --threads threads, so workers x
    threads stays near the core count instead of oversubscribing it;
  * images are decoded with np.fromfile, so non-ASCII (Chinese) paths work;
  * stdout is reconfigured to UTF-8 so Chinese never turns into mojibake.

Usage:
  python ocr_batch.py <dir|glob|image...> [--workers N] [--det-limit N]
        [--rec-w N] [--threads N] [--models DIR] [--out FILE] [--sweep]
        [--sweep-limits 960,1600,1920,auto] [--baseline]
"""
import sys, os, glob, json, time, argparse, threading

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)

from concurrent.futures import ThreadPoolExecutor

import ocr_engine

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")


def collect_images(paths):
    """Expand directories and globs into a stable list of image files."""
    out = []
    for raw in paths:
        for p in (glob.glob(raw) or [raw]):
            if os.path.isdir(p):
                for name in sorted(os.listdir(p)):
                    if name.lower().endswith(IMAGE_EXT):
                        out.append(os.path.join(p, name))
            elif os.path.isfile(p):
                out.append(p)
    return out


def summarise(lines):
    return {
        "n_lines": len(lines),
        "n_chars": sum(len(l["text"]) for l in lines),
        "mean_score": round(sum(l["score"] for l in lines) / len(lines), 4) if lines else 0.0,
        "text": " / ".join(l["text"] for l in lines),
    }


def do_sweep(images, args):
    """Print a parameter x result table for the first few images."""
    limits = []
    for token in args.sweep_limits.split(","):
        token = token.strip()
        if not token:
            continue
        limits.append(None if token.lower() == "auto" else int(token))
    rec_ws = [int(x) for x in args.sweep_rec_w.split(",") if x.strip()] or [args.rec_w]

    rows = []
    for image in images[: args.sweep_samples]:
        img = ocr_engine.imread_unicode(image)
        if img is None:
            rows.append({"image": image, "error": "cannot read"})
            continue
        h, w = img.shape[:2]
        for limit in limits:
            for rec_w in rec_ws:
                t0 = time.perf_counter()
                pipe = ocr_engine.Pipeline(args.models, limit, rec_w=rec_w,
                                           num_threads=args.threads, quiet=True)
                lines = pipe.ocr_array(img)
                ms = (time.perf_counter() - t0) * 1000
                rows.append({"image": os.path.basename(image), "size": f"{w}x{h}",
                             "det_limit": limit or "auto", "rec_w": rec_w,
                             "ms": round(ms, 1), **summarise(lines)})
    report = {"mode": "sweep", "rows": rows}
    emit(report, args)
    if not args.out:
        print(f"{'image':<22}{'size':<12}{'det_limit':>10}{'rec_w':>7}"
              f"{'lines':>7}{'chars':>7}{'score':>8}{'ms':>8}")
        for r in rows:
            if "error" in r:
                print(f"{r['image']:<22}ERROR: {r['error']}")
                continue
            print(f"{r['image']:<22}{r['size']:<12}{str(r['det_limit']):>10}{r['rec_w']:>7}"
                  f"{r['n_lines']:>7}{r['n_chars']:>7}{r['mean_score']:>8.3f}{r['ms']:>8.0f}")


def do_batch(images, args):
    """OCR every image, optionally with a worker pool; write JSONL + summary."""
    workers = max(1, args.workers)
    # Keep workers x threads near the core count: oversubscription is slower
    # than a single worker, and it looks like "nothing is happening".
    threads = args.threads
    if threads is None:
        threads = 1 if workers > 1 else ocr_engine.resolve_num_threads()

    t_load = time.perf_counter()
    pipe = ocr_engine.Pipeline(args.models, args.det_limit or None, rec_w=args.rec_w,
                               num_threads=threads, quiet=True)
    load_ms = (time.perf_counter() - t_load) * 1000
    print(f"models={pipe.models_root} (source: {pipe.models_source}) "
          f"det_limit={pipe.det_limit or 'auto'} threads={pipe.num_threads} "
          f"workers={workers} images={len(images)}", file=sys.stderr)

    # Warm up once so the per-image timing is not dominated by lazy kernels.
    if images:
        warm = ocr_engine.imread_unicode(images[0])
        if warm is not None:
            pipe.ocr_array(warm[::4, ::4])

    grid = img_grid = None
    if args.grid:
        cols, rows = (int(v) for v in args.grid.lower().split("x"))
        grid = (cols, rows)

    def work(item):
        idx, path = item
        t0 = time.perf_counter()
        try:
            if grid:
                # A grid/sheet image: slice it into cells and OCR each cell in
                # order, so callers do not have to build their own tiler.
                img = ocr_engine.imread_unicode(path)
                if img is None:
                    raise RuntimeError("cannot read image")
                h, w = img.shape[:2]
                cols, rows = grid
                cells = []
                for r in range(rows):
                    for c in range(cols):
                        crop = img[h * r // rows:h * (r + 1) // rows,
                                   w * c // cols:w * (c + 1) // cols]
                        cells.append(" / ".join(l["text"] for l in pipe.ocr_array(crop)))
                return {"i": idx, "image": path, "cells": cells,
                        "ms": round((time.perf_counter() - t0) * 1000, 1)}
            lines = pipe.ocr_file(path)
            return {"i": idx, "image": path, "ms": round((time.perf_counter() - t0) * 1000, 1),
                    **summarise(lines)}
        except Exception as e:
            return {"i": idx, "image": path, "error": f"{type(e).__name__}: {e}"}

    t0 = time.perf_counter()
    items = list(enumerate(images))
    if workers == 1:
        results = [work(it) for it in items]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(work, items))
    wall_ms = (time.perf_counter() - t0) * 1000

    results.sort(key=lambda r: r["i"])
    ok = [r for r in results if "error" not in r]
    fps = len(results) / (wall_ms / 1000.0) if wall_ms else 0.0
    summary = {
        "mode": "batch",
        "models": pipe.models_root,
        "models_source": pipe.models_source,
        "det_limit": pipe.det_limit or "auto",
        "rec_w": args.rec_w,
        "threads": pipe.num_threads,
        "workers": workers,
        "n_images": len(results),
        "n_ok": len(ok),
        "n_failed": len(results) - len(ok),
        "load_ms": round(load_ms, 1),
        "wall_ms": round(wall_ms, 1),
        "images_per_s": round(fps, 2),
        "results": results,
    }
    emit(summary, args)
    print(f"done: {len(ok)}/{len(results)} ok in {wall_ms/1000:.1f}s "
          f"({fps:.2f} images/s, load {load_ms/1000:.1f}s)", file=sys.stderr)
    print(f"baseline check: 1 worker x {pipe.num_threads} threads = {fps:.2f} images/s; "
          f"scale up only if {workers} workers x same threads gives ~{workers}x this.",
          file=sys.stderr)


def emit(report, args):
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"wrote {args.out}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description="Batch / sweep OCR with PP-OCRv6.")
    ap.add_argument("inputs", nargs="+", help="image files, directories or globs")
    ap.add_argument("--models", default=None)
    ap.add_argument("--det-limit", type=int, default=0, help="0 = auto (no downscale)")
    ap.add_argument("--rec-w", type=int, default=640)
    ap.add_argument("--threads", type=int, default=None,
                    help="ONNX threads per session (batch default: 1 when workers > 1)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--grid", default=None, help="treat each image as a COLSxROWS sheet of cells")
    ap.add_argument("--out", default=None, help="write the full report as JSON here")
    ap.add_argument("--sweep", action="store_true", help="parameter table instead of batch OCR")
    ap.add_argument("--sweep-limits", default="960,1600,1920,auto")
    ap.add_argument("--sweep-rec-w", default="320,640")
    ap.add_argument("--sweep-samples", type=int, default=1)
    ap.add_argument("--baseline", action="store_true",
                    help="alias for --workers 1 --threads 1 (measure the single-thread baseline)")
    a = ap.parse_args()

    if a.baseline:
        a.workers, a.threads = 1, 1

    images = collect_images(a.inputs)
    if not images:
        print("no images found for: " + " ".join(a.inputs), file=sys.stderr)
        return 2
    if a.sweep:
        do_sweep(images, a)
    else:
        do_batch(images, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
