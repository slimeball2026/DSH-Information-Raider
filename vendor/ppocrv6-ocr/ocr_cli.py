# -*- coding: utf-8 -*-
"""JSON CLI wrapper around ocr_engine for the DSH plugin.

Usage:
  python ocr_cli.py <image_path> [--models DIR] [--det-limit N] [--rec-w N]
                    [--threads N] [--json-out FILE]

Always writes a single JSON object to stdout (UTF-8). Model directory defaults
to DSH_PPOCRV6_MODELS, then the plugin's models.path, then the legacy ShareX
path — see ocr_engine.resolve_models_root.
"""
import sys, os, json, argparse

# ensure UTF-8 stdout regardless of console code page
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)

import ocr_engine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--models", default=None,
                    help="model dir (default: DSH_PPOCRV6_MODELS / models.path / ShareX)")
    ap.add_argument("--det-limit", type=int, default=0,
                    help="max long side entering the detector; 0 = auto (no downscale)")
    ap.add_argument("--rec-w", type=int, default=640)
    ap.add_argument("--threads", type=int, default=None,
                    help="ONNX threads per session (default min(4, cores))")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    try:
        pipe = ocr_engine.Pipeline(a.models, a.det_limit or None, rec_w=a.rec_w,
                                   num_threads=a.threads, quiet=True)
        img = ocr_engine.imread_unicode(a.image)
        if img is None:
            raise RuntimeError("cannot read image: " + a.image)
        res = pipe.ocr_array(img)
        out = {
            "ok": True,
            "image": a.image,
            "models": pipe.models_root,
            "models_source": pipe.models_source,
            # det_limit: configured value (0 = auto); det_limit_used: what this
            # image actually got. Keeping both integer keeps the tool schema happy
            # and still says whether a downscale happened.
            "det_limit": pipe.det_limit,
            "det_limit_used": pipe.det_limit_for(img),
            "threads": pipe.num_threads,
            "n_lines": len(res),
            "text": "\n".join(r["text"] for r in res),
            "lines": res,
        }
    except Exception as e:
        out = {"ok": False, "image": a.image, "error": f"{type(e).__name__}: {e}"}
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    else:
        sys.stdout.write(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
