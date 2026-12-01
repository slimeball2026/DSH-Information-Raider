# -*- coding: utf-8 -*-
"""
Standalone PP-OCRv6 (ONNX) engine: DB text detection + CTC text recognition.
Drives the PP-OCRv6 models installed with ShareX:
  Models\\PP-OCRv6_small_det\\inference.onnx
  Models\\PP-OCRv6_small_rec\\inference.onnx
Self-contained: onnxruntime + opencv + numpy only.

Programmatic use (no file IO needed):

    import ocr_engine
    pipe = ocr_engine.Pipeline()            # models + sessions resolved once
    lines = pipe.ocr_array(bgr_ndarray)     # [{"text","score","box"}]
    text, score = pipe.ocr_line(bgr_crop)   # single line, no detection

Model directory resolution order (first hit wins):
  1. explicit argument (`--models` / `model_root`)
  2. environment variable DSH_PPOCRV6_MODELS  (also DSH_PPOCR_MODELS)
  3. `models.path` pointer file next to this module (first non-comment line)
  4. the bundled runtime/models directory
"""
import os, sys, json, argparse
import numpy as np
import cv2
import onnxruntime as ort


# ---------- model directory resolution ----------
ENV_MODEL_VARS = ("DSH_PPOCRV6_MODELS", "DSH_PPOCR_MODELS")
MODEL_SUBDIRS = ("PP-OCRv6_small_det", "PP-OCRv6_small_rec")
HERE = os.path.dirname(os.path.abspath(__file__))


def is_models_root(path):
    """True when `path` looks like a usable PP-OCRv6 model directory."""
    return bool(path) and all(os.path.isdir(os.path.join(path, d)) for d in MODEL_SUBDIRS)


def models_root_candidates(explicit=None):
    """Yield (source, path) candidates in resolution order, without validating."""
    if explicit:
        yield ("argument", explicit)
    for var in ENV_MODEL_VARS:
        val = os.environ.get(var)
        if val:
            yield (var, val)
    pointer = os.path.join(HERE, "models.path")
    if os.path.isfile(pointer):
        try:
            with open(pointer, "r", encoding="utf-8-sig") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        yield ("models.path", os.path.expandvars(os.path.expanduser(line)))
                        break
        except OSError:
            pass
    yield ("bundled models", os.path.abspath(os.path.join(HERE, "..", "..", "runtime", "models")))


def resolve_models_root(explicit=None, required=True):
    """Return (models_root, source). Raises an actionable error when nothing works.

    An explicit path is authoritative: if it is not a usable model directory we
    fail instead of silently falling back to another model set. Silently running
    the wrong model is worse than failing — that is how PP-OCRv3 gets mistaken
    for PP-OCRv6.
    """
    tried = []
    for source, path in models_root_candidates(explicit):
        path = os.path.abspath(path)
        if is_models_root(path):
            return path, source
        tried.append(f"  {source}: {path}" + ("" if os.path.isdir(path) else "  (missing)"))
        if source == "argument":
            break            # explicit wins or fails; never fall through silently
    if not required:
        return None, "none"
    raise RuntimeError(
        "PP-OCRv6 model directory not found. Tried, in order:\n"
        + "\n".join(tried)
        + "\nFix one of: pass --models DIR / model_root, set DSH_PPOCRV6_MODELS, "
          "or write the directory into "
        + os.path.join(HERE, "models.path")
        + "\nA model directory must contain " + " and ".join(MODEL_SUBDIRS)
          + " (each with inference.onnx)."
    )


# ---------- onnxruntime session helpers ----------
def resolve_num_threads(num_threads=None):
    """Threads per inference session.

    Explicit argument > DSH_PPOCRV6_THREADS > min(4, cpu_count).
    Never defaults to one-session-per-core: parallel callers (several processes
    or a worker pool) would otherwise oversubscribe the CPU by an order of
    magnitude and end up slower than single-threaded.
    """
    if num_threads is None:
        env = os.environ.get("DSH_PPOCRV6_THREADS")
        if env:
            try:
                num_threads = int(env)
            except ValueError:
                num_threads = None
    if num_threads is None or num_threads <= 0:
        num_threads = min(4, os.cpu_count() or 1)
    return max(1, int(num_threads))


def make_session(model_path, num_threads=None):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = resolve_num_threads(num_threads)
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])


# ---------- YAML-ish helpers for inference.yml ----------
def load_char_dict(rec_yml):
    import yaml

    with open(rec_yml, "r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.BaseLoader)
    chars = config.get("PostProcess", {}).get("character_dict")
    if not isinstance(chars, list) or not chars or not all(isinstance(char, str) for char in chars):
        raise RuntimeError("character_dict missing or invalid")
    return chars



# ---------- Detection ----------
class TextDetector:
    def __init__(self, model_path, limit_side_len=0, limit_type="max",
                 thresh=0.2, box_thresh=0.45, max_candidates=3000, unclip_ratio=1.4,
                 num_threads=None):
        self.sess = make_session(model_path, num_threads)
        self.inp = self.sess.get_inputs()[0].name
        self.limit_side_len = limit_side_len      # 0 / None = auto (no downscale)
        self.limit_type = limit_type
        self.thresh = thresh
        self.box_thresh = box_thresh
        self.max_candidates = max_candidates
        self.unclip_ratio = unclip_ratio
        self.num_threads = resolve_num_threads(num_threads)

    def _limit_for(self, h, w):
        """Resolve the resize limit for this image.

        `limit_side_len` is the maximum length of the image's long side as it
        enters the detector. It must be >= the image's own long side, otherwise
        the image is downscaled and small glyphs disappear. auto (0) therefore
        means "do not downscale".
        """
        if self.limit_side_len and self.limit_side_len > 0:
            return int(self.limit_side_len)
        return int(max(h, w))

    def _resize(self, img):
        h, w = img.shape[:2]
        limit = self._limit_for(h, w)
        if self.limit_type == "max":
            long_side = max(h, w)
        else:  # min
            long_side = min(h, w)
        if long_side > limit:
            ratio = float(limit) / long_side
        elif self.limit_type == "min" and min(h, w) < limit:
            ratio = float(limit) / min(h, w)
        else:
            ratio = 1.0
        rw, rh = int(round(w * ratio)), int(round(h * ratio))
        rw = max(32, (rw + 31) // 32 * 32)
        rh = max(32, (rh + 31) // 32 * 32)
        resized = cv2.resize(img, (rw, rh))
        # The 32-multiple rounding stretches each axis by a different factor, so
        # boxes must be mapped back with per-axis scales, NOT with `ratio`.
        return resized, (rw / float(w), rh / float(h))

    def __call__(self, img):
        ori_h, ori_w = img.shape[:2]
        resized, scales = self._resize(img)
        rh, rw = resized.shape[:2]
        x = resized.astype(np.float32)
        x = x[:, :, ::-1]  # BGR->RGB
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        x = (x / 255.0 - mean) / std
        x = x.transpose(2, 0, 1)[None].astype(np.float32)
        prob = self.sess.run(None, {self.inp: x})[0][0, 0]  # [rh,rw]
        return self._boxes_from_bitmap(prob, (rh, rw), (ori_h, ori_w), scales)

    def _boxes_from_bitmap(self, prob, shape, dest_shape, scales):
        sx, sy = scales
        seg = (prob > self.thresh).astype(np.uint8)
        contours, _ = cv2.findContours(seg, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours[: self.max_candidates]:
            pts, sside = self._mini_box(c, prob)
            if pts is None or sside < 3:
                continue
            score = self._box_score(prob, pts)
            if score < self.box_thresh:
                continue
            pts = self._unclip(pts)
            if pts is None:
                continue
            pts = pts.reshape(-1, 1, 2).astype(np.float32)
            pts[:, :, 0] = np.clip(pts[:, :, 0] / sx, 0, dest_shape[1] - 1)
            pts[:, :, 1] = np.clip(pts[:, :, 1] / sy, 0, dest_shape[0] - 1)
            boxes.append(pts.astype(np.int32))
        return boxes

    @staticmethod
    def _mini_box(contour, prob):
        rect = cv2.minAreaRect(contour)
        if rect[1][0] < 3 or rect[1][1] < 3:
            return None, 0
        box = cv2.boxPoints(rect)
        return box, min(rect[1])

    @staticmethod
    def _box_score(prob, box):
        h, w = prob.shape[:2]
        box = box.copy().astype(np.float32)
        xmin = int(np.clip(np.floor(box[:, 0].min()), 0, w - 1))
        xmax = int(np.clip(np.ceil(box[:, 0].max()), 0, w - 1))
        ymin = int(np.clip(np.floor(box[:, 1].min()), 0, h - 1))
        ymax = int(np.clip(np.ceil(box[:, 1].max()), 0, h - 1))
        if xmax <= xmin or ymax <= ymin:
            return 0.0
        mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
        box[:, 0] -= xmin
        box[:, 1] -= ymin
        cv2.fillPoly(mask, [box.reshape(-1, 1, 2).astype(np.int32)], 1)
        return float(cv2.mean(prob[ymin:ymax + 1, xmin:xmax + 1], mask)[0])

    def _unclip(self, box):
        area = cv2.contourArea(box)
        length = cv2.arcLength(box, True)
        if length <= 0:
            return None
        distance = area * self.unclip_ratio / length
        rect = cv2.minAreaRect(box)
        cx, cy = rect[0]
        w, h = rect[1]
        nw, nh = w + 2 * distance, h + 2 * distance
        return cv2.boxPoints(((cx, cy), (nw, nh), rect[2]))


# ---------- Recognition ----------
class TextRecognizer:
    def __init__(self, model_path, char_dict, rec_h=48, rec_w=640, num_threads=None):
        self.sess = make_session(model_path, num_threads)
        self.inp = self.sess.get_inputs()[0].name
        self.rec_h = rec_h
        self.rec_w = rec_w
        self.num_threads = resolve_num_threads(num_threads)
        # PaddleOCR CTC: 0 = blank, then dict, then space
        self.id2char = ["blank"] + list(char_dict) + [" "]
        out_shape = self.sess.get_outputs()[0].shape
        self.nclass = out_shape[-1] if isinstance(out_shape[-1], int) else None

    def _prep(self, img):
        h, w = img.shape[:2]
        ratio = w / float(h)
        max_wh = self.rec_w / float(self.rec_h)
        img_w = int(self.rec_h * max_wh)
        resized_w = min(img_w, int(np.ceil(self.rec_h * ratio)))
        resized_w = max(1, resized_w)
        resized = cv2.resize(img, (resized_w, self.rec_h))
        resized = resized.astype(np.float32).transpose(2, 0, 1) / 255.0
        resized -= 0.5
        resized /= 0.5
        pad = np.zeros((3, self.rec_h, img_w), dtype=np.float32)
        pad[:, :, :resized_w] = resized
        return pad[None]

    def __call__(self, img):
        x = self._prep(img)
        logs = self.sess.run(None, {self.inp: x})[0][0]  # [T, C]
        idx = logs.argmax(axis=1)
        keep = idx != 0
        score = float(logs[keep].max(axis=1).mean()) if keep.any() else 0.0
        chars = []
        prev = -1
        for i in idx:
            i = int(i)
            if i != 0 and i != prev:
                if i < len(self.id2char):
                    chars.append(self.id2char[i])
            prev = i
        return "".join(chars), score


def sort_boxes(boxes):
    # top-to-bottom, then left-to-right
    items = []
    for b in boxes:
        ys = b[:, 0, 1]; xs = b[:, 0, 0]
        items.append((int(np.mean(ys)), int(np.min(xs)), b))
    items.sort(key=lambda t: (t[0] // 16, t[1]))
    return [t[2] for t in items]


def crop_box(img, box):
    pts = box[:, 0, :].astype(np.float32)
    # order: tl,tr,br,bl
    s = pts.sum(axis=1); d = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]; br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]; bl = pts[np.argmax(d)]
    src = np.array([tl, tr, br, bl], dtype=np.float32)
    w = max(int(np.linalg.norm(br - bl)), int(np.linalg.norm(tr - tl)), 1)
    h = max(int(np.linalg.norm(tr - br)), int(np.linalg.norm(tl - bl)), 1)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h))


def imread_unicode(path):
    """cv2.imread fails on non-ASCII paths (Chinese workspace names on Windows)."""
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


# ---------- One-shot pipeline (models loaded once, ndarray in / text out) ----
class Pipeline:
    """Loads det+rec once and serves many images or crops."""

    def __init__(self, models_root=None, det_limit=None, rec_w=640,
                 num_threads=None, quiet=False):
        self.models_root, self.models_source = resolve_models_root(models_root)
        self.num_threads = resolve_num_threads(num_threads)
        det_dir = os.path.join(self.models_root, "PP-OCRv6_small_det")
        rec_dir = os.path.join(self.models_root, "PP-OCRv6_small_rec")
        self.det = TextDetector(os.path.join(det_dir, "inference.onnx"),
                                limit_side_len=det_limit or 0,
                                num_threads=self.num_threads)
        char_dict = load_char_dict(os.path.join(rec_dir, "inference.yml"))
        self.rec = TextRecognizer(os.path.join(rec_dir, "inference.onnx"), char_dict,
                                  rec_w=rec_w, num_threads=self.num_threads)
        self.load_ms = 0.0
        if not quiet:
            print(f"PP-OCRv6 models: {self.models_root}  (source: {self.models_source})",
                  file=sys.stderr)

    @property
    def det_limit(self):
        return self.det.limit_side_len

    def det_limit_for(self, img):
        """The resize limit that will actually be used for this image (0 = auto).

        auto resolves to the image's own long side, i.e. no downscale.
        """
        return self.det._limit_for(img.shape[0], img.shape[1])

    def ocr_line(self, crop):
        """Recognize one already-cropped text line (BGR ndarray)."""
        return self.rec(crop)

    def ocr_array(self, img, min_score=0.0):
        """Detect + recognize every line in a BGR ndarray."""
        out = []
        for b in sort_boxes(self.det(np.ascontiguousarray(img))):
            crop = crop_box(img, b)
            if crop.size == 0:
                continue
            text, sc = self.rec(crop)
            if not text.strip() or sc < min_score:
                continue
            out.append({"text": text, "score": round(sc, 4),
                        "box": b[:, 0, :].tolist()})
        return out

    def ocr_file(self, image_path, min_score=0.0):
        img = imread_unicode(image_path)
        if img is None:
            raise RuntimeError("cannot read image: " + image_path)
        return self.ocr_array(img, min_score=min_score)


def run(image_path, models_root=None, det_limit=None, quiet=False,
        rec_w=640, num_threads=None):
    pipe = Pipeline(models_root, det_limit, rec_w=rec_w,
                    num_threads=num_threads, quiet=quiet)
    out = pipe.ocr_file(image_path)
    if not quiet:
        print(json.dumps({"image": image_path, "models": pipe.models_root,
                          "det_limit": pipe.det_limit or "auto",
                          "n_lines": len(out), "lines": out},
                         ensure_ascii=False, indent=2))
    return out


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="PP-OCRv6 OCR for one image (JSON on stdout).")
    ap.add_argument("image")
    ap.add_argument("--models", default=None,
                    help="model directory; default: DSH_PPOCRV6_MODELS, then models.path, "
                         "then the legacy ShareX path")
    ap.add_argument("--det-limit", type=int, default=0,
                    help="max long side entering the detector; 0 = auto (no downscale)")
    ap.add_argument("--rec-w", type=int, default=640, help="recognizer input width (default 640)")
    ap.add_argument("--threads", type=int, default=None,
                    help="ONNX threads per session; default min(4, cores) or DSH_PPOCRV6_THREADS")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    res = run(a.image, a.models, a.det_limit or None, quiet=bool(a.json_out),
              rec_w=a.rec_w, num_threads=a.threads)
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
