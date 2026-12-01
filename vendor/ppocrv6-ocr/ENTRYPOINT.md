# ENTRYPOINT — PP-OCRv6 OCR plugin

Three lines that matter:

```
Models: repository runtime/models directory by default
        DSH_PPOCRV6_MODELS  ->  <plugin>/models.path  ->  <repo>/runtime/models
Call:   python "<plugin>\ocr_cli.py" <image> [--det-limit 0] [--threads N]
Batch:  python "<plugin>\ocr_batch.py" <dir|glob|images...> [--workers N] [--sweep]
```

`<plugin>` is the directory containing this file. `<repo>` is the Information Raider repository root.

## Which model is behind the tool?

The tools `ocr_image` / `ocr_video_subtitles` and every script here load
**PP-OCRv6_small det + rec** from the model directory above.
`rapidocr_onnxruntime` in `~/.dsh/bili-watch/deps/.venv-ocr` is **PP-OCRv3**:
it is the fallback of last resort, never the answer. Searching for a path that
contains `PP-OCRv6` fails (the package is `ppocrv6-ocr`, all lower case) — find
this plugin with `*ocr*` instead, or just read this file.

## Model directory

Resolution order, first hit wins:

1. `--models DIR` / tool `model_root`
2. `DSH_PPOCRV6_MODELS` (or `DSH_PPOCR_MODELS`)
3. `<plugin>/models.path` — first non-comment line is the directory
4. `<repo>/runtime/models`

A model directory must contain `PP-OCRv6_small_det\inference.onnx` and
`PP-OCRv6_small_rec\inference.onnx` (+ `inference.yml`). If none is found, the
error message lists every path that was tried.

## det_limit — what it means now

`det_limit` is the **maximum length of the image's long side as it enters the
detector**. The image is downscaled only when its long side is larger.

- `0` = auto = **never downscale** (recommended, and the default everywhere).
- Set it explicitly only to *speed up* a huge image, knowing that glyphs shrink.

Historical note (fixed in 0.2.0): the engine used to back-map detection boxes
with a single isotropic `ratio` that was *multiplied* instead of divided, so
boxes were wrong whenever the image was resized at all. On a real 1920x130
subtitle band this produced exactly the "det_limit is too small" symptom:

```
det_limit   before 0.2.0                         after 0.2.0
960         0 lines (silent)                     full text
1280        0 lines (silent)                     full text
1600        "因为你可能就差那" (truncated)         full text
1920        full text                            full text
```

The old bug disappeared only at `det_limit == native width` (ratio 1.0), which is
why "det_limit 1920" looked like a magic rule. It was not: it was a workaround
for broken coordinates. Keep `det_limit=0` so no downscale happens at all.

To check a specific image or band, one command:

```
python "<plugin>\ocr_batch.py" band.png --sweep
# image                 size        det_limit  rec_w  lines  chars   score      ms
# real_band.png         1920x130         auto    640      1     17   1.000     235
# real_band.png         1920x130          960    640      2     18   1.000     207
```

## Programmatic use (no file IO, models loaded once)

```python
import sys; sys.path.insert(0, r"<plugin>")
import ocr_engine, cv2, numpy as np

pipe = ocr_engine.Pipeline()                 # det+rec resolved once
lines = pipe.ocr_array(bgr_ndarray)          # [{"text","score","box"}]
text, score = pipe.ocr_line(bgr_crop)        # one crop, no detection

img = ocr_engine.imread_unicode(path)        # safe for Chinese paths
```

`Pipeline(models_root=None, det_limit=None, rec_w=640, num_threads=None)`.
Default `rec_w=640` (320 is ~40% faster but scores lower on long lines).

## Threads and parallelism (this is where the wall-clock time goes)

`onnxruntime` defaults a session to **all physical cores**. Six parallel
processes then oversubscribe a 12-core box ~12x and finish slower than one.

- Sessions default to `min(4, cores)`; override with `--threads N` or
  `DSH_PPOCRV6_THREADS`.
- In parallel, pin sessions to 1 thread per worker: `--workers 6 --threads 1`
  or `ocr_batch.py ... --workers 6`.
- Measure the single-thread baseline first, then check that N workers give ~Nx:
  `ocr_batch.py frames/ --baseline` vs `ocr_batch.py frames/ --workers 6`.

## Windows / sandbox gotchas (already handled here — copy the pattern)

- `cv2.imread` returns `None` for Chinese paths: use `ocr_engine.imread_unicode`
  (`np.fromfile` + `imdecode`); write with `buf.tofile(path)`.
- Never `multiprocessing.Pool` in a sandbox (named pipes are denied,
  `WinError 5`). Use `ThreadPoolExecutor` — onnxruntime releases the GIL.
- Do not write to `%TEMP%`: `ocr_video_subs.py` streams ffmpeg raw BGR frames
  over a pipe and touches no temporary files at all.
- Console mojibake (`��`): every CLI here reconfigures stdout to UTF-8. Seeing
  replacement characters means the *display* is wrong, not the OCR — check the
  `score` (0.99 means the text is fine).

## Video: precise band instead of guessing

```
python "<plugin>\ocr_video_subs.py" video.mp4 --band-top 915 --band-height 120 \
       --interval 0.5 --workers 6 --threads 1 --srt-out subs.srt
```

- `--band-top/--band-height` are absolute pixels and beat the `bottom` fraction;
  get them by sampling one frame (`--keep-frames DIR`) and looking at it.
- `--start/--duration` shard a long video across independent processes.
- Default `det_limit=0` = the band width, so the band is never downscaled.
