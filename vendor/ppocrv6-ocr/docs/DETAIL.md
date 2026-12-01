# PP-OCRv6 local OCR

Adds an **`ocr_image`** tool and an **`ocr_video_subtitles`** tool to the agent.
Both extract text with the **PP-OCRv6** detection + recognition ONNX models —
entirely offline on CPU.

> **Start here:** [`ENTRYPOINT.md`](../ENTRYPOINT.md) has the ready-to-copy call
> strings, the model-directory rules, the `det_limit` semantics and the
> threading recipe. Read it before writing any custom pipeline.

## How it works

- The tools run a bundled `ocr_cli.py` / `ocr_video_subs.py`, which drive
  `ocr_engine.py` (ONNX Runtime + OpenCV) over the two model files
  `PP-OCRv6_small_det/inference.onnx` and `PP-OCRv6_small_rec/inference.onnx`.
- The model directory is resolved in this order: `--models`/`model_root` →
  `DSH_PPOCRV6_MODELS` → `<plugin>/models.path` → the repository’s `runtime/models` directory. The tools report the selected directory and source.
- Default interpreter: `runtime/python/python.exe` from the repository root
  (must have `onnxruntime`, `opencv-python`, `numpy`). Override with
  `config.pythonPath`.

## Tool: `ocr_image`

| Parameter | Type | Required | Meaning |
| --- | --- | --- | --- |
| `image_path` | string | yes | Image path; absolute or relative to the agent working directory. |
| `model_root` | string | no | Directory holding `PP-OCRv6_small_det` and `PP-OCRv6_small_rec`. |
| `det_limit` | integer | no | Max long side entering the detector. **0 = auto = never downscale (default)**. It must be ≥ the image's long side; lowering it silently deletes small text. |
| `rec_w` | integer | no | Recognizer input width (default 640; 320 is faster, scores lower on long lines). |
| `threads` | integer | no | ONNX threads per session (default `min(4, cores)`; set 1 when running many processes). |

Returns: `text` (lines joined by newline), `n_lines`, per-line `lines[]` with
`text`, `score` (0–1), `box` (4 corner points), `elapsed_ms`, plus `models`,
`models_source`, `det_limit`, `threads`.

## Pitch

- `PP-OCRv6_small` (7.7M params, ~30 MB det+rec) is the tier ShareX bundles.
  On Baidu's benchmark: detection Hmean 84.1, recognition accuracy 81.3 —
  already better than the much larger PP-OCRv5_server.
- For ~2 points more accuracy at ~4.3× the size (~133 MB, slower on CPU),
  download the **PP-OCRv6_medium** det/rec ONNX folders and point `model_root`
  (or `models.path`) at them.
- `PP-OCRv6_tiny` (6.3 MB) is faster but much weaker on handwriting and has no
  Japanese kana.

## Programmatic use (batch, custom crops, sweeps)

```python
import sys; sys.path.insert(0, r"<plugin>")
import ocr_engine

pipe = ocr_engine.Pipeline()            # det+rec loaded once
lines = pipe.ocr_array(bgr_ndarray)     # [{"text","score","box"}]
text, score = pipe.ocr_line(bgr_crop)   # one crop, no detection
img = ocr_engine.imread_unicode(path)   # Chinese paths are fine
```

CLI equivalents:

```
python ocr_cli.py <image> [--det-limit 0] [--rec-w 640] [--threads N]
python ocr_batch.py <dir|glob|images...> [--workers N] [--baseline] [--out report.json]
python ocr_batch.py band.png --sweep          # the parameter x result table
```

`ocr_batch.py` never uses `multiprocessing.Pool` (named pipes are denied in a
sandbox); it parallelises with a thread pool over onnxruntime, which releases
the GIL.

## Tool: `ocr_video_subtitles`

Applies the same OCR to video **burned-in (hardcoded) subtitles**.

| Parameter | Type | Required | Meaning |
| --- | --- | --- | --- |
| `video_path` | string | yes | Video file (mp4/mkv/webm/mov…). |
| `interval` | number | no | Frame sampling interval in seconds (default 0.5). |
| `band_top` | integer | no | Subtitle band **top edge in pixels** — precise, overrides `bottom`. |
| `band_height` | integer | no | Subtitle band height in pixels (use with `band_top`, e.g. 120). |
| `bottom` | number | no | Coarse fallback: fraction of height used as the band (default **0.25**). |
| `start` / `duration` | number | no | Sample only a window; use to shard a long video across parallel calls. |
| `det_limit` | integer | no | Max band size entering the detector. **0 = auto = the band width** (default), so the band is never downscaled. |
| `pad` | integer | no | Emergency only: extra black rows under the band (default 0 = off). |
| `workers` | integer | no | OCR threads sharing one engine (default `min(4, cores)`). |
| `threads` | integer | no | ONNX threads per session (default 1 when `workers` > 1). |
| `rec_w` | integer | no | Recognizer input width (default 640). |
| `model_root` | string | no | PP-OCRv6 model directory override. |
| `ffmpeg` | string | no | ffmpeg path; defaults to PATH, then the bundled FFmpeg. |
| `keep_frames` | string | no | Also write every sampled frame (PNG) here, to eyeball the band. |
| `srt_path` | string | no | Also write the SRT to this path. |

Pipeline: ffmpeg **streams raw BGR frames over a pipe** (nothing is written to
disk) → keep only the subtitle band → detect at a resize limit equal to the band
width by default → filter boxes by geometry (height ≥3%·H, width ≥10%·W, bottom
edge in the lowest 10%, horizontal centre 18–82%, no vertical-flip artefacts),
recognizer confidence (≥0.55) and script (≥2 chars or contains CJK) → for frames
that yield no valid box, retry once with a taller band (`+7%`, capped at 35%) →
merge near-identical consecutive lines (fuzzy ≥0.88) into timed segments → SRT.

Returns: `srt`, `segments[]` (`from`,`to`,`text`,`score`), `n_segments`, `n_chars`,
`band_top`, `band_height`, `det_limit`, `workers`, `threads`, and staged stats:
`n_frames`, `frames_with_boxes`, `frames_with_text`, `text_coverage`, `loop_ms`,
`wall_ms`, `det_ms_total`, `rec_ms_total`, `avg_det_ms`, `det_p50_ms`,
`det_p90_ms`, `det_p99_ms`, `det_max_ms`. The status line summarises
`frames N · text M (x%) · det D ms/f · total T s`.

Notes / limitations:

- Defaults are tuned for 1080p burned-in single-line subtitles and need no
  tuning. For a precise band, pass `band_top` + `band_height` in pixels instead
  of guessing a fraction.
- Fixed in 0.2.0: detection boxes were back-mapped with a single isotropic
  `ratio` that was multiplied instead of divided, so any resize corrupted the
  crop — a 1920x130 band at `det_limit=960` returned **0 lines with no error**.
  Boxes now use per-axis scales, and `det_limit=0` (never downscale) is the
  default. See `ENTRYPOINT.md` for the before/after table.
- Text hugging the very bottom edge is handled by the default 0.25 band plus the
  empty-frame retry; if one line is still missed, try `bottom=0.28`, then
  `band_top`/`band_height`, and only as a last resort `pad=16–24`.
- Slide/chart text at the bottom is pushed out by the geometry filter, but a
  frame whose only bottom text *is* chart text can still surface a line.
- Soft subtitle tracks are **not** used; prefer `video_probe`/ASR for those.
- No temporary files are created, so long videos do not need GB of scratch
  space (older versions extracted JPEGs into `<cwd>/.ocr_tmp`).

## Threading (why OCR felt slow)

`onnxruntime` sizes a session to all physical cores by default. Running several
OCR processes then oversubscribes the machine by an order of magnitude and is
**slower than one process**. Sessions here therefore default to
`min(4, cores)` threads and can be pinned per call:

- serial work: leave the default, or set `--threads 4`;
- parallel work: `--workers N --threads 1`, keeping `workers × threads ≈ cores`;
- always benchmark: `ocr_batch.py frames/ --baseline` vs `--workers N`.

## Limitations

- CPU inference: about 1 s per page for the small tier on a typical 4-core CPU.
- The Python interpreter must already have the ONNX stack installed; the plugin
  does not install packages.
- The repository bundles the models. Use `model_root` or `DSH_PPOCRV6_MODELS` to select a different model directory.

## Working with `dsh-video-storyboard`

`dsh-video-storyboard` produces a scene-aware grid + timestamps and extracts
**soft subtitle tracks / ASR** — it has no OCR, and it does not persist
individual frames. So:

- Use `video_probe` / `video_storyboard` for structure, scene context, and soft
  subtitles or ASR.
- When a video has only **burned-in** subtitles (no soft track), use
  `ocr_video_subtitles` on the same file to get a timed SRT.
- Do **not** feed the composited storyboard grid to `ocr_image`: it is
  downscaled, has cell numbers burned in, and mixes many cells — OCR quality is
  poor. OCR full-resolution frames' subtitle band instead (what
  `ocr_video_subtitles` does). If you must OCR a sheet, `ocr_batch.py sheet.png
  --grid 3x3` slices it into cells in reading order first.
- You can still use storyboard's `from`/`to` to know which windows matter, then
  run OCR on those windows (`start`/`duration`, or trim with ffmpeg first).
