/**
 * PP-OCRv6 local OCR plugin for DeepSeek Harness.
 *
 * Registers two agent tools:
 *   - `ocr_image`           one image in, text + boxes out
 *   - `ocr_video_subtitles` burned-in subtitles from a video, timed SRT out
 *
 * Both run local Python child processes over the PP-OCRv6 ONNX models
 * (DB text detection + CTC text recognition). Fully offline, CPU only.
 *
 * The same engine is directly reusable for batch / custom-pipeline work:
 *   <pluginDir>/ocr_engine.py   library: Pipeline, TextDetector, TextRecognizer
 *   <pluginDir>/ocr_cli.py      one image -> JSON
 *   <pluginDir>/ocr_batch.py    directories of images + parameter sweeps
 * See <pluginDir>/ENTRYPOINT.md. The model directory is resolved from
 * DSH_PPOCRV6_MODELS, then <pluginDir>/models.path, then the bundled model directory.
 *
 * @module @local/ppocrv6-ocr
 */
import { execFile } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import path from 'node:path'

/** Plugin name used by loader diagnostics. */
export const name = 'ppocrv6-ocr'

/** The tool registry is the only required service. */
export const inject = ['tools']

/** Default interpreter that has onnxruntime + opencv + numpy installed. */
const DEFAULT_PYTHON = fileURLToPath(new URL('../../runtime/.venv/Scripts/python.exe', import.meta.url))

/** Absolute path to the JSON CLI that wraps the ONNX engine in this package. */
const SCRIPT_PATH = fileURLToPath(new URL('./ocr_cli.py', import.meta.url))

/** Absolute path to the video burned-subtitle OCR bridge in this package. */
const SCRIPT_VIDEO_PATH = fileURLToPath(new URL('./ocr_video_subs.py', import.meta.url))

/** Absolute path to the batch / parameter-sweep runner in this package. */
const SCRIPT_BATCH_PATH = fileURLToPath(new URL('./ocr_batch.py', import.meta.url))

/** Plugin directory (the three scripts and ENTRYPOINT.md live here). */
const PLUGIN_DIR = path.dirname(SCRIPT_PATH)

/** Human-readable one-line entry-point hint embedded in the tool descriptions. */
const ENTRY_HINT =
  `Batch / custom pipelines: import or run the same engine directly — ` +
  `${PLUGIN_DIR} contains ocr_engine.py (Pipeline / TextDetector / TextRecognizer), ` +
  `ocr_cli.py (one image) and ocr_batch.py (batch + det-limit sweep); see ` +
  `${PLUGIN_DIR}\\ENTRYPOINT.md. Models come from DSH_PPOCRV6_MODELS, then ` +
  `${PLUGIN_DIR}\\models.path, then the bundled model directory — never from rapidocr/PP-OCRv3.`

/** Resolve a possibly-relative path against the calling agent's working directory. */
function resolveInputPath(input, exec) {
  if (!input) throw new Error('path is required')
  if (path.isAbsolute(input)) return input
  let base
  try {
    const session = exec && exec.agent && exec.agent.session
    const wd = session ? exec.agent.ctx.get('workingDirectory') : undefined
    if (wd && session) base = wd.get(session)
  } catch {
    base = undefined
  }
  if (!base) base = process.cwd()
  return path.resolve(base, input)
}

/** Resolve the calling agent's working directory, falling back to the process cwd. */
function resolveBaseDir(exec) {
  try {
    const session = exec && exec.agent && exec.agent.session
    const wd = session ? exec.agent.ctx.get('workingDirectory') : undefined
    if (wd && session) {
      const base = wd.get(session)
      if (base) return base
    }
  } catch {
    /* ignore */
  }
  return process.cwd()
}

/** Run the python CLI and resolve to its parsed JSON object. */
function runOcrPython(python, script, args, timeoutMs) {
  return new Promise((resolve, reject) => {
    execFile(
      python,
      [script, ...args],
      { timeout: timeoutMs, maxBuffer: 64 * 1024 * 1024, windowsHide: true, encoding: 'utf8' },
      (error, stdout, stderr) => {
        if (error) {
          reject(new Error(`OCR process failed: ${error.message}${stderr ? ` | stderr: ${stderr.slice(0, 800)}` : ''}`))
          return
        }
        const text = (stdout || '').trim()
        if (text.length === 0) {
          reject(new Error('OCR process produced no output'))
          return
        }
        try {
          const parsed = JSON.parse(text)
          if (parsed && parsed.ok === false) {
            reject(new Error(parsed.error || 'OCR failed'))
            return
          }
          resolve(parsed)
        } catch (parseError) {
          reject(new Error(`Could not parse OCR output: ${parseError.message}`))
        }
      },
    )
  })
}

/**
 * Register the OCR tools.
 * @param {import('@deepseek-ai/cordis').Context} ctx
 * @param {{ pythonPath?: string, modelRoot?: string, detLimit?: number,
 *           numThreads?: number, workers?: number, timeoutMs?: number,
 *           videoTimeoutMs?: number }} [config]
 */
export function apply(ctx, config = {}) {
  const pythonPath = config.pythonPath || DEFAULT_PYTHON
  const detLimit = Number.isInteger(config.detLimit) ? config.detLimit : 0
  const numThreads = Number.isInteger(config.numThreads) ? config.numThreads : null
  const workers = Number.isInteger(config.workers) ? config.workers : null
  const timeoutMs = Number.isFinite(config.timeoutMs) ? config.timeoutMs : 120000
  // Video OCR scans the whole file at sub-second intervals; give it its own,
  // much larger budget so an 18-minute 1080p video does not time out.
  const videoTimeoutMs = Number.isFinite(config.videoTimeoutMs) ? config.videoTimeoutMs : 1800000

  /** Only forward --models when explicitly configured; otherwise let the Python
   * side resolve DSH_PPOCRV6_MODELS -> models.path -> bundled models. */
  function modelArgs(modelRootOverride) {
    const models = modelRootOverride || config.modelRoot
    return models ? ['--models', models] : []
  }

  ctx.effect(() =>
    ctx.tools.register({
      name: 'ocr_image',
      description:
        'Extract text from an image with the local PP-OCRv6 ONNX OCR model (offline, CPU). ' +
        'Use for screenshots, photos of text, UI captures, or any raster image. ' +
        'Returns the full recognized text plus each line with a confidence score and box. ' +
        ENTRY_HINT,
      parameters: {
        type: 'object',
        additionalProperties: false,
        properties: {
          image_path: {
            type: 'string',
            description: 'Path to the image file. Absolute, or relative to the current working directory.',
          },
          model_root: {
            type: 'string',
            description: 'Optional override for the directory that contains PP-OCRv6_small_det and PP-OCRv6_small_rec.',
          },
          det_limit: {
            type: 'integer',
            description:
              'Max length of the image long side as it enters the detector; the image is ' +
              'downscaled only if its long side exceeds this. Must be >= the image long side, ' +
              'or small text silently disappears. 0 = auto: never downscale (recommended). ' +
              'Lower it only to speed up huge images, never to "fit" a wide image.',
          },
          rec_w: {
            type: 'integer',
            description: 'Recognizer input width for long text lines (default 640; 320 is faster but scores lower on long lines).',
          },
          threads: {
            type: 'integer',
            description: 'ONNX threads per session (default min(4, cores), or DSH_PPOCRV6_THREADS). Set 1 when running many OCR processes in parallel.',
          },
        },
        required: ['image_path'],
      },
      output: {
        schema: {
          type: 'object',
          additionalProperties: false,
          properties: {
            image: { type: 'string' },
            text: { type: 'string' },
            n_lines: { type: 'integer' },
            elapsed_ms: { type: 'integer' },
            models: { type: 'string' },
            models_source: { type: 'string' },
            det_limit: { type: 'integer' },
            det_limit_used: { type: 'integer' },
            threads: { type: 'integer' },
            lines: {
              type: 'array',
              items: {
                type: 'object',
                additionalProperties: false,
                properties: {
                  text: { type: 'string' },
                  score: { type: 'number' },
                  box: { type: 'array', items: { type: 'array', items: { type: 'number' } } },
                },
                required: ['text', 'score', 'box'],
              },
            },
          },
          required: ['image', 'text', 'n_lines', 'lines'],
        },
        render(_args, value) {
          const head = `OCR (${value.n_lines} line${value.n_lines === 1 ? '' : 's'}${value.elapsed_ms ? `, ${value.elapsed_ms} ms` : ''}):\n${value.text}`
          const detail = (value.lines || [])
            .map((line) => `- ${line.text}  (${(line.score * 100).toFixed(1)}%)`)
            .join('\n')
          return [{ type: 'text', text: detail ? `${head}\n\nLines:\n${detail}` : head }]
        },
      },
      async execute(args, exec) {
        const imagePath = resolveInputPath(args.image_path, exec)
        const limit = Number.isInteger(args.det_limit) ? args.det_limit : detLimit
        const recW = Number.isInteger(args.rec_w) ? args.rec_w : 640
        const threads = Number.isInteger(args.threads)
          ? args.threads
          : (Number.isInteger(config.numThreads) ? config.numThreads : null)
        const cliArgs = [
          imagePath,
          ...modelArgs(args.model_root),
          '--det-limit', String(limit),
          '--rec-w', String(recW),
        ]
        if (threads != null) cliArgs.push('--threads', String(threads))
        const started = Date.now()
        const result = await runOcrPython(pythonPath, SCRIPT_PATH, cliArgs, timeoutMs)
        return {
          image: result.image,
          text: result.text,
          n_lines: result.n_lines,
          elapsed_ms: Date.now() - started,
          models: result.models,
          models_source: result.models_source,
          det_limit: result.det_limit,
          det_limit_used: result.det_limit_used,
          threads: result.threads,
          lines: result.lines,
        }
      },
      isConcurrencySafe: () => true,
      timeoutMs: timeoutMs + 15000,
    }),
  )

  // ---- Video burned-in subtitle OCR (image OCR applied frame-by-frame) ----
  ctx.effect(() =>
    ctx.tools.register({
      name: 'ocr_video_subtitles',
      description:
        'Extract BURNED-IN (hardcoded) subtitles from a video by OCR. Streams frames with ' +
        'ffmpeg (nothing is written to disk), OCRs only the subtitle band with the local ' +
        'PP-OCRv6 model, merges near-identical consecutive lines into timed segments, and ' +
        'returns an SRT. Use this when a video has subtitles painted into the pixels (no soft ' +
        'subtitle track) and the ASR-based transcript misses or garbles them. ' +
        ENTRY_HINT,
      parameters: {
        type: 'object',
        additionalProperties: false,
        properties: {
          video_path: {
            type: 'string',
            description: 'Path to a video file (mp4/mkv/webm/mov...). Absolute, or relative to the current working directory.',
          },
          interval: {
            type: 'number',
            description: 'Sampling interval in seconds (default 0.5). Smaller catches short subtitles but is slower.',
          },
          band_top: {
            type: 'integer',
            description:
              'Subtitle band TOP edge in pixels (overrides `bottom`; the most precise way to ' +
              'select the band). Get exact pixels by eyeballing a sampled frame first, e.g. ' +
              'band_top=915 with band_height=120 on 1080p.',
          },
          band_height: {
            type: 'integer',
            description: 'Subtitle band height in pixels, used together with band_top (e.g. 120).',
          },
          bottom: {
            type: 'number',
            description: 'Fallback when no pixel band is given: fraction of frame height treated as the band, from the bottom (default 0.25). Coarse — prefer band_top/band_height.',
          },
          start: {
            type: 'number',
            description: 'Seconds into the video to start sampling (default 0). Use with duration to OCR a window, or to shard a long video across parallel calls.',
          },
          duration: {
            type: 'number',
            description: 'Only process this many seconds from `start` (default: whole video).',
          },
          det_limit: {
            type: 'integer',
            description:
              'Max band size entering the detector; the band is downscaled if it exceeds this. ' +
              'Must be >= the band width in pixels or the glyphs vanish. 0 = auto: the band ' +
              'width itself, so the band is never downscaled (recommended).',
          },
          pad: {
            type: 'integer',
            description: 'Emergency only: extra black rows under the band. 0 = off (recommended). Try 16–24 only if a subtitle still hugs the very bottom edge.',
          },
          workers: {
            type: 'integer',
            description: 'OCR worker threads sharing one engine (default min(4, cores)). Raise for long videos; keep workers × threads ≈ core count.',
          },
          threads: {
            type: 'integer',
            description: 'ONNX threads per session (default 1 when workers > 1).',
          },
          rec_w: {
            type: 'integer',
            description: 'Recognizer input width (default 640; higher scores on long subtitle lines).',
          },
          model_root: {
            type: 'string',
            description: 'Optional override for the PP-OCRv6 model directory.',
          },
          ffmpeg: {
            type: 'string',
            description: 'Optional ffmpeg executable path. Defaults to PATH, then the ShareX copy.',
          },
          keep_frames: {
            type: 'string',
            description: 'Optional directory to also write every sampled frame (PNG) for eyeballing the band placement.',
          },
          srt_path: {
            type: 'string',
            description: 'Optional path to also write the generated SRT file.',
          },
        },
        required: ['video_path'],
      },
      output: {
        schema: {
          type: 'object',
          additionalProperties: false,
          properties: {
            video: { type: 'string' },
            n_segments: { type: 'integer' },
            n_chars: { type: 'integer' },
            n_frames: { type: 'integer' },
            frames_with_boxes: { type: 'integer' },
            frames_with_text: { type: 'integer' },
            text_coverage: { type: 'number' },
            det_limit: { type: 'integer' },
            band_top: { type: 'integer' },
            band_height: { type: 'integer' },
            workers: { type: 'integer' },
            threads: { type: 'integer' },
            models: { type: 'string' },
            models_source: { type: 'string' },
            avg_det_ms: { type: 'number' },
            det_p50_ms: { type: 'number' },
            det_p90_ms: { type: 'number' },
            det_p99_ms: { type: 'number' },
            det_max_ms: { type: 'number' },
            det_ms_total: { type: 'number' },
            rec_ms_total: { type: 'number' },
            loop_ms: { type: 'number' },
            wall_ms: { type: 'number' },
            elapsed_ms: { type: 'integer' },
            srt: { type: 'string' },
            segments: {
              type: 'array',
              items: {
                type: 'object',
                additionalProperties: false,
                properties: {
                  from: { type: 'number' },
                  to: { type: 'number' },
                  text: { type: 'string' },
                  score: { type: 'number' },
                },
                required: ['from', 'to', 'text', 'score'],
              },
            },
          },
          required: ['video', 'n_segments', 'srt', 'segments'],
        },
        render(_args, value) {
          const secs = value.elapsed_ms ? `${(value.elapsed_ms / 1000).toFixed(1)} s` : '—'
          let head = `Video subtitle OCR: ${value.n_segments} segment${value.n_segments === 1 ? '' : 's'} (${secs})`
          if (value.n_frames != null) {
            const cov = value.text_coverage != null ? ` (${(value.text_coverage * 100).toFixed(1)}%)` : ''
            head += `\nframes ${value.n_frames} · text ${value.frames_with_text ?? '?'}${cov} · det ${value.avg_det_ms ?? '?'} ms/f · total ${secs}`
          }
          return [{ type: 'text', text: `${head}\n\n${value.srt}` }]
        },
      },
      async execute(args, exec) {
        const videoPath = resolveInputPath(args.video_path, exec)
        const interval = Number.isFinite(args.interval) ? args.interval : 0.5
        const cliArgs = [
          videoPath,
          ...modelArgs(args.model_root),
          '--interval', String(interval),
        ]
        if (Number.isInteger(args.band_top)) cliArgs.push('--band-top', String(args.band_top))
        if (Number.isInteger(args.band_height)) cliArgs.push('--band-height', String(args.band_height))
        if (Number.isFinite(args.bottom)) cliArgs.push('--bottom', String(args.bottom))
        if (Number.isFinite(args.start)) cliArgs.push('--start', String(args.start))
        if (Number.isFinite(args.duration)) cliArgs.push('--duration', String(args.duration))
        cliArgs.push('--det-limit', String(Number.isInteger(args.det_limit) ? args.det_limit : 0))
        if (Number.isInteger(args.pad)) cliArgs.push('--pad', String(args.pad))
        if (Number.isInteger(args.workers)) cliArgs.push('--workers', String(args.workers))
        else if (Number.isInteger(config.workers)) cliArgs.push('--workers', String(config.workers))
        if (Number.isInteger(args.threads)) cliArgs.push('--threads', String(args.threads))
        else if (Number.isInteger(config.numThreads)) cliArgs.push('--threads', String(config.numThreads))
        if (Number.isInteger(args.rec_w)) cliArgs.push('--rec-w', String(args.rec_w))
        if (typeof args.ffmpeg === 'string' && args.ffmpeg) cliArgs.push('--ffmpeg', args.ffmpeg)
        if (typeof args.keep_frames === 'string' && args.keep_frames) {
          cliArgs.push('--keep-frames', resolveInputPath(args.keep_frames, exec))
        }
        if (typeof args.srt_path === 'string' && args.srt_path) {
          cliArgs.push('--srt-out', resolveInputPath(args.srt_path, exec))
        }
        const started = Date.now()
        const result = await runOcrPython(pythonPath, SCRIPT_VIDEO_PATH, cliArgs, videoTimeoutMs)
        return {
          video: result.video,
          n_segments: result.n_segments,
          n_chars: result.n_chars,
          n_frames: result.n_frames,
          frames_with_boxes: result.frames_with_boxes,
          frames_with_text: result.frames_with_text,
          text_coverage: result.text_coverage,
          det_limit: result.det_limit,
          band_top: result.band_top,
          band_height: result.band_height,
          workers: result.workers,
          threads: result.threads,
          models: result.models,
          models_source: result.models_source,
          avg_det_ms: result.avg_det_ms,
          det_p50_ms: result.det_p50_ms,
          det_p90_ms: result.det_p90_ms,
          det_p99_ms: result.det_p99_ms,
          det_max_ms: result.det_max_ms,
          det_ms_total: result.det_ms_total,
          rec_ms_total: result.rec_ms_total,
          loop_ms: result.loop_ms,
          wall_ms: result.wall_ms,
          elapsed_ms: Date.now() - started,
          srt: result.srt,
          segments: result.segments,
        }
      },
      isConcurrencySafe: () => true,
      timeoutMs: videoTimeoutMs + 15000,
    }),
  )
}
