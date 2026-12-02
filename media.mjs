import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { randomUUID } from 'node:crypto';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { fetchSubtitle, headersFor, jget } from './vendor/dsh-bili-watch/lib/bili-api.mjs';
import { readCred } from './vendor/dsh-bili-watch/lib/cred.mjs';
import { parseTranscript } from './vendor/dsh-video-storyboard/src/transcript-file.js';

const root = fileURLToPath(new URL('.', import.meta.url));
const python = join(root, 'runtime', '.venv', 'Scripts', 'python.exe');
const worker = join(root, 'worker.py');
const UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36';
const referer = 'https://www.bilibili.com/';
const publicHeaders = { 'User-Agent': UA, Referer: referer };
const MAX_TEXT = 4 * 1024 * 1024;
const localVideo = /\.(?:mp4|m4v|mov|mkv|webm|avi|wmv|flv|ts|m2ts|mpeg|mpg)$/i;

function bounded(value, min, max, label, integer = false) {
  if (!Number.isFinite(value) || value < min || value > max || (integer && !Number.isInteger(value))) {
    throw new Error(`${label} 的范围是 ${min}–${max}${integer ? '，使用整数' : ''}。`);
  }
  return value;
}

function remoteSource(source, part) {
  if (/^BV[0-9A-Za-z]{10}$/u.test(source)) source = `https://www.bilibili.com/video/${source}`;
  let url;
  try { url = new URL(source); } catch { throw new Error('请提供 B 站 BV 号、B 站视频链接或 YouTube 视频链接。'); }
  if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.port) {
    throw new Error('请输入公开的视频链接。');
  }
  if (['www.bilibili.com', 'bilibili.com', 'm.bilibili.com'].includes(url.hostname)) {
    const id = /^\/video\/(BV[0-9A-Za-z]{10}|av[0-9]+)\/?$/u.exec(url.pathname)?.[1];
    if (!id) throw new Error('请使用包含 BV 或 av 视频号的 B 站链接。');
    const p = bounded(part ?? Number(url.searchParams.get('p') ?? 1), 1, 1000, '分 P', true);
    return { platform: 'bilibili', id, part: p, url: `https://www.bilibili.com/video/${id}/?p=${p}` };
  }
  if (url.hostname === 'b23.tv' && /^\/[A-Za-z0-9]+\/?$/u.test(url.pathname)) {
    return { platform: 'bilibili-short', url: `https://b23.tv${url.pathname}` };
  }
  const longYouTube = ['www.youtube.com', 'youtube.com', 'm.youtube.com'].includes(url.hostname);
  const youtubeId = longYouTube && url.pathname === '/watch' ? url.searchParams.get('v')
    : longYouTube && url.pathname.startsWith('/shorts/') ? url.pathname.split('/')[2]
      : url.hostname === 'youtu.be' ? url.pathname.slice(1) : null;
  if (youtubeId && /^[0-9A-Za-z_-]{11}$/u.test(youtubeId)) {
    return { platform: 'youtube', url: `https://www.youtube.com/watch?v=${youtubeId}` };
  }
  throw new Error('支持 B 站和 YouTube 的视频链接。');
}

async function platformOf(source, part, signal) {
  const remote = remoteSource(source, part);
  if (remote.platform !== 'bilibili-short') return remote;
  const response = await fetch(remote.url, { redirect: 'manual', signal: AbortSignal.any([signal, AbortSignal.timeout(10000)]) });
  const redirect = response.headers.get('location');
  await response.body?.cancel();
  if (!redirect) throw new Error('短链未返回视频地址，请使用原始 B 站链接。');
  const resolved = remoteSource(new URL(redirect, remote.url).href, part);
  if (resolved.platform !== 'bilibili') throw new Error('短链未指向 B 站视频。');
  return resolved;
}

async function biliSubtitles(remote, signal) {
  let credential = null;
  if (process.env.INFORMATION_RAIDER_BILI_CREDENTIAL) {
    const result = readCred(process.env.INFORMATION_RAIDER_BILI_CREDENTIAL);
    if (!result.ok) return { status: 'unavailable', detail: 'B 站凭证无法读取或字段不完整。' };
    credential = result.value;
  }
  const headers = headersFor(credential, { ua: UA, ref: referer, anon: publicHeaders });
  const get = (url, requestHeaders) => {
    signal.throwIfAborted();
    return jget(url, { headers: requestHeaders, timeoutMs: 10000 });
  };
  try {
    const query = remote.id.startsWith('BV') ? `bvid=${remote.id}` : `aid=${remote.id.slice(2)}`;
    const response = await get(`https://api.bilibili.com/x/web-interface/view?${query}`, publicHeaders);
    const video = response?.data;
    const page = video?.pages?.[remote.part - 1];
    if (response?.code !== 0 || !page) return { status: 'unavailable', detail: response?.message || '该分 P 不可用。' };
    const result = await fetchSubtitle({ get, ua: UA }, video.aid, page.cid, headers);
    const metadata = { title: video.title, part: remote.part, partTitle: page.part, duration: page.duration };
    if (!result.ok) {
      return { ...metadata, status: /无字幕轨|内容为空/u.test(result.why) ? 'missing' : 'unavailable', detail: result.why };
    }
    return { ...metadata, status: 'ok', language: result.lan ?? null, segments: parseTranscript(JSON.stringify(result.cues), 'track.json').segments };
  } catch (error) {
    signal.throwIfAborted();
    return { status: 'unavailable', detail: error.message };
  }
}

function cuesResult(metadata, segments, options, timeline) {
  const window = segments.filter(cue => Number.isFinite(cue.from) && Number.isFinite(cue.to) &&
    cue.to >= cue.from && cue.to > (options.start ?? -1) && cue.from < (options.end ?? Infinity));
  const first = Math.min(window.length, options.offset ?? 0);
  const rows = window.slice(first, first + (options.limit ?? 80));
  return { ...metadata, status: window.length ? 'ok' : (metadata.status ?? 'missing'), timeline,
    totalCues: window.length, nextOffset: first + rows.length < window.length ? first + rows.length : null, cues: rows };
}

async function workspacePaths(ctx, exec) {
  const session = exec.agent?.session;
  if (!session) throw new Error('需要一个 DSH 工作区会话来读取材料。');
  const policy = ctx.sandboxPolicy.resolve({ session });
  const signal = exec.signal;
  const cwd = ctx.workingDirectory.get(session);
  const workspace = await ctx.fs.resolve(policy.workspaceRoot, { signal });
  const resolvePath = async (name) => {
    const target = await ctx.fs.resolve(name, { cwd, signal });
    if (!ctx.fs.contains(workspace, target)) throw new Error('请使用当前工作区里的材料和产物路径。');
    return target;
  };
  return { policy, signal, cwd, resolvePath };
}

async function runWorker(ctx, paths, request) {
  const { policy, signal, cwd } = paths;
  const writes = ['frames', 'storyboard', 'video_copy', 'youtube_captions'].includes(request.operation);
  if (writes && policy.mode === 'read-only') throw new Error('当前会话为只读。此操作需要在工作区创建媒体文件。');
  if (!existsSync(python)) throw new Error('请先双击插件目录下的 install.cmd 安装运行依赖。');
  // The only subprocess command is the Python worker. The host launches
  // its sandbox wrapper, keeping all media subprocesses in the same policy.
  const argv = [python, '-B', '-s', worker, JSON.stringify(request)];
  const command = policy.mode === 'danger-full-access' ? argv : (await ctx.sandbox.confine(argv, policy, signal)).argv;
  const env = { ...process.env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' };
  delete env.PYTHONHOME;
  delete env.PYTHONPATH;
  const result = await new Promise((resolve, reject) => {
    const child = spawn(command[0], command.slice(1), { cwd, env, signal, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
    const stdout = [];
    const stderr = [];
    let length = 0;
    let failure;
    child.stdout?.on('data', (chunk) => {
      length += chunk.length;
      if (length <= MAX_TEXT * 2) stdout.push(chunk);
      else if (!failure) {
        failure = new Error('媒体输出超出长度上限，请缩小时间范围。');
        child.kill();
      }
    });
    child.stderr?.on('data', (chunk) => { if (stderr.length < 16) stderr.push(chunk); });
    child.on('error', error => { failure = error; });
    child.on('close', code => {
      if (failure) reject(failure);
      else if (code !== 0) reject(new Error(Buffer.concat(stderr).toString('utf8').slice(-1200) || `媒体进程退出 ${code}`));
      else {
        try { resolve(JSON.parse(Buffer.concat(stdout).toString('utf8').trim())); }
        catch { reject(new Error('媒体进程没有返回可解析的 JSON。')); }
      }
    });
  });
  if (result.ok === false) throw new Error(result.error || '媒体提取失败。');
  return result;
}

async function localText(ctx, target, signal) {
  const bytes = await ctx.fs.readBytes(target, signal, MAX_TEXT);
  const text = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  if (text.includes('\0')) throw new Error('此格式需要使用宿主的文档读取工具。');
  return text;
}

export async function inspectMaterial(ctx, options, exec) {
  const paths = await workspacePaths(ctx, exec);
  const { operation } = options;
  const source = options.source.trim();
  if (!source) throw new Error('请提供材料路径或链接。');
  if (options.limit !== undefined) bounded(options.limit, 1, 200, 'limit', true);
  if (options.offset !== undefined) bounded(options.offset, 0, 100000, 'offset', true);
  if (options.start !== undefined) bounded(options.start, 0, 86400, 'start');
  if (options.end !== undefined) bounded(options.end, (options.start ?? 0) + 0.01, 86400, 'end');

  if (operation === 'platform_subtitles' || operation === 'video_copy') {
    const remote = await platformOf(source, options.part, paths.signal);
    if (operation === 'platform_subtitles' && remote.platform === 'bilibili') {
      const { segments = [], ...value } = await biliSubtitles(remote, paths.signal);
      return cuesResult({ source: remote.url, ...value }, segments, options, 'platform');
    }
    if (options.language !== undefined && !/^[A-Za-z0-9-]{1,24}$/u.test(options.language)) throw new Error('请输入单个字幕语言代码，例如 en 或 zh-Hans。');
    const readCaptions = operation === 'platform_subtitles';
    const outName = options.outputDirectory ?? `deliverables/media-${randomUUID().slice(0, 8)}`;
    const output = await paths.resolvePath(outName);
    const value = await runWorker(ctx, paths, {
      operation: readCaptions ? 'youtube_captions' : 'video_copy', source: remote.url,
      output: ctx.fs.processPath(output),
      ...(options.language ? { language: options.language } : {}),
      ...(remote.platform === 'youtube' && process.env.INFORMATION_RAIDER_YOUTUBE_COOKIES ? { cookiefile: process.env.INFORMATION_RAIDER_YOUTUBE_COOKIES } : {}),
    });
    if (!readCaptions || value.status !== 'ok') return { source: remote.url, ...value };
    const target = await paths.resolvePath(value.path);
    const { segments } = parseTranscript(await localText(ctx, target, paths.signal), value.path);
    return cuesResult({ source: remote.url, ...value }, segments, options, 'platform');
  }

  const target = await paths.resolvePath(source);
  const file = ctx.fs.processPath(target);
  const info = await ctx.fs.stat(target, paths.signal);
  if (info?.type !== 'file') throw new Error('材料文件不存在或不是普通文件。');
  if (operation === 'document') {
    const lines = (await localText(ctx, target, paths.signal)).split(/\r\n|\n|\r/u);
    const first = Math.min(lines.length, options.offset ?? 0);
    const page = lines.slice(first, first + (options.limit ?? 80));
    let length = 0;
    const shown = page.filter(line => (length += Math.min(line.length, 1000) + 1) <= 16000).map(line => line.length > 1000 ? `${line.slice(0, 1000)}…` : line);
    return { status: 'ok', source, firstLine: shown.length ? first + 1 : null, totalLines: lines.length,
      nextOffset: first + shown.length < lines.length ? first + shown.length : null, text: shown.join('\n') };
  }
  if (operation === 'subtitle_file') {
    const raw = await localText(ctx, target, paths.signal);
    const decoded = /\.json$/iu.test(file) ? JSON.parse(raw) : null;
    const { segments } = parseTranscript(decoded?.cues ? JSON.stringify(decoded.cues) : raw, file);
    return cuesResult({ source }, segments, options, 'file');
  }
  if (operation === 'image_ocr') {
    if (!/\.(?:png|jpe?g|webp|bmp|tiff?|gif)$/iu.test(file)) throw new Error('请提供常见栅格图像文件。');
    const value = await runWorker(ctx, paths, { operation, source: file });
    return { status: value.lines.length ? 'ok' : 'missing', source, totalLines: value.lines.length,
      lines: value.lines.slice(0, options.limit ?? 80) };
  }
  if (operation === 'transcribe') {
    const start = options.start ?? 0;
    const end = options.end ?? Math.min(start + 45, 86400);
    bounded(end, start + 0.01, start + 45, 'end');
    if (options.language !== undefined && !/^[A-Za-z0-9-]{1,24}$/u.test(options.language)) {
      throw new Error('请输入单个 ASR 语言代码，例如 zh 或 en。');
    }
    const value = await runWorker(ctx, paths, { operation, source: file, start, end, language: options.language });
    const { segments, ...metadata } = value;
    return cuesResult({ source, ...metadata }, segments, options, 'asr');
  }
  if (!localVideo.test(file)) throw new Error('请提供本地视频文件，例如 MP4 或 MKV。');
  const request = { operation, source: file, start: options.start ?? 0 };
  if (options.end !== undefined) request.end = options.end;
  if (operation === 'embedded_subtitles') request.track = bounded(options.track ?? 0, 0, 31, 'track', true);
  if (operation === 'burned_subtitles') {
    request.interval = bounded(options.interval ?? 0.5, 0.2, 10, 'interval');
    if ((request.end ?? request.start + 60) - request.start > 120) throw new Error('请按最多 120 秒分段识别烧录字幕。');
    if ((options.bandTop === undefined) !== (options.bandHeight === undefined)) throw new Error('bandTop 和 bandHeight 需要同时填写。');
    if (options.bandTop !== undefined) {
      request.bandTop = bounded(options.bandTop, 0, 8192, 'bandTop', true);
      request.bandHeight = bounded(options.bandHeight, 1, 8192, 'bandHeight', true);
    }
  }
  if (operation === 'frames' || operation === 'storyboard') {
    const output = await paths.resolvePath(options.outputDirectory ?? `deliverables/media-${randomUUID().slice(0, 8)}`);
    request.output = ctx.fs.processPath(output);
    request.cells = bounded(options.cells ?? 6, 2, 9, 'cells', true);
    if (operation === 'frames') {
      if (!Array.isArray(options.times) || !options.times.length || options.times.length > 12) throw new Error('请提供 1–12 个取帧时间。');
      request.times = options.times.map(value => bounded(value, 0, 86400, 'times'));
    }
  }
  const value = await runWorker(ctx, paths, request);
  if (operation === 'burned_subtitles') {
    return cuesResult({ source, interval: value.interval, bandTop: value.band_top, bandHeight: value.band_height,
      sampledFrames: value.n_frames }, value.segments, options, 'ocr-estimated');
  }
  if (operation === 'embedded_subtitles' && value.status === 'ok') {
    const segments = value.srt.trim() ? parseTranscript(value.srt, 'track.srt').segments : [];
    return cuesResult({ source, tracks: value.tracks }, segments, options, 'embedded');
  }
  return { source, ...value };
}
