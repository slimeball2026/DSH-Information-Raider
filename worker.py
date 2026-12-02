"""File and media operations for the Information Raider DSH tool."""
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
BIN = ROOT / 'runtime' / 'bin'
FFMPEG = BIN / 'ffmpeg.exe'
FFPROBE = BIN / 'ffprobe.exe'
OCR = ROOT / 'vendor' / 'ppocrv6-ocr'
MODELS = ROOT / 'runtime' / 'models'
VIDEO_PROTOCOL = ['-protocol_whitelist', 'file,pipe']


def run(args, timeout=120):
    completed = subprocess.run([str(part) for part in args], stdin=subprocess.DEVNULL,
                               capture_output=True, timeout=timeout, check=False)
    if completed.returncode:
        detail = completed.stderr.decode('utf-8', errors='replace').strip()
        raise RuntimeError(detail[-1000:] or f'Process exited with code {completed.returncode}')
    return completed.stdout


def probe(source):
    raw = run([FFPROBE, '-v', 'error', *VIDEO_PROTOCOL, '-show_entries',
               'format=duration:stream=codec_type,width,height', '-of', 'json', source])
    decoded = json.loads(raw)
    streams = decoded.get('streams', [])
    if not any(stream['codec_type'] == 'video' for stream in streams):
        raise ValueError('素材不含视频轨。')
    duration = float(decoded['format']['duration'])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('视频时长不可用。')
    return duration, streams


def frame(source, second, output=None):
    args = [FFMPEG, '-nostdin', '-v', 'error', *VIDEO_PROTOCOL, '-ss', second, '-i', source,
            '-map', '0:v:0', '-frames:v', 1, '-an', '-sn', '-dn']
    if output is not None:
        run([*args, '-n', output], timeout=30)
        if not output.is_file():
            raise RuntimeError(f'视频在 {second}s 未解出画面。')
        return
    pixels = run([*args, '-vf', 'scale=64:36:flags=area,format=gray', '-f', 'rawvideo', 'pipe:1'], timeout=30)
    if len(pixels) != 64 * 36:
        raise RuntimeError(f'视频在 {second}s 未解出画面。')
    return pixels


def storyboard_times(source, start, end, count):
    # Pick one scene change per time bin so static sections retain coverage.
    candidates = [round(start + (end - start) * (i + 0.5) / (count * 3), 3)
                  for i in range(count * 3)]
    frames = [frame(source, second) for second in candidates]
    scores = [0] + [sum(abs(a - b) for a, b in zip(previous, current))
                    for previous, current in zip(frames, frames[1:])]
    return [candidates[max(range(i + 1, i + 3), key=lambda j: scores[j])]
            for i in range(0, len(candidates), 3)]


def make_sheet(paths, times, output):
    cols = min(3, len(paths))
    row_height = 210
    sheet = Image.new('RGB', (cols * 320, math.ceil(len(paths) / cols) * row_height), '#17202b')
    draw = ImageDraw.Draw(sheet)
    for index, (path, second) in enumerate(zip(paths, times)):
        x, y = (index % cols) * 320, (index // cols) * row_height
        with Image.open(path) as image:
            image.thumbnail((320, 180))
            sheet.paste(image, (x + (320 - image.width) // 2, y + (180 - image.height) // 2))
        draw.text((x + 8, y + 187), f'{index + 1}   {second:.3f}s', fill='white')
    with output.open('xb') as file:
        sheet.save(file, 'PNG')


def remote_media(request, output, captions):
    from yt_dlp import YoutubeDL
    from yt_dlp.utils import DownloadError

    language = request.get('language', 'en')
    node_path = (Path(sys.executable).absolute().parents[1] / 'node-path.txt').read_text(encoding='utf-8').strip()
    options = {
        'quiet': True, 'noprogress': True, 'no_warnings': True, 'noplaylist': True, 'cachedir': False,
        'ffmpeg_location': str(BIN), 'socket_timeout': 15, 'retries': 0,
        'extractor_retries': 0, 'outtmpl': str(output / 'media.%(ext)s'),
        'js_runtimes': {'node': {'path': node_path}},
        'restrictfilenames': True, 'overwrites': False,
    }
    if request.get('cookiefile'):
        cookie_source = Path(request['cookiefile'])
        if not cookie_source.is_file():
            raise ValueError('YouTube Cookie 文件路径不可用。')
        # yt-dlp can update its cookie jar. Keep the upstream credential read-only.
        with cookie_source.open('r', encoding='utf-8') as cookies:
            from yt_dlp.cookies import YoutubeDLCookieJar
            jar = YoutubeDLCookieJar()
            jar.load(cookies, ignore_discard=True, ignore_expires=True)
    else:
        jar = None
    if captions:
        options.update(skip_download=True, writesubtitles=True, writeautomaticsub=True,
                       subtitleslangs=[language], subtitlesformat='vtt')
    else:
        options.update(format='bv[height<=720]', max_filesize=300 * 1024 * 1024, nopart=True)
    try:
        with YoutubeDL(options) as downloader:
            if jar is not None:
                downloader.cookiejar = jar
            info = downloader.extract_info(request['source'], download=True)
    except DownloadError as error:
        return {'status': 'unavailable', 'detail': str(error)[-800:]}
    if captions:
        tracks = sorted(output.glob('*.vtt'))
        if not tracks:
            return {'status': 'missing', 'language': language, 'title': info.get('title'),
                    'availableLanguages': sorted(set(info.get('subtitles', {})) | set(info.get('automatic_captions', {})))[:80]}
        return {'status': 'ok', 'path': str(tracks[0]), 'language': language, 'title': info.get('title')}
    candidates = sorted(file for file in output.glob('media.*') if file.suffix.lower() in ('.mp4', '.webm', '.mkv'))
    if not candidates:
        return {'status': 'missing', 'detail': '本次未取得 720p 或以下的独立视频轨。'}
    return {'status': 'ok', 'path': str(candidates[0]), 'title': info.get('title')}


class NoAsrRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def asr_config():
    config_path = Path(os.environ.get('DSH_HOME') or Path.home() / '.dsh') / 'asr.json'
    try:
        config = json.loads(config_path.read_text(encoding='utf-8-sig'))
        if not isinstance(config, dict):
            raise ValueError()
    except FileNotFoundError:
        config = {}
    except (OSError, ValueError):
        raise ValueError('无法读取 ASR 配置 asr.json。') from None

    def setting(env, field):
        value = os.environ.get(env) or config.get(field, '')
        if not isinstance(value, str):
            raise ValueError(f'ASR 配置 {field} 必须是字符串。')
        return value.strip()

    base = setting('DSH_ASR_BASE_URL', 'baseUrl').rstrip('/')
    model = setting('DSH_ASR_MODEL', 'model')
    if not base or not model:
        raise ValueError('请先配置外部 ASR 的 baseUrl 和 model。')
    try:
        url = urllib.parse.urlsplit(base)
        loopback = url.hostname in ('localhost', '127.0.0.1', '::1')
        valid = (url.hostname and not url.username and not url.password and not url.query
                 and not url.fragment and (url.scheme == 'https' or (url.scheme == 'http' and loopback)))
    except ValueError:
        valid = False
    if not valid:
        raise ValueError('ASR 地址应使用本机 HTTP 或 HTTPS，并且不含凭证、查询参数或片段。')
    return base, model, setting('DSH_ASR_LANG', 'language'), setting('DSH_ASR_KEY', 'key'), loopback


def request_asr(config, audio, language):
    base, model, default_language, key, loopback = config
    boundary = uuid.uuid4().hex
    marker = f'--{boundary}\r\n'.encode()
    fields = {'model': model, 'language': language or default_language}
    parts = [marker + f'Content-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
             for name, value in fields.items() if value]
    parts.extend([marker + b'Content-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
                  b'Content-Type: audio/wav\r\n\r\n', audio, f'\r\n--{boundary}--\r\n'.encode()])
    headers = {'Content-Type': f'multipart/form-data; boundary={boundary}', 'Accept': 'application/json'}
    if key:
        headers['Authorization'] = f'Bearer {key}'
    request = urllib.request.Request(base + '/audio/transcriptions', b''.join(parts), headers)
    opener = urllib.request.build_opener(NoAsrRedirect(), *([urllib.request.ProxyHandler({})] if loopback else []))
    limit = 1024 * 1024
    try:
        with opener.open(request, timeout=120) as response:
            raw = response.read(limit + 1)
    except urllib.error.HTTPError as error:
        error.close()
        raise RuntimeError(f'ASR 服务返回 HTTP {error.code}。') from None
    except (OSError, ValueError):
        raise RuntimeError('ASR 服务请求失败或超时，请检查服务和连接。') from None
    if len(raw) > limit:
        raise ValueError('ASR 响应超出长度上限。')
    try:
        result = json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError('ASR 服务未返回有效 JSON。') from None
    if not isinstance(result, dict) or not (isinstance(result.get('text'), str) or isinstance(result.get('segments'), list)):
        raise ValueError('ASR 响应缺少转写文本或分段。')
    return result


def transcribe(source, request):
    start, requested_end = request['start'], request['end']
    window = {'from': start, 'to': requested_end}
    streams = json.loads(run([FFPROBE, '-v', 'error', *VIDEO_PROTOCOL, '-select_streams', 'a:0',
                              '-show_entries', 'stream=index', '-of', 'json', source], timeout=30))
    if not streams.get('streams'):
        return {'status': 'no_audio', 'requestedWindow': window, 'window': None, 'text': '', 'segments': []}
    config = asr_config()
    pcm = run([FFMPEG, '-nostdin', '-v', 'error', *VIDEO_PROTOCOL, '-ss', start, '-i', source,
               '-t', requested_end - start, '-map', '0:a:0', '-vn', '-sn', '-dn', '-ac', 1, '-ar', 16000,
               '-f', 's16le', 'pipe:1'], timeout=45)
    if not pcm:
        raise ValueError('指定区间未解出音频，请核对素材时长和起点。')
    duration = len(pcm) / 32000
    audio = io.BytesIO()
    with wave.open(audio, 'wb') as wav:
        wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        wav.writeframes(pcm)
    result = request_asr(config, audio.getvalue(), request.get('language'))
    text = result['text'].strip() if isinstance(result.get('text'), str) else ''
    segments = []
    rows = result.get('segments')
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict) or not isinstance(row.get('text'), str):
            continue
        left, right, line = row.get('start'), row.get('end'), row['text'].strip()
        if (line and type(left) in (int, float) and type(right) in (int, float)
                and 0 <= left < min(right, duration) and right <= duration + 0.05):
            segments.append({'from': start + left, 'to': start + min(right, duration), 'text': line})
    segments.sort(key=lambda cue: cue['from'])
    text = text or '\n'.join(cue['text'] for cue in segments)
    if not text and (not isinstance(result.get('text'), str) or rows):
        if rows != []:
            raise ValueError('ASR 响应缺少可用的文本或时间分段。')
    end = start + duration
    precision = 'segment' if segments else 'window' if text else None
    if text and not segments:
        segments.append({'from': start, 'to': end, 'text': text})
    model = result.get('model')
    return {'status': 'ok' if text else 'missing', 'requestedWindow': window, 'window': {'from': start, 'to': end},
            'model': model if isinstance(model, str) and model else config[1],
            'timestampPrecision': precision, 'text': text, 'segments': segments}


def handle(request):
    operation = request['operation']
    source = request['source']
    if operation == 'image_ocr':
        return json.loads(run([sys.executable, '-B', '-s', OCR / 'ocr_cli.py', source,
                               '--models', MODELS, '--threads', '2']))
    if operation in ('youtube_captions', 'video_copy'):
        output = Path(request['output'])
        output.mkdir(parents=True, exist_ok=False)
        return remote_media(request, output, operation == 'youtube_captions')

    if not FFMPEG.is_file() or not FFPROBE.is_file():
        raise RuntimeError('缺少 FFmpeg 或 FFprobe。请双击插件目录下的 install.cmd。')
    if operation == 'transcribe':
        return transcribe(source, request)
    duration, streams = probe(source)
    if operation == 'embedded_subtitles':
        count = sum(stream['codec_type'] == 'subtitle' for stream in streams)
        track = request.get('track', 0)
        if track >= count:
            return {'status': 'missing', 'tracks': count}
        try:
            text = run([FFMPEG, '-nostdin', '-v', 'error', *VIDEO_PROTOCOL, '-i', source,
                        '-map', f'0:s:{track}', '-an', '-vn', '-dn', '-f', 'srt', 'pipe:1'])
        except RuntimeError as error:
            return {'status': 'unavailable', 'detail': str(error), 'tracks': count}
        return {'status': 'ok', 'srt': text.decode('utf-8-sig'), 'tracks': count}

    start = request.get('start', 0)
    end = min(duration, request.get('end', start + 60))
    if operation != 'frames' and not 0 <= start < end:
        raise ValueError(f'选择有效的视频区间。视频时长为 {duration:.2f}s。')
    if operation == 'burned_subtitles':
        args = [sys.executable, '-B', '-s', OCR / 'ocr_video_subs.py', source,
                '--models', MODELS, '--ffmpeg', FFMPEG, '--start', start, '--duration', end - start,
                '--interval', request.get('interval', 0.5), '--threads', 1, '--workers', 2]
        if 'bandTop' in request:
            args.extend(('--band-top', request['bandTop'], '--band-height', request['bandHeight']))
        value = json.loads(run(args, timeout=200))
        for cue in value.get('segments', []):
            cue['to'] = min(cue['to'], end)
        return value

    times = request['times'] if operation == 'frames' else storyboard_times(source, start, end, request.get('cells', 6))
    if any(not 0 <= second < duration for second in times):
        raise ValueError(f'取帧时间必须小于视频时长 {duration:.3f}s。')
    output = Path(request['output'])
    output.mkdir(parents=True, exist_ok=False)
    paths = [output / f'frame-{index + 1:02}.png' for index in range(len(times))]
    for second, path in zip(times, paths):
        frame(source, second, path)
    result = {'status': 'ok', 'duration': duration,
              'frames': [{'at': second, 'path': str(path)} for second, path in zip(times, paths)]}
    if operation == 'storyboard':
        sheet = output / 'storyboard.png'
        make_sheet(paths, times, sheet)
        result.update(sheet=str(sheet), window={'from': start, 'to': end})
    return result


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    try:
        payload = json.loads(sys.argv[1])
        print(json.dumps(handle(payload), ensure_ascii=False, allow_nan=False))
    except (ValueError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(json.dumps({'ok': False, 'error': str(error)}, ensure_ascii=False))
