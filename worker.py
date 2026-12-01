"""File and media operations for the Information Raider DSH tool."""
import json
import math
from pathlib import Path
import subprocess
import sys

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
