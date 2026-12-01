# -*- coding: utf-8 -*-
"""Build the fixtures used by tests/test_ocr.py (a 1080p clip + a frame folder)."""
import sys, os, subprocess
from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding="utf-8")

HERE = os.path.dirname(os.path.abspath(__file__))
FF = os.path.abspath(os.path.join(HERE, "..", "..", "..", "runtime", "bin", "ffmpeg.exe"))
LINES = [
    (0.0, 2.0, "因为你可能就差那块盾或那把剑来救命"),
    (2.0, 4.0, "它却落在得分区外，这局就没了"),
    (4.0, 6.0, "抓娃娃机里的物品摆放真的很重要"),
    (6.0, 8.0, "夹取过程本身也可能让人屏住呼吸"),
]
W, H = 1920, 1080
font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 46)

frames_dir = os.path.join(HERE, "frames")
os.makedirs(frames_dir, exist_ok=True)
import random
random.seed(7)
for i in range(16):
    t = i * 0.5
    img = Image.new("RGB", (W, H), (18, 22, 30))
    d = ImageDraw.Draw(img)
    for _ in range(60):
        x, y = random.randint(0, W), random.randint(0, 900)
        d.rectangle([x, y, x + random.randint(20, 200), y + random.randint(10, 60)],
                    fill=(30 + random.randint(0, 60), 40, 70))
    text = next((tx for a, b, tx in LINES if a <= t < b), "")
    if text:
        bb = d.textbbox((0, 0), text, font=font)
        d.text(((W - (bb[2] - bb[0])) // 2, 940), text, font=font, fill=(245, 245, 245))
    img.save(os.path.join(frames_dir, f"f_{i:03d}.png"), compress_level=1)

out = os.path.join(HERE, "subs_test.mp4")
subprocess.run([FF, "-y", "-hide_banner", "-loglevel", "error", "-framerate", "2",
                "-i", os.path.join(frames_dir, "f_%03d.png"),
                "-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-r", "10", out], check=True)
print("built", out, os.path.getsize(out), "bytes and", len(os.listdir(frames_dir)), "frames")
