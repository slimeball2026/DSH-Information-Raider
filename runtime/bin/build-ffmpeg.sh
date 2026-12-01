#!/usr/bin/env bash
set -euo pipefail

if [[ ${MSYSTEM:-} != UCRT64 ]]; then
  echo 'Run this script in the MSYS2 UCRT64 terminal.' >&2
  exit 1
fi

for tool in git make gcc nasm; do
  if ! command -v "$tool" > /dev/null; then
    echo "Missing build tool: $tool. See the README for the MSYS2 packages." >&2
    exit 1
  fi
done

bin_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
work_dir=$(mktemp -d)
trap 'rm -rf -- "$work_dir"' EXIT

# FFmpeg 8.1.1, verified against the upstream release tag.
source_commit=239f2c733de417201d7ad3b3b8b0d9b63285b2b1
git clone --quiet --depth 1 --branch n8.1.1 https://github.com/FFmpeg/FFmpeg.git "$work_dir/source"
cd -- "$work_dir/source"
if [[ $(git rev-parse HEAD) != "$source_commit" ]]; then
  echo 'The FFmpeg release tag points to an unexpected commit.' >&2
  exit 1
fi

./configure --target-os=mingw32 --arch=x86_64 --cc=gcc \
  --disable-autodetect --disable-gpl --disable-nonfree --disable-version3 \
  --disable-doc --disable-debug --disable-ffplay --enable-static --disable-shared \
  --extra-ldflags=-static
make -j "${FFMPEG_BUILD_JOBS:-4}" ffmpeg.exe ffprobe.exe

for executable in ffmpeg.exe ffprobe.exe; do
  "./$executable" -version
done
for executable in ffmpeg.exe ffprobe.exe; do
  install -m 755 -- "$executable" "$bin_dir/$executable"
done
