#!/usr/bin/env bash
# Batch (resumable) wrapper around upscalex-video for long videos.
#
#   scripts/colab_batch.sh <input> <output> [chunk_seconds] [-- <extra upscalex-video args...>]
#
# Splits the input into fixed-length time chunks processed independently
# (upscalex-video --start/--duration). Completed chunks live in
# "<output>.parts/part_XXXX.mp4" and are SKIPPED on rerun, so a dropped
# Colab session loses at most the chunk in flight; rerun the same command
# to resume. At the end all parts are concatenated (stream copy) into
# <output>. Progress per chunk is the upscalex-video --verbose bar of the
# extra args you pass.
#
# Example (Colab, fast full-frame with TensorRT FP16):
#   bash scripts/colab_batch.sh /content/work/Kaliman.avi \
#     /content/work/Kaliman_fast_x4.mp4 600 -- \
#     --model fast --tile 0 --scale 4 --tensorrt --fp16 --codec h264_nvenc --verbose
set -euo pipefail

IN="${1:?usage: colab_batch.sh <input> <output> [chunk_seconds] [-- args...]}"
OUT="${2:?usage: colab_batch.sh <input> <output> [chunk_seconds] [-- args...]}"
CHUNK="${3:-600}"
shift $(( $# >= 3 ? 3 : $# )) || true
[ "${1:-}" = "--" ] && shift

PARTS_DIR="$OUT.parts"
mkdir -p "$(dirname "$OUT")" "$PARTS_DIR"

DUR="$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$IN")"
DUR_INT="${DUR%.*}"
[ -n "$DUR_INT" ] || { echo "error: cannot probe duration of $IN"; exit 1; }
echo "==> $IN: ${DUR_INT}s in ${CHUNK}s chunks -> $PARTS_DIR/"

LIST="$PARTS_DIR/concat.txt"
: > "$LIST"
i=0
s=0
while [ "$s" -lt "$DUR_INT" ]; do
  part="$(printf '%s/part_%04d.mp4' "$PARTS_DIR" "$i")"
  echo "file '$part'" >> "$LIST"
  frames="$(ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames -of csv=p=0 "$part" 2>/dev/null || true)"
  if [ -s "$part" ] && printf '%s' "$frames" | grep -qE '^[0-9]+$' && [ "$frames" -gt 0 ]; then
    echo "==> chunk $i (${s}s) already done ($frames frames), skipping"
  else
    echo "==> chunk $i: start=${s}s duration=${CHUNK}s -> $part"
    rm -f "$part"
    upscalex-video -i "$IN" -o "$part" --start "$s" --duration "$CHUNK" "$@" \
      || { echo "error: chunk $i failed; rerun this script to resume from chunk $i" >&2; exit 1; }
    frames="$(ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames -of csv=p=0 "$part" 2>/dev/null || true)"
    if [ ! -s "$part" ] || ! printf '%s' "$frames" | grep -qE '^[0-9]+$' || [ "$frames" -le 0 ]; then
      echo "error: chunk $i produced no valid frames; rerun to retry this chunk" >&2
      exit 1
    fi
    echo "==> chunk $i done ($frames frames)"
  fi
  i=$((i + 1))
  s=$((s + CHUNK))
done

echo "==> concatenating $i parts -> $OUT"
ffmpeg -y -v error -f concat -safe 0 -i "$LIST" -c copy "$OUT.tmp.mp4"
mv "$OUT.tmp.mp4" "$OUT"
ffprobe -v error -show_entries stream=codec_type,width,height,nb_frames -of csv "$OUT"
echo "done: $OUT (parts kept in $PARTS_DIR for resume/audit)"
