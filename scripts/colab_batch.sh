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
# Set BATCH_DRIVE_DIR to a Google Drive directory to mirror every finished
# chunk there immediately (and restore missing chunks from it on rerun), so
# a dead Colab session loses nothing: a fresh VM resumes from Drive.
#
# Example (Colab, fast full-frame with TensorRT FP16):
#   BATCH_DRIVE_DIR=/content/drive/MyDrive/Kaliman_fast_x4.parts \
#   bash scripts/colab_batch.sh /content/work/Kaliman.avi \
#     /content/work/Kaliman_fast_x4.mp4 600 -- \
#     --model fast --tile 0 --scale 4 --tensorrt --fp16 --codec h264_nvenc --verbose
set -euo pipefail

# Make libnvinfer.so.10 findable for the TensorRT EP even from shells that
# did not inherit the setup script's LD_LIBRARY_PATH (pip installs the TRT
# libs under the tensorrt_libs package dir, not tensorrt/lib).
if [ -z "${UPSCALEX_TRT_LIB_DIR:-}" ]; then
  _purelib="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' 2>/dev/null || true)"
  _found="$(find "${_purelib:-/usr/local/lib/python3.13/dist-packages}" -name 'libnvinfer.so.10*' 2>/dev/null | head -1)"
  [ -n "$_found" ] && UPSCALEX_TRT_LIB_DIR="$(dirname "$_found")"
fi
[ -n "${UPSCALEX_TRT_LIB_DIR:-}" ] && export LD_LIBRARY_PATH="$UPSCALEX_TRT_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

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

# Optional Drive mirror: each finished chunk is copied there right away and
# restored from there when the local VM no longer has it.
DRIVE_PARTS_DIR="${BATCH_DRIVE_DIR:-}"
[ -n "$DRIVE_PARTS_DIR" ] && mkdir -p "$DRIVE_PARTS_DIR"

# A part only counts as done when it has frames AND its container duration
# covers (almost) the whole chunk window: a chunk interrupted by Ctrl+C or a
# dropped session produces a shorter, valid-looking MP4 that must be redone,
# never treated as complete. $1 = path, $2 = expected duration in seconds.
part_is_valid() {
  [ -s "$1" ] || return 1
  local frames dur
  frames="$(ffprobe -v error -select_streams v:0 -show_entries stream=nb_frames -of csv=p=0 "$1" 2>/dev/null || true)"
  printf '%s' "$frames" | grep -qE '^[0-9]+$' && [ "$frames" -gt 0 ] || return 1
  dur="$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$1" 2>/dev/null || true)"
  awk -v d="$dur" -v e="$2" 'BEGIN { exit !(d >= e - 2) }' 2>/dev/null
}

i=0
s=0
while [ "$s" -lt "$DUR_INT" ]; do
  part="$(printf '%s/part_%04d.mp4' "$PARTS_DIR" "$i")"
  drive_part=""
  [ -n "$DRIVE_PARTS_DIR" ] && drive_part="$DRIVE_PARTS_DIR/$(basename "$part")"
  echo "file '$part'" >> "$LIST"
  exp=$CHUNK
  rem=$((DUR_INT - s))
  [ "$rem" -lt "$exp" ] && exp=$rem
  if part_is_valid "$part" "$exp"; then
    echo "==> chunk $i (${s}s) already done locally, skipping"
  elif [ -n "$drive_part" ] && part_is_valid "$drive_part" "$exp"; then
    echo "==> chunk $i (${s}s) not local; restoring from Drive backup"
    cp "$drive_part" "$part"
  else
    echo "==> chunk $i: start=${s}s duration=${CHUNK}s -> $part"
    rm -f "$part"
    upscalex-video -i "$IN" -o "$part" --start "$s" --duration "$CHUNK" "$@" \
      || { echo "error: chunk $i failed; rerun this script to resume from chunk $i" >&2; exit 1; }
    if ! part_is_valid "$part" "$exp"; then
      echo "error: chunk $i produced no valid frames; rerun to retry this chunk" >&2
      exit 1
    fi
    if [ -n "$drive_part" ]; then
      if cp "$part" "$drive_part"; then
        echo "==> chunk $i backed up to Drive: $drive_part"
      else
        echo "warning: Drive backup failed for chunk $i (local part kept)" >&2
      fi
    fi
  fi
  i=$((i + 1))
  s=$((s + CHUNK))
done

echo "==> concatenating $i parts -> $OUT"
ffmpeg -y -v error -f concat -safe 0 -i "$LIST" -c copy "$OUT.tmp.mp4"
mv "$OUT.tmp.mp4" "$OUT"
ffprobe -v error -show_entries stream=codec_type,width,height,nb_frames -of csv "$OUT"
echo "done: $OUT (parts kept in $PARTS_DIR for resume/audit)"
