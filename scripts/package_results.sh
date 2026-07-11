#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 VIDEO_OUTPUT_ROOT ARCHIVE_ROOT [--overwrite]" >&2
  exit 2
fi

VIDEO_ROOT="$(realpath "$1")"
ARCHIVE_ROOT="$(mkdir -p "$2" && realpath "$2")"
OVERWRITE="${3:-}"

package_directory() {
  local source="$1"
  local archive_name="$2"
  local destination="$ARCHIVE_ROOT/$archive_name.zip"
  [[ -d "$source" ]] || { echo "[SKIP] missing $source"; return; }
  if [[ -e "$destination" && "$OVERWRITE" != "--overwrite" ]]; then
    echo "[SKIP] archive exists: $destination"
    return
  fi
  [[ "$OVERWRITE" == "--overwrite" ]] && rm -f -- "$destination"
  (cd "$(dirname "$source")" && zip -qr "$destination" "$(basename "$source")")
  echo "[DONE] $destination"
}

for condition in rainy_muddy snowy_offroad foggy_offroad dusty_sandy; do
  package_directory "$VIDEO_ROOT/wan/ours/$condition" "Wan2.1_${condition}_ours"
  package_directory "$VIDEO_ROOT/wan/direct/$condition" "Wan2.1_${condition}_direct"
  package_directory "$VIDEO_ROOT/wan/without_depth/$condition" "Wan2.1_${condition}_without_depth"
  package_directory "$VIDEO_ROOT/wan/without_canny/$condition" "Wan2.1_${condition}_without_canny"
  package_directory "$VIDEO_ROOT/i2vgenxl/$condition" "I2VGen-XL_${condition}"
  package_directory "$VIDEO_ROOT/cogvideox/$condition" "CogVideoX-5B-I2V_${condition}"
done
