#!/usr/bin/env bash
set -euo pipefail

OBJ_ROOT="${1:-}"
OUT_ROOT="${2:-}"

if [[ -z "${OBJ_ROOT}" || -z "${OUT_ROOT}" ]]; then
  echo "Usage: $0 <obj_root_dir> <out_root_dir>" >&2
  exit 2
fi

OBJ_ROOT="$(readlink -f "$OBJ_ROOT")"
OUT_ROOT="$(readlink -f "$OUT_ROOT")"

CLI="/home/hyp/test/test/MV-Adapter/obj2gltf/bin/obj2gltf.js"

if [[ ! -f "$CLI" ]]; then
  echo "obj2gltf cli not found: $CLI" >&2
  exit 2
fi

mkdir -p "$OUT_ROOT"

LOG_FILE="$OUT_ROOT/obj2gltf_batch.log"
ERR_FILE="$OUT_ROOT/obj2gltf_batch.failed.txt"
echo "# started_at=$(date -Is)" >> "$LOG_FILE"

count_total=$(find "$OBJ_ROOT" -type f \( -iname '*.obj' -o -iname '*.OBJ' \) -print 2>/dev/null | wc -l | tr -d ' ')
echo "# obj_root=$OBJ_ROOT" >> "$LOG_FILE"
echo "# out_root=$OUT_ROOT" >> "$LOG_FILE"
echo "# total_obj=$count_total" >> "$LOG_FILE"

idx=0
fail=0

find "$OBJ_ROOT" -type f \( -iname '*.obj' -o -iname '*.OBJ' \) -print0 2>/dev/null |
  while IFS= read -r -d '' in_path; do
    idx=$((idx + 1))

    rel="${in_path#"$OBJ_ROOT"/}"
    rel_no_ext="${rel%.*}"
    out_path="$OUT_ROOT/${rel_no_ext}.glb"
    out_dir="$(dirname "$out_path")"
    mkdir -p "$out_dir"

    if [[ -f "$out_path" ]]; then
      echo "[$idx/$count_total] SKIP exists: $rel" >> "$LOG_FILE"
      continue
    fi

    echo "[$idx/$count_total] START: $rel" >> "$LOG_FILE"
    if node "$CLI" -i "$in_path" -o "$out_path" -b >> "$LOG_FILE" 2>&1; then
      echo "[$idx/$count_total] OK: $rel" >> "$LOG_FILE"
    else
      fail=$((fail + 1))
      echo "$in_path" >> "$ERR_FILE"
      echo "[$idx/$count_total] FAIL: $rel" >> "$LOG_FILE"
    fi
  done

echo "# finished_at=$(date -Is)" >> "$LOG_FILE"
echo "# done" >> "$LOG_FILE"
