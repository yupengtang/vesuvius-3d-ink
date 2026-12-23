#!/usr/bin/env bash
# run_scroll.sh SCROLL OUT.zarr Z [GPUS] [options of ink3d_volume.py]
#   SCROLL  a name from scrolls.tsv, e.g. PHerc0257
#   Z       reserved (the highest third), all, or a range a:b in voxels
#   GPUS    number of GPUs of this machine, default 1 (may be left out, also before options); 0 runs on the CPU (very slow, for small tests)
# One process per GPU works on its own part of the volume; all of them write to the same OUT.zarr.
# Starting the same command again continues an interrupted run. SIGTERM or Ctrl-C ends the script and its Python processes. PYTHON selects the interpreter (default: python).
set -euo pipefail
[ $# -ge 3 ] || { sed -n '2,7p' "$0"; exit 2; }
here=$(cd "$(dirname "$0")" && pwd); scroll=$1 out=$2 z=$3 n=1; shift 3
if [[ ${1:-} =~ ^[0-9]+$ ]]; then n=$1; shift; elif [ $# -gt 0 ] && [[ $1 != -* ]]; then echo "GPUS must be a number: $1" >&2; exit 2; fi
line=$(awk -F'\t' -v s="$scroll" '$1 == s' "$here/scrolls.tsv"); [ -n "$line" ] || { echo "$scroll is not in scrolls.tsv" >&2; exit 2; }
IFS=$'\t' read -r _ um size _ _ start volume <<< "$line"
case $z in reserved) z=$start:$size;; all) z=0:$size;; esac
run() { exec "${PYTHON:-python}" -u "$here/ink3d_volume.py" "$volume" "$here/umbilicus/umb_$scroll.json" "$out" --reader "$here/weights/${READER:-argus-v3}.pth" --um "$um" --z "$z" "$@"; }
if [ "$n" -eq 0 ]; then run --device cpu "$@"; fi                       # exec: this shell becomes the Python process
ids=(); [ -z "${CUDA_VISIBLE_DEVICES:-}" ] || IFS=, read -ra ids <<< "$CUDA_VISIBLE_DEVICES"; pids=()
trap 'trap - TERM INT; kill "${pids[@]}" 2>/dev/null || true; wait; exit 143' TERM INT
for ((i = 0; i < n; i++)); do CUDA_VISIBLE_DEVICES=${ids[i]:-$i} run --shard "$i/$n" "$@" > >(sed -u "s/^/[gpu $i] /") 2>&1 & pids+=($!); done
status=0; for p in "${pids[@]}"; do wait "$p" || status=1; done; exit $status
