#!/usr/bin/env bash
# Parallel ranged download: fetch.sh URL SIZE OUT [PARTS]
# Each part resumes with -C -, so re-running continues where it stopped.
set -u
url=$1; size=$2; out=$3; parts=${4:-8}
chunk=$(( (size + parts - 1) / parts ))
pids=()
for i in $(seq 0 $((parts - 1))); do
  start=$(( i * chunk )); end=$(( start + chunk - 1 )); (( end >= size )) && end=$((size - 1))
  want=$(( end - start + 1 ))
  (
    for try in 1 2 3 4 5 6 7 8 9 10; do
      have=$(stat -c %s "$out.part$i" 2>/dev/null || echo 0)
      (( have >= want )) && exit 0
      curl -s -m 7200 -r $((start + have))-$end "$url" >> "$out.part$i" || sleep 5
    done
  ) &
  pids+=($!)
done
wait "${pids[@]}"
for i in $(seq 0 $((parts - 1))); do cat "$out.part$i"; done > "$out"
real=$(stat -c %s "$out")
if [[ $real == "$size" ]]; then rm -f "$out".part*; echo "OK $out $real"; else echo "SIZE MISMATCH $out $real != $size"; exit 1; fi
