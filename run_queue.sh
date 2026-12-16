#!/usr/bin/env bash
# Run training jobs one after another (each waits for the previous job's exit file).
# usage: bash run_queue.sh <wait_exit_file> "<name> <seed>" ...
cd "$(dirname "$0")"
wait_for="$1"; shift
for spec in "$@"; do
  while [ ! -f "$wait_for" ]; do sleep 60; done
  set -- $spec
  id=$(.venv/Scripts/python.exe -c "
from lowlight import jobs
print(jobs.start('lowlight.train', ['--name','$1','--epochs','60','--batch','16','--patience','30','--cos_lr','--workers','4','--seed','$2'], 'Train $1')['id'])")
  echo "started $1 ($id)"
  wait_for="jobs/$id.exit"
done
while [ ! -f "$wait_for" ]; do sleep 60; done
echo "queue done"
