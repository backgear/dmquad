#!/bin/bash
# Copy finished runs from the other hosts into runs/night (names are unique across hosts).
D=/mnt/backup/Models/dmnn/runs/night; G=/home/claude/dmnn-run/runs/night
for h in z0 garage tangerine; do
  rsync -a --exclude 'queue.log' --exclude 'queue.txt' --exclude 'QUEUE_DONE' --exclude 'ckpt.pt.tmp' $h:$G/ $D/ 2>/dev/null
  ssh $h "cat $G/queue.log 2>/dev/null" | sed "s/^/$h /" > $D/queue-$h.log
done
