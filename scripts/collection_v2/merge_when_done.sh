#!/usr/bin/env bash
# Wait for the three v2 collection processes, then merge the 9 parts into Cutlery_Arrangement_v2 and check it.
# Original script from the collection VM. Only the paths changed: the helper scripts are now read from
# scripts/collection_v2/ instead of the home directory. Logs stay in $LOGS (default ~/logs).
L=${LOGS:-$HOME/logs}
cd "$(dirname "$0")/../.." || exit 1
D=datasets/AIphysicalteam4
S=scripts/collection_v2
PARTS="base_a base_b t1 t2_fork_0_3 t2_fork_0_0 t2_fork_3_1 t2_knife_3_0 t2_knife_2_1 t2_knife_2_3"
until grep -q "^EXIT=" $L/B-v2-base_a.log && grep -q "^EXIT=" $L/B-v2-base_b.log && grep -q "ALL_TARGETED_DONE" $L/B-v2-targeted.log; do sleep 60; done
echo "collection finished $(date -u +%FT%TZ)"
bad=$(grep -h "^EXIT=" $L/B-v2-base_a.log $L/B-v2-base_b.log $L/B-v2-targeted.log | grep -vc "^EXIT=0")
names=""
for p in $PARTS; do
  [ -f $D/Cutlery_Arrangement_v2_$p/meta/info.json ] || { echo "missing part $p"; bad=1; }
  names="$names Cutlery_Arrangement_v2_$p"
done
if [ "$bad" != "0" ]; then echo "MERGE_SKIPPED: a process failed or a part is missing"; exit 1; fi
source scripts/sim_env.sh >/dev/null
python $S/merge_parts.py Cutlery_Arrangement_v2 $names 2>&1 | grep -v -i warn
[ -f $D/Cutlery_Arrangement_v2/meta/info.json ] || { echo "MERGE_FAILED"; exit 1; }
python $S/check_v2.py $D/Cutlery_Arrangement_v2 0.12
python $S/analyze_smoke.py $D/Cutlery_Arrangement_v2 | tail -6
echo "MERGE_DONE $(date -u +%FT%TZ)"
