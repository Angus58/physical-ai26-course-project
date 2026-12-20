#!/usr/bin/env bash
# Record the seven targeted parts of v2 one after another (the third of the three parallel processes).
#
#   scripts/collection_v2/run_targeted.sh 2>&1 | tee ~/logs/B-v2-targeted.log
#
# RECONSTRUCTED from the role-B experiment log (Section 3.6): presets, seeds and attempts below are the
# ones that produced v2; the original script was lost with the collection VM. It has not been run in this form.
#   t1          configuration B (fork and knife start less than 4 cm apart in x)
#   t2_<cell>   one utensil restricted to one of the six v1 pose cells with fewer than 5 episodes
# All parts use the placement offset 0.12, like the two base parts.

S=$(dirname "$0")
while read -r preset seed n; do
  "$S/run_part.sh" "$preset" 0.12 "$preset" "$seed" "$n"
done <<'EOF'
t1           43 30
t2_fork_0_3  44 10
t2_fork_0_0  45 10
t2_fork_3_1  46 10
t2_knife_3_0 47 10
t2_knife_2_1 48 10
t2_knife_2_3 49 10
EOF
echo "ALL_TARGETED_DONE $(date -u +%FT%TZ)"
