#!/usr/bin/env bash
# After merge_when_done.sh logs MERGE_DONE: upload datasets/.../Cutlery_Arrangement_v2 to the HF branch v2,
# then download meta/info.json from that branch and compare it with the local copy.
# Original script from the collection VM; only the log and repository paths are no longer hard-coded.
L=${LOGS:-$HOME/logs}; R=AIphysicalteam4/Cutlery_Arrangement
cd "$(dirname "$0")/../.." || exit 1
B=.venv-sim/bin
D=datasets/AIphysicalteam4/Cutlery_Arrangement_v2
until grep -qE "MERGE_DONE|MERGE_SKIPPED|MERGE_FAILED" $L/B-v2-merge.log; do sleep 60; done
grep -q MERGE_DONE $L/B-v2-merge.log || { echo "UPLOAD_SKIPPED: merge did not finish"; exit 1; }
n=$($B/python -c "import json;print(json.load(open('$D/meta/info.json'))['total_episodes'])")
[ "$n" -ge 200 ] || { echo "UPLOAD_SKIPPED: only $n episodes"; exit 1; }
until $B/hf auth whoami >/dev/null 2>&1 && ! $B/hf auth whoami 2>&1 | grep -q "Not logged in"; do
  echo "waiting for hf auth login $(date -u +%T)"; sleep 120
done
echo "uploading $n episodes as $($B/hf auth whoami 2>&1 | head -1) $(date -u +%FT%TZ)"
$B/python - <<PY || { echo "UPLOAD_FAILED: branch"; exit 1; }
from huggingface_hub import HfApi
api = HfApi()
names = [b.name for b in api.list_repo_refs("$R", repo_type="dataset").branches]
if "v2" not in names:
    api.create_branch("$R", repo_type="dataset", branch="v2", revision="main")
print("branch v2 ready")
PY
# the branch starts as a copy of main (v1): remove v1's data/meta/videos so only v2 files remain
$B/hf upload $R $D . --repo-type dataset --revision v2 --exclude "images/*" \
  --delete "data/**" "meta/**" "videos/**" \
  --commit-message "v2 full recollection: _PLACE_OFFSET 0.12, v1 ranges + T1 zone B + T2 gap cells, $n episodes (git 991a679)" \
  || { echo "UPLOAD_FAILED"; exit 1; }
$B/python - <<PY || { echo "UPLOAD_VERIFY_FAILED"; exit 1; }
import json
from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
p = hf_hub_download("$R", "meta/info.json", repo_type="dataset", revision="v2", force_download=True)
remote, local = json.load(open(p)), json.load(open("$D/meta/info.json"))
assert remote == local, "info.json differs"
files = api.list_repo_files("$R", repo_type="dataset", revision="v2")
nv = sum(f.startswith("videos/") for f in files); nd = sum(f.startswith("data/") for f in files)
head = [b for b in api.list_repo_refs("$R", repo_type="dataset").branches if b.name == "v2"][0].target_commit
print(f"remote v2: {remote['total_episodes']} episodes, {remote['total_frames']} frames, {nd} data files, {nv} video files")
print("V2_COMMIT", head)
PY
echo "UPLOAD_DONE $(date -u +%FT%TZ)"
