"""Make HF branch `main` hold exactly the dataset files of branch `v2`, without re-uploading them.

One commit on main: delete main's data/meta/videos files that v2 does not have, copy every LFS file
from v2 server-side (CommitOperationCopy), and re-add v2's small non-LFS files (downloaded first).
The commit is pinned to main's current head, so it fails instead of overwriting a concurrent change.

Usage: python copy_v2_to_main.py           # dry run: print the plan only
       python copy_v2_to_main.py --commit  # create the commit, then verify main == v2
"""

import sys

from huggingface_hub import CommitOperationAdd, CommitOperationCopy, CommitOperationDelete, HfApi, hf_hub_download

REPO, KIND = "AIphysicalteam4/Cutlery_Arrangement", "dataset"
DIRS = ("data", "meta", "videos")
V2_COMMIT = "dfb8f9d9583738782807fb5a1352fd68e938b868"
api = HfApi()


def files(revision):
    tree = api.list_repo_tree(REPO, repo_type=KIND, revision=revision, recursive=True)
    return {f.path: f for f in tree if hasattr(f, "size") and f.path.split("/")[0] in DIRS}


def heads():
    return {b.name: b.target_commit for b in api.list_repo_refs(REPO, repo_type=KIND).branches}


h = heads()
assert h["v2"] == V2_COMMIT, f"v2 moved: {h['v2']}"
main_head = h["main"]
v2, main = files(V2_COMMIT), files(main_head)
ops = [CommitOperationDelete(p) for p in sorted(set(main) - set(v2))]
n_copy = n_add = 0
for p, f in sorted(v2.items()):
    if f.lfs is not None:
        ops.append(CommitOperationCopy(src_path_in_repo=p, path_in_repo=p, src_revision=V2_COMMIT))
        n_copy += 1
    else:
        local = hf_hub_download(REPO, p, repo_type=KIND, revision=V2_COMMIT)
        ops.append(CommitOperationAdd(path_in_repo=p, path_or_fileobj=local))
        n_add += 1
print(f"main {main_head[:7]} ({len(main)} files) <- v2 {V2_COMMIT[:7]} ({len(v2)} files)")
print(f"plan: delete {len(set(main) - set(v2))}, server-side copy {n_copy}, re-add small files {n_add}")
for o in ops:
    print("  ", type(o).__name__.replace("CommitOperation", ""), getattr(o, "path_in_repo", None))

if "--commit" not in sys.argv:
    sys.exit("dry run only; pass --commit to apply")

info = api.create_commit(
    REPO, repo_type=KIND, revision="main", operations=ops, parent_commit=main_head,
    commit_message=f"main = v2 ({V2_COMMIT[:7]}): full recollection, _PLACE_OFFSET 0.12, 272 episodes",
)
print("commit", info.oid)

new_main = files(info.oid)
same_paths = set(new_main) == set(v2)
same_content = all(
    new_main[p].size == v2[p].size
    and (new_main[p].lfs.sha256 if new_main[p].lfs else new_main[p].blob_id)
    == (v2[p].lfs.sha256 if v2[p].lfs else v2[p].blob_id)
    for p in v2 if p in new_main
)
print(f"verify: same paths {same_paths}, same sizes and hashes {same_content}")
print("branches:", {k: v[:7] for k, v in heads().items()})
