# 團隊手冊（Team Handbook）

本組 Course Project 的共用規則與指令範本。分工與 5 天時程見群組分享的「Course Project 五人分工與 5 天時程」文件；本手冊只放**怎麼操作**。

> 這個 repo 是公開的。**不要**把主機位址、SSH port、密碼、HF / W&B token 寫進任何檔案。連線資訊一律放群組置頂訊息。

---

## 0. 基本資訊（A 負責維護）

| 項目 | 值 |
|---|---|
| 任務 | **Cutlery Arrangement**：叉子放盤子左邊、刀子放盤子右邊 |
| Task ID（收資料用） | `HCIS-CutleryArrangement-SingleArm-v0` |
| Eval file（rollout 用） | `eval/cutlery_arrangement_eval.py`（每回合 40 秒） |
| Spec 範本 | `specs/cutlery_arrangement/` |
| 收資料設定檔 | `packages/simulator/src/simulator/tasks/cutlery_arrangement/cutlery_arrangement_env_cfg.py` |
| State machine | `packages/simulator/src/simulator/datagen/state_machine/cutlery_arrangement.py` |
| `HF_USER` | `AIphysicalteam4`（HF 組織，顯示名稱 NTUST） |
| Dataset repo（HF） | `AIphysicalteam4/Cutlery_Arrangement`：**只有這一個 repo**，各版本放在不同 branch（`v0-default`、`v1`、`v2`），`main` 放「目前要看的最新版」，給 LeRobot dataset visualizer 用（它只讀 `main`） |
| W&B entity / project | `chen930714-twa-national-taiwan-university-of-science-an` / `lerobot` |
| W&B run：v0 smoke test（確認學校伺服器訓練流程能跑通，不是正式結果） | [pq8t12zx](https://wandb.ai/chen930714-twa-national-taiwan-university-of-science-an/lerobot/runs/pq8t12zx) |
| W&B run：v1 / v2 正式訓練 | `<開跑後補上>` |
| 主力 policy | ACT |
| 實驗紀錄表位置 | `<分享文件或試算表連結>` |

### 0.1 任務重點：預設收資料設定和評估不一致（B、C 必讀）

repo 預設的收資料設定，和評估檔 `eval/cutlery_arrangement_eval.py` 的隨機範圍**不一樣**。照預設設定收的資料幾乎完全落在評估範圍之外。以下數字取自兩個檔案的 `init_state.pos` 加上 `pose_ranges`，單位是公尺，env-local 座標（就是 spec 用的座標系）：

| 項目 | 預設收資料設定 | 評估（rollout） |
|---|---|---|
| 刀子初始位置 x | 6.75 – 6.85 | 6.90 – 7.00 |
| 刀子初始位置 y | 3.00 – 3.10 | 3.10 – 3.20 |
| 叉子初始位置 x | 7.12 – 7.15 | 7.00 – 7.10 |
| 叉子初始位置 y | 3.02 – 3.05 | 3.00 – 3.10 |
| 光照強度 | 4500 – 5500 | 2500 – 8000 |
| 色溫（K） | 5300 – 5900 | 3000 – 6500 |
| 用顏色稱呼物體的比例 | 1% | 50%（ACT 不讀文字，影響不大） |
| 兩物體最小間距 | 0.08 | 0.08 |

盤子固定在 (7.00, 2.90)。物體旋轉不會隨機。

**對各角色的影響：**

- **B**：收 v1 之前，要先把設定檔裡刀子和叉子的 `init_state.pos`、`pose_ranges`，以及 `intensity_range`、`color_temperature_range` 改成**至少涵蓋評估範圍**。為了排行榜的 private test，建議再稍微放寬。改動要 commit，報告第 2 節要寫明。
- **C**：spec 的區域建議對齊上表的「評估」欄。可以先用預設設定收一小批資料（例如 30 筆）做 `verify`，當成「修正前」的覆蓋率證據。這批資料不必訓練，成本很低，卻能直接寫進報告的 before / after。
- **B 也要注意成功條件不一致**：state machine 判斷成功的條件比較寬鬆（刀叉距離盤子中心 15 cm 以內，且分在左右兩側）。評估的條件比較嚴格：
  - 叉子要在盤子中心 x − 0.12 m 的 10 × 10 cm 方框內
  - 刀子要在 x + 0.12 m 的 10 × 10 cm 方框內
  - y 方向偏離盤子不能超過 5 cm

  所以存下來的 demo 不一定都符合評估標準。收完後建議抽查幾筆最後一個 frame 的 `object_position`；必要時可以把 state machine 的 `_SUCCESS_MAX_DIST_XY` 和判斷條件改得和評估一致。
- **左右的定義**：機器人面向 +y，叉子在 −x（機器人的左手邊），刀子在 +x。從前方相機的畫面看，**左右剛好相反**，看影片判讀失敗原因時要注意。

---

## 1. 機器與用途

| 機器 | 用途 | 主要使用者 | 規則 |
|---|---|---|---|
| GlowsAI #1（L40S 46GB） | 收資料（Isaac Sim） | B | 單 GPU，不需 `CUDA_VISIBLE_DEVICES`；依第 6 節排程表登記 |
| 學校伺服器（Quadro RTX 8000 48GB） | 訓練：主力 ACT v1 → v2，以及比較實驗（Diffusion 或另一組 ACT 超參數） | D | 共用機器，開跑前先 `nvidia-smi` 確認 GPU 沒被別人占用 |
| 3090 主機 | Rollout 評估（Isaac Sim） | E | 有多張卡時，指令前加 `CUDA_VISIBLE_DEVICES=<n>` 固定用同一張 |
| GlowsAI #2（4090，可選） | #1 不夠用時才開，給 B 收資料 | B | 用完即 Release |
| 組員筆電 | 資料驗證（只讀檔，不需 GPU）、寫報告 | C、全員 | — |

- **訓練不再用 3090，改在學校伺服器的 Quadro RTX 8000 上跑**。學校伺服器只做訓練，只需要一般環境（`make install-gen`），不需要 `make install-sim`。
- **3090 主機改成跑 rollout**，需要模擬環境（`make install-sim`）。
- **機器之間一律經 Hugging Face 傳檔**：GlowsAI 收完 dataset → `hf upload` → 學校伺服器 `hf download` 後訓練 → checkpoint `hf upload` → 3090 `hf download` 後 rollout（指令見第 4 節）。
- **正式評分用的 rollout（v1、v2 各 50 輪）一律在 3090 主機上跑，而且用同一張卡**，確保前後比較的硬體一致。
- 環境分兩個，不要混用：
  - **模擬環境** `.venv-sim`：`make launch-sim`，提示字元 `(simulator)`。收資料、rollout 在這裡。
  - **一般環境** `.venv`：`make launch-gen`，提示字元 `(general)`。訓練、驗證、`hf` 上傳在這裡。
- GlowsAI 的 VM 映像檔會自動啟動 conda（提示字元出現 `(env_isaaclab)` 或 `(base)`）。執行任何 `make` 之前先 `conda deactivate`，提示字元只能有一個環境名稱。

---

## 2. 命名規則

| 東西 | 格式 | 範例 |
|---|---|---|
| Dataset（HF） | 單一 repo + 版本 branch | `AIphysicalteam4/Cutlery_Arrangement`，branch `v0-default`、`v1`、`v2` |
| Dataset（本機資料夾，也是收資料時的 `--lerobot_dataset_repo_id`） | `Cutlery_Arrangement_<版本>` | `datasets/AIphysicalteam4/Cutlery_Arrangement_v1` |
| 驗證 store | 跟本機資料夾同名（`ingest` 預設） | `stores/Cutlery_Arrangement_v1` |
| Smoke test dataset | `Cutlery_Arrangement_smoke_<名字縮寫>`，只留本機、不上傳 | `Cutlery_Arrangement_smoke_b` |
| 訓練 job / output_dir | `<policy>_cutlery_v<輪次>_<steps>` | `act_cutlery_v1_60k` |
| Policy repo（HF） | 同 job 名稱 | `AIphysicalteam4/act_cutlery_v1_60k` |
| Spec 資料夾 | `my_specs/` | `my_specs/object_pose.ttl` |
| tmux session | `<角色>-<工作>` | `B-collect-v1`、`D-train-v1`、`E-rollout-v1` |

- `output_dir` 和 dataset 資料夾都**不能重複使用**，否則會 `FileExistsError`。
- 每個 dataset、checkpoint 上傳後，把 HF commit hash 記進實驗紀錄表。

### 2.1 HF dataset 的版本規則

HF 上只有 `AIphysicalteam4/Cutlery_Arrangement` 一個 dataset repo，**版本用 branch 區分**；本機則每個版本各用一個資料夾。

| 版本 | 內容 | HF branch | 本機資料夾 |
|---|---|---|---|
| v0 | 預設設定收約 30 筆，只做 verify、不訓練（「修正前」的證據） | `v0-default`（目前也在 `main`） | `Cutlery_Arrangement_v0` |
| v1 | 設定修正後的第一輪資料 | `v1`（同時推到 `main`） | `Cutlery_Arrangement_v1` |
| v2 | v1 + 依覆蓋率缺口補收的資料 | `v2`（同時推到 `main`） | `Cutlery_Arrangement_v2` |

- **為什麼本機要分資料夾**：同一個資料夾不能重錄（會 `FileExistsError`）；分開也讓 `stores/` 自動分成 v0、v1、v2 三個，C 才能做前後比較。
- **上傳**一律指定 branch，例如 v1：`hf upload AIphysicalteam4/Cutlery_Arrangement datasets/AIphysicalteam4/Cutlery_Arrangement_v1 --repo-type dataset --revision v1`。每個版本確定要用之後，再不指定 `--revision` 推一次到 `main`，visualizer 才看得到。
- **下載**一律指定 branch（`--revision v1`），不要直接抓 `main`，`main` 會隨新版本改變。
- **LeRobot dataset visualizer 只讀 `main`**（網址寫死 `resolve/main`，無法選 branch）。要看哪一版，就把那一版推到 `main`；連結是 `https://lerobot-visualize-dataset.hf.space/AIphysicalteam4/Cutlery_Arrangement/episode_0（改最後的數字換 episode）`。舊版本仍保留在各自的 branch。
- **v2 的做法**：先把本機 `Cutlery_Arrangement_v1` 整個複製成 `Cutlery_Arrangement_v2`，再用 `--lerobot_dataset_repo_id AIphysicalteam4/Cutlery_Arrangement_v2 --resume` 往後接。
- **權限**：repo 在 HF 組織 `AIphysicalteam4` 底下，**組員各自用自己的 HF 帳號和 token 上傳**，不要共用 token。要上傳的人（B 傳 dataset、D 傳 checkpoint）必須是組織成員，而且角色至少是 **write**；C 和 E 只需要下載，repo 是公開的，不登入也能下載。每個人在自己使用的機器上執行 `hf auth login`，貼上自己的 token（建議用 fine-grained token，只開組織 repo 的寫入權限）。
- **公開設定**：LeRobot dataset visualizer 只讀得到公開的 dataset，報告第 7 節也要求公開連結。最晚繳交前要把 dataset 和最佳 checkpoint 設成 public。

---

## 3. 每次開新終端機都要做

```bash
conda deactivate 2>/dev/null
cd ~/physical-ai26-course-project
export HF_USER=AIphysicalteam4      # 組織名稱；建議寫進 ~/.bashrc
make launch-sim    # 或 make launch-gen，視工作而定
```

長時間工作（安裝、收資料、訓練、rollout）**一律在 tmux 裡跑**：

```bash
tmux new -s B-collect-v1     # 開新 session
# Ctrl+b d                   # 離開，程式繼續跑
tmux attach -t B-collect-v1  # 回來
tmux ls                      # 看有哪些 session
```

SSH 在 tmux 外斷線會讓程式被中止，正在寫的 dataset 可能壞掉。

---

## 4. 指令範本

### 4.1 收資料（B；模擬環境，GlowsAI #1）

```bash
python scripts/datagen/generate.py \
  --task HCIS-CutleryArrangement-SingleArm-v0 \
  --num_demos 250 \
  --device cuda --enable_cameras --headless \
  --record --use_lerobot_recorder \
  --lerobot_dataset_repo_id ${HF_USER}/Cutlery_Arrangement_v1 \
  --seed 42
```

- `--use_lerobot_recorder` 必加，否則寫出 HDF5，無法訓練也無法驗證。
- `--num_demos` 是**嘗試次數**，只有成功的會存下來。
- `--seed` 必填並記錄（預設是當下時間，無法重現）。
- `--num_envs N` 可平行跑多個環境加速（L40S 記憶體較多時可試）；teleop 只能 `--num_envs 1`。
- 停止**只能用 Ctrl+C**，不可 `kill -9`。Ctrl+C 沒反應才從另一個終端 `pkill -9 -f scripts/datagen/generate.py`，且該 dataset 要重收。
- 資料夾已存在會 `FileExistsError`；要接著收就加 `--resume`（已存的 episode 也算進 `--num_demos`）。
- v2 建議做法：先複製 v1 資料夾成 v2，再用 `--resume` 往後接，v1 保留做 baseline。

快速檢查 dataset：

```bash
python -c "
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import os; u=os.environ['HF_USER']; r='Cutlery_Arrangement_v1'
ds = LeRobotDataset(f'{u}/{r}', root=f'datasets/{u}/{r}')
print(ds.num_episodes, ds.num_frames, ds.fps); print(list(ds.features))"
```

上傳 HF（一般環境）並用 [LeRobot dataset visualizer](https://huggingface.co/spaces/lerobot/visualize_dataset) 檢查：

```bash
hf upload ${HF_USER}/Cutlery_Arrangement datasets/${HF_USER}/Cutlery_Arrangement_v1 --repo-type dataset
hf upload ${HF_USER}/Cutlery_Arrangement datasets/${HF_USER}/Cutlery_Arrangement_v1 --repo-type dataset --revision v1
```

### 4.2 資料驗證（C；一般環境，筆電即可）

```bash
hf download ${HF_USER}/Cutlery_Arrangement --repo-type dataset --revision v1 --local-dir datasets/${HF_USER}/Cutlery_Arrangement_v1
uv run python scripts/store.py ingest --dataset datasets/${HF_USER}/Cutlery_Arrangement_v1
uv run python scripts/store.py verify --store stores/Cutlery_Arrangement_v1 \
  --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl
uv run python scripts/store.py query --store stores/Cutlery_Arrangement_v1 --query-file queries/uncovered_cells.rq
uv run python scripts/store.py explore --store stores/Cutlery_Arrangement_v1
```

- `stores/` 不進 Git。**每一輪的 `stores/<repo>/figures/` 都要另外備份**（報告要用），因為下一次 `verify` 會刪掉舊的 compare 結果與圖。
- `my_specs/*.ttl` 要 commit 到 fork。

### 4.3 訓練（D；一般環境，學校伺服器 Quadro RTX 8000）

先把 dataset 從 HF 下載到學校伺服器：

```bash
hf download ${HF_USER}/Cutlery_Arrangement --repo-type dataset --revision v1 --local-dir datasets/${HF_USER}/Cutlery_Arrangement_v1
```

比較實驗用同一個指令，換一個 `output_dir` / `job_name` / `policy.repo_id`。RTX 8000 有 48 GB，ACT 的記憶體用量不大，兩個 job 可以同時跑在同一張卡上，但會互相拖慢；趕時間時以主力訓練優先。

```bash
lerobot-train \
  --dataset.repo_id=${HF_USER}/Cutlery_Arrangement \
  --dataset.root=datasets/${HF_USER}/Cutlery_Arrangement_v1 \
  --policy.type=act \
  --policy.device=cuda \
  --policy.chunk_size=100 \
  --policy.n_action_steps=100 \
  --steps=<steps> \
  --save_freq=<save_freq> \
  --output_dir=outputs/train/act_cutlery_v1_<steps> \
  --job_name=act_cutlery_v1_<steps> \
  --wandb.enable=true \
  --policy.repo_id=${HF_USER}/act_cutlery_v1_<steps>
```

- 預設 `--steps=100000`、`--save_freq=20000`、`--batch_size=8`。v1 的 steps 以「8–12 小時內跑完」為準；`--save_freq` 設小一點，讓 E 能先測中間 checkpoint。
- RTX 8000（Turing 世代）的 FP32 算力比 3090 低，但記憶體有 48 GB，可以加大 `--batch_size`。**要改就在 v1 一開始決定**，v2 不能再動。
- **v1 與 v2 的超參數必須完全相同**，前後差異才只反映資料。
- OOM 就降 `--batch_size`。影片解碼錯誤代表沒裝 ffmpeg。
- 第一次訓練前要在學校伺服器上 `wandb login`（只在自己的 SSH 終端輸入 token）。訓練曲線記在 W&B project `lerobot`（連結見第 0 節）。
- 訓練跑完會自動 push 最後的 checkpoint 到 `--policy.repo_id`。**中間的 checkpoint 要手動上傳**，E 才能在 3090 先測（`<step>` 是 `checkpoints/` 底下的資料夾名稱，例如 `020000`）：

```bash
hf upload ${HF_USER}/act_cutlery_v1_<steps> \
  outputs/train/act_cutlery_v1_<steps>/checkpoints/<step>/pretrained_model \
  --repo-type model --revision step-<step>
```

### 4.4 Rollout 評估（E；模擬環境，3090 主機）

先把 checkpoint 從 HF 下載到 3090（中間版本加 `--revision step-<step>`）：

```bash
hf download ${HF_USER}/act_cutlery_v1_<steps> --repo-type model \
  --local-dir checkpoints/act_cutlery_v1_<steps>
```

```bash
python scripts/rollout.py \
  --task=eval/cutlery_arrangement_eval.py \
  --policy_type=lerobot-act \
  --policy_checkpoint_path=checkpoints/act_cutlery_v1_<steps> \
  --device=cuda --enable_cameras --headless \
  --eval_rounds=50 \
  --seed=42
```

- 正式評分固定 `--seed=42`、`--eval_rounds=50`，不要改。
- 從 HF 取得 checkpoint：`hf download ${HF_USER}/<policy_name> --repo-type model --local-dir checkpoints/<policy_name>`。
- 便宜實驗（不必重訓）：`--policy_action_horizon=<n>`（ACT 最多為 `chunk_size`）、換不同步數的 checkpoint、換不同 `--seed`。
- 每次 rollout 會寫 `outputs/rollout/<timestamp>.jsonl`，把檔名記進實驗紀錄表並交給 C。

### 4.5 Rollout 與 dataset 比對（C；一般環境）

```bash
uv run python scripts/store.py compare --store stores/Cutlery_Arrangement_v1 \
  --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl \
  --rollout-log outputs/rollout/<timestamp>.jsonl
```

### 4.6 上傳最佳 checkpoint（D；一般環境）

```bash
hf upload ${HF_USER}/<policy_name> outputs/train/<job_name>/checkpoints/last/pretrained_model --repo-type model
```

---

## 5. Git 規則

- `origin` = 本組 fork（`Angus58/physical-ai26-course-project`），**只 push 到這裡**：`git push origin main`。
- `upstream` = 課程 repo，**只能 fetch**。建議設定成無法 push：
  ```bash
  git remote set-url --push upstream DISABLED_read_only
  ```
- 課程更新：`git fetch upstream && git merge upstream/main && git push origin main`。
- 程式與 config 的修改在自己的電腦 commit / push；共用主機和 GlowsAI 上只 `git pull`，不在那裡改程式。
- 該 commit 的：config 修改、state machine 修改、`my_specs/*.ttl`、本手冊。
- 不可 commit 的：`datasets/`、`outputs/`、`checkpoints/`、`stores/`（已在 `.gitignore`）、任何 token 或密碼、主機連線資訊。

---

## 6. GlowsAI #1 使用排程表

Rollout 已移到 3090 主機，GlowsAI #1 現在只給 B 收資料（headless，不需要人看），不必再分白天晚上。其他人要用之前仍在這裡登記；不夠用再開 GlowsAI #2。

| 日期 | 時段 | 使用者 | 工作 | tmux session |
|---|---|---|---|---|
| D1 | 白天 | A | 安裝與驗收 | `setup` |
| D1 | 下午–傍晚 | B | 收 v1 → 上傳 HF |  |
| D2 | 晚上 | B | 收 v2 |  |
| D3 | 早上 | B | v2 收尾 → 上傳 HF |  |

E 的 rollout 時程（都在 3090 主機）：D2 v1 中間 ckpt 試跑 → v1 rollout 50 輪；D3 action horizon / checkpoint 比較；D4 v2 rollout 50 輪。

---

## 7. 實驗紀錄表欄位

每產生一個 dataset、checkpoint 或 rollout 結果，負責人當下就填一列：

| 日期 | 執行人 | 類型 | Dataset（repo + hash） | Checkpoint（repo + hash 或路徑） | Seed | Eval rounds | 成功率 | 機器 | 備註 |
|---|---|---|---|---|---|---|---|---|---|

類型：收資料 / 訓練 / rollout / verify / compare。報告第 7 節的連結與可重現性說明都從這張表取。

---

## 8. GlowsAI 使用規則

- VNC 連線未加密：**不要在 VNC 畫面裡輸入 token 或密碼**，改在 SSH 終端輸入。
- Release 之前確認：dataset 已上傳 HF、config 已 push、需要的話先做 Snapshot（省下重裝 `install-sim` 的時間）。
- 用完就 Release，否則持續扣 credit。

---

## 9. 常見問題

| 狀況 | 處理 |
|---|---|
| 提示字元出現兩個環境名稱，例如 `(env_isaaclab)(simulator)` | `exit` 後先 `conda deactivate` 再重開 |
| `FileExistsError`（dataset 或 output_dir） | 換新名稱，或收資料時加 `--resume` |
| Dataset 讀不到 / Parquet footer error | 收資料時被強制中止；換新 id 重收 |
| 訓練第一個 batch 就影片解碼錯誤 | 沒裝 ffmpeg：`sudo apt-get install -y ffmpeg` |
| 訓練 OOM | 降 `--batch_size` |
| Isaac Sim 第一次啟動很久 | 正常，在編譯 shader，等幾分鐘 |
| `hf download` 找不到 repo 或 revision | 確認上傳者已 `hf upload` 完成、`HF_USER` 一致、branch 名稱正確 |
