# 失敗回合判讀說明（Cutlery Arrangement）

Rollout 的 log 只有起始位置和成敗，沒有失敗原因，所以每個失敗回合都要看影片判讀，再填進 `failures.csv`。

## 1. 步驟

1. 從 Hugging Face 下載 checkpoint（公開的 repo，不用登入），每個版本放在自己的資料夾。v1 的正式評估用 main，
   也就是 100k 步（commit `0e656a6`），不加 `--revision`；中間版在 branch `step20k`、`step40k`、`step60k`、`step80k`
   （手冊寫的 `step-<step>` 不存在），用 `--revision` 指定：

   ```bash
   hf download AIphysicalteam4/act_cutlery_v1_100k --repo-type model --local-dir checkpoints/act_cutlery_v1_100k
   hf download AIphysicalteam4/act_cutlery_v1_100k --repo-type model --revision step20k --local-dir checkpoints/act_cutlery_v1_step20k
   ```

   `meta.json` 會記下 `model.safetensors` 的 sha256，報告就靠它對應到哪一版。
2. 評估時加 `--record`，每回合會存一支影片到 `outputs/eval/<name>/videos/`：

   ```bash
   python scripts/run_eval.py act_cutlery_v1_100k --task cutlery_arrangement --checkpoint checkpoints/act_cutlery_v1_100k --record
   ```

   檔名就是回合編號和成敗，例如 `episode_007_failed.mp4`。**編號從 0 開始**，和 `rollout.jsonl`、`failures.csv` 相同；
   終端機印的 `Evaluating episodes 8-8` 是從 1 開始，所以會多 1。

   錄影只讀取 policy 收到的影像，不影響回合本身。2026-12-18 在 3090 上實測：40 秒的回合約多 3–6 秒（約 4%），
   一支約 0.7 MB，50 回合全錄約 35 MB。v1 和 v2 要嘛都錄、要嘛都不錄，比較的條件才一致。
3. 把 `outputs/eval/<name>/` 整個資料夾複製到自己的電腦，以下步驟都不需要模擬器。
4. 產生分類表，只會列出失敗的回合，`video` 欄是對應的影片：

   ```bash
   uv run python scripts/summarize_eval.py outputs/eval/act_cutlery_v1_100k --init-labels
   ```

5. 先用縮圖快速瀏覽，看不清楚再開影片：

   ```bash
   uv run python scripts/video_frames.py outputs/eval/act_cutlery_v1_100k/videos/*_failed.mp4 --strip 8
   ```

6. 填 `label`、`object` 和 `note`（第 3、4 節），再跑一次 `summarize_eval.py`（不加 `--init-labels`）就會統計。

報告要用的原尺寸截圖：`video_frames.py <影片> --at 0 12.5 end --camera front`，單位是秒，`end` 是最後一格。

## 2. 看畫面時的左右

影片左半是 front 相機，右半是 wrist 相機。**front 相機在機器人對面，所以畫面左右和機器人相反。**

| 物體 | 顏色 | 目標（機器人的方向） | 在 front 畫面上的目標 | 在 front 畫面上的起點 |
|---|---|---|---|---|
| 叉子 `fork` | 粉紅 | 盤子左邊（−x） | 盤子的**右**邊 | 偏左 |
| 刀子 `knife` | 橘 | 盤子右邊（+x） | 盤子的**左**邊 | 偏右 |

也就是兩個物體都要越過盤子中線，換到畫面的另一側。如果畫面上叉子停在盤子左邊，那是**放反或沒移動**，不是成功。

成功條件（`eval/cutlery_arrangement_eval.py`）：叉子和刀子的中心**同時**落在各自的 10 × 10 cm 方框內。方框中心在盤子中心左右
12 cm，以盤子當下的位置為準，所以盤子被推動時方框也會跟著動。條件只看水平位置，**不看高度、角度，也不看夾爪有沒有放開**，
而且一成立回合就立刻結束。因此成功影片的最後一格，物體可能還夾在手上，這是正常的。

## 3. 怎麼填

`label` 填**最早出錯**的那件事，因為後面的問題多半是它造成的。`object` 填出錯的物體。

| `label` | 什麼情況 |
|---|---|
| `not_grasped` | 沒抓到：夾爪沒碰到、夾空，或推走物體，物體一直沒離開桌面 |
| `dropped` | 抓到但掉落：已經離開桌面，還沒到目標就掉了 |
| `misplaced` | 放置偏移：有放開，但位置在方框外（包含放反邊）；`note` 寫偏移方向（第 4 節） |
| `gripper_not_opened` | 夾爪沒開：已經到目標位置，卻一直沒放開 |
| `timeout` | 超時：動作都正確，只是時間不夠 |
| `other` | 其他，在 `note` 寫原因；刀叉互相帶起、盤子被推動用第 4 節的固定寫法 |

- `object` 填 `fork`、`knife` 或 `both`。`both` 只用在兩個物體各自發生**同一種**失敗；如果失敗種類不同，填最早的那個，另一個寫在
  `note`。真的無法歸給某個物體時可以留空，統計會顯示 `not given`。
- log 裡每個失敗回合都是時間到才結束，所以**不要因為跑滿 40 秒就填 `timeout`**；前面沒有其他錯誤才填。
- 示範資料的順序是先放刀子、再放叉子，可以用來判斷 policy 做到哪一步。
- `gripper_not_opened` 通常只會發生在第一個物體。第二個物體一進方框就算成功，不需要放開。
- 固定由同一個人判讀 v1 和 v2，標準才會一致。

## 4. 判讀約定（`note` 的固定寫法）

v1 的 demonstration 有三個已知的偏差，見 C 的 `report/data_quality.md`（Demonstration 品質檢查）。rollout 很可能出現同樣的失敗，所以
這三種情況的 `note` 一律用下面的寫法開頭，必要時在後面補充，之後才能直接用文字搜尋統計，並和資料品質的結果對照。

| 情況 | `label` | `object` | `note` 開頭 |
|---|---|---|---|
| 放在方框外，偏向盤子那側 | `misplaced` | 偏出的物體 | `偏向盤子` |
| 放在方框外，偏離盤子那側 | `misplaced` | 偏出的物體 | `偏外` |
| 放到盤子的另一邊 | `misplaced` | 放反的物體 | `放反` |
| 只在前後方向（y）偏出方框 | `misplaced` | 偏出的物體 | `前後偏` |
| 夾一支時把另一支一起帶起或拖動 | `other` | 正在夾的物體 | `刀叉互相帶起` |
| 手臂或物體把盤子推離原位 | `other` | 推動盤子的物體（夾爪本身撞到就留空） | `盤子被推動` |

- 方向以盤子為準，不用畫面的左右，避免 front 相機的鏡像（第 2 節）。x、y 兩個方向都偏出時，寫 x 方向（`偏向盤子` 或 `偏外`）。
- 依據：
  - **偏向盤子**：state machine 把刀叉放在離盤子中心 0.10 m，評估方框中心在 0.12 m，所以所有 demonstration 都偏向盤子
    （叉子平均 +1.3 cm、刀子 −1.5 cm），往盤子方向只有約 3 cm 餘裕，往外有約 7 cm。分開記方向，才看得出 policy 是否學到這個偏差。
  - **刀叉互相帶起**：186 筆 v1 裡有 37 筆；叉子起點和已放好的刀子 x 相差不到 2 cm 的 34 筆全都發生。評估用同一條重置規則，
    rollout 也會遇到。帶起之後掉落或放偏，仍然填 `other`，因為帶起是最早出錯的那件事。
  - **盤子被推動**：v1 的 episode 43 把盤子推了 10.3 cm，這筆 demonstration 會教 policy 推盤子。評估的方框跟著盤子當下的
    位置移動，盤子一被推動，已經放好的物體也可能跟著出界，所以之後的放置偏移都算它造成的：只要它比其他錯誤早發生，就填這一項。
