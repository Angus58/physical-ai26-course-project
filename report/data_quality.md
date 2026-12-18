# 4.1 Data Quality Analysis

預設收資料設定產生的 v0 完全落在評估分布之外。修正後的 v1 涵蓋了全部光照條件與兩種語言指稱；物體位置的 32 個格子中有 26 格達標，其餘 6 格各差 1–2 筆。本節依序說明選軸與 spec 要求、驗證結果、覆蓋率圖、rollout 在覆蓋範圍內外的成功率，以及 v2 的補收決策。所有數字來自 `scripts/store.py verify`；v0、v1、v2 使用同一組 spec 檔，前後結果可以直接比較。

LaTeX 版本：`data_quality.tex`（預覽：`tectonic data_quality_preview.tex`）。

## 選軸與 spec 要求

我們檢查 STAR-Gen（Gao et al., arXiv:2503.01238）定義的三個軸。Object Poses 與 Image Augmentations 的要求範圍等於公開評估檔 `eval/cutlery_arrangement_eval.py` 的隨機化範圍（nominal position ± randomization range）。以 Object Poses 為例，物體 o 的區域切成 4×4 個格子，每格的要求為：第一幀物體位置落在該格的 episode 數 ≥ m。

| Axis (STAR-Gen) | Spec file | Requirement | Grid / minimum |
|---|---|---|---|
| Object Poses (VB-POSE) | `my_specs/object_pose.ttl` | fork x 7.00–7.10, y 3.00–3.10 m; knife x 6.90–7.00, y 3.10–3.20 m | 4×4 (2.5 cm), ≥5 / cell |
| Image Augmentations (V-AUG) | `my_specs/image_augmentation.ttl` | `rect_light` intensity 2500–8000, 3000–6500 K | 3×3, ≥5 / cell |
| Object Properties (S-PROP) | `my_specs/object_property.ttl` | name and color reference, per object | ≥20 / reference |

各值的理由：

- **格子 2.5 cm**：細長的刀叉起點偏移約 2.5 cm 時，夾爪的抓取點就要跟著改變；更細的格子只會增加收資料成本。
- **m = 5**：每個物體至少需要 4·4·5 = 80 筆，約為 v1 落在評估範圍內筆數的一半。某格不足時，問題出在局部分布，與資料總量無關。
- **光照 3×3、每格 ≥5**：每格寬約 1830 intensity、高約 1170 K，前方相機畫面在這個尺度出現可辨識的亮度與色偏差異。
- **Object Properties 每種指稱 ≥20**：ACT 不讀 task text，這一軸不影響本組 policy。我們仍檢查它：成本只有一個 spec 檔，並能確認資料的 name/color 比例與評估一致（各 50%）。

v1 的收資料範圍刻意比評估範圍寬約 1 cm，作為 private test configuration 的餘裕；這些 episode 在報告中列為 `WARNING`（區域外），不計入覆蓋。

## 驗證結果

| | v0 (default config) | v1 (corrected config) |
|---|---|---|
| HF revision | `v0-default` @ `fb39018` | `v1` @ `a49f448` |
| Episodes / frames | 32 / 46,240 | 186 / 268,770 |
| Fork / knife / both start in eval area | 0 / 0 / 0 | 146 / 148 / 117 |
| Fork cells met (≥5) | 0/16 | 13/16 |
| Knife cells met (≥5) | 0/16 | 13/16 |
| Lighting cells met (≥5) | 1/9 | **9/9** (min 7) |
| References seen (≥20) | 2/4 | **4/4** |
| Last frame meets eval success rule | 32/32 | 185/186 |

v0 三軸都未達標：刀叉起點 0/32 落在評估範圍內，光照 31/32 集中在同一格，color reference 0 筆。v1 的 Image Augmentations 9/9 格與 Object Properties 4/4 種指稱達標；Object Poses 的叉子、刀子各 13/16 格達標，因此該軸判定未達標。

coverage 工具只看第一幀，我們另外用評估的成功規則檢查每個 episode 的最後一幀（`scripts/dq_final_frame.py`）：v0 32/32、v1 185/186 符合。唯一的例外 episode 43 中，刀叉相對盤子原位都偏了約同一個向量（x 約 −5 cm、y 約 −5 到 −7 cm），相對被推開後的盤子則擺放正確。dataset 沒有記錄盤子位置，這個推論來自兩支餐具一致的偏移量。這筆 demonstration 會教 policy 推動盤子，v2 將它移除。所有 episode 長度都是 1445 幀（60 fps 下 24.1 s）。

## 覆蓋率圖

![v0 完全落在評估分布外，v1 填滿評估分布（刀叉起點）](figures/dq/initial_positions_v0_v1.png)
![每個 episode 的光照與評估範圍及 3×3 spec 格子](figures/dq/lighting_v0_v1.png)

`verify` 產生的 v1 格子計數圖：`figures/dq/v1/object_pose__fork.png`、`object_pose__knife.png`、`image_augmentation__rect_light.png`（v0 在 `figures/dq/v0/`）。未達標的 6 格（`queries/uncovered_cells.rq`）：

| Object | Cell (i, j) | x (m) | y (m) | Episodes | Expected | Needed |
|---|---|---|---|---|---|---|
| fork | (0, 3) | 7.000–7.025 | 3.075–3.100 | 3 | 6.3 | +2 |
| fork | (0, 0) | 7.000–7.025 | 3.000–3.025 | 4 | 9.7 | +1 |
| fork | (3, 1) | 7.075–7.100 | 3.025–3.050 | 4 | 9.7 | +1 |
| knife | (3, 0) | 6.975–7.000 | 3.100–3.125 | 3 | 6.3 | +2 |
| knife | (2, 1) | 6.950–6.975 | 3.125–3.150 | 4 | 8.6 | +1 |
| knife | (2, 3) | 6.950–6.975 | 3.175–3.200 | 4 | 9.7 | +1 |

缺最多的兩格有共同的結構性成因：叉子 (0, 3) 與刀子 (3, 0) 都緊鄰兩個區域的交界點 (7.00, 3.10)，而 reset 時只要刀叉起點距離小於 8 cm，兩者就一起重新抽樣。我們以 Monte Carlo 模擬這條規則（`report/spacing_density_mc.py`，2×10⁶ 次抽樣）：186 筆 v1 資料在這兩個角落格的期望值只有 6.3 筆，其他格為 9.7 筆。公開評估使用同一條規則，起點落在這兩格的機率也只有 4.5%（平均 6.6%）。其餘 4 個缺格的期望值為 8.6–9.7 筆，屬於抽樣誤差。

## 覆蓋範圍內外的 rollout 成功率

`compare` 把每個 rollout run 的起始條件放進各軸的格子；一個 run 在所有軸都被覆蓋時，才算 in distribution。v1 的光照與語言指稱已全部覆蓋，因此 in distribution 由 Object Poses 決定：刀叉兩者的起點都要落在達標的格子。依評估的 reset 規則模擬，預期 68% 的 run 在分布內，50 輪中約 16 輪在分布外，數量足以比較兩邊的成功率。

*待補：v1、v2 rollout log 跑完 `compare` 後填入。*

| Rollout | Runs | In distribution | Success (in) | Success (out) |
|---|---|---|---|---|
| v1 (`act_cutlery_v1_100k`) | 50 | TBD | TBD | TBD |
| v2 | 50 | TBD | TBD | TBD |

## 資料是否足夠與 v2 的修改

光照與語言指稱的覆蓋已經足夠，v2 沿用相同設定。物體位置還差 6 格共 8 筆。v2 做三項修改：

1. 定點補收：每個缺格把該物體的 `pose_ranges` 縮到該格（±0.5 cm），各收約 5 筆成功 episode，共約 30 筆。照原設定隨機補收需要再多約 100 筆成功，每個角落格才有約 85% 的機率補滿。
2. 移除 episode 43。
3. v1 `compare` 之後，優先補收失敗 run 起點所在的格子。
