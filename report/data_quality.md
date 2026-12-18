# 4.1 Data Quality Analysis

預設收資料設定產生的 v0 完全落在評估分布之外。修正後的 v1 涵蓋了全部光照條件與兩種語言指稱；物體位置的 32 個格子中有 26 格達標，其餘 6 格各差 1–2 筆。覆蓋率只看每筆 episode 的第一幀，因此我們另外逐幀檢查了 186 筆 v1 的影片與軌跡：134 筆沒有任何異常，37 筆出現刀叉互相帶起，12 筆建議移除或人工複查，1 筆因盤子被推動而不符評估規則。本節依序說明選軸與 spec 要求、驗證結果、覆蓋率圖、demonstration 品質檢查、rollout 在覆蓋範圍內外的成功率，以及 v2 的補收決策。覆蓋率的數字來自 `scripts/store.py verify`，v0、v1、v2 使用同一組 spec 檔；品質檢查的程式在 `report/dv/`。

LaTeX 版本：`data_quality.tex`，附錄圖表在 `data_quality_appendix.tex`（預覽：`tectonic data_quality_preview.tex`）。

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

## Demonstration 品質檢查

**方法。** 每筆 episode 使用三種訊號：(1) 軌跡：dataset 每幀的刀叉位置；夾爪 TCP 由 9 維 joint state 經 Franka forward kinematics 算出（ready pose 誤差 < 1 mm）。(2) 影像標註：用前方相機內外參（焦距 55 mm、水平 aperture 38.11 mm，位姿取自 task config）把 3D 位置投影回影片，圈出物體與夾爪軌跡。(3) 盤子追蹤：dataset 沒有記錄盤子位置，我們在前方影像分割綠色盤子，把質心反投影到桌面；手臂遮擋會讓質心偏移最多約 4 cm，因此每筆都與同一幀所有 episode 的中位數比較，雜訊上限 1.5 cm（95 百分位）。一筆正常的 demonstration 見 `figures/dv/dv_anatomy.png`：state machine 以固定時長依序夾刀、放刀、夾叉、放叉，每個物體 725 幀，最後一次放開後再錄 50 幀，所以每筆都是 1445 幀。

| Defect | Rule | v0 | v1 | v1 episodes |
|---|---|---|---|---|
| Stacked at spawn | a utensil starts > 0.8 cm above the table | 0 | 6 | 43, 118, 144, 163, 170, 179 |
| Co-lift | the other utensil rises > 1 cm during a pick | 1 | 37 | 5, 17, 18, … |
| Knocked | a resting utensil moves > 2 cm before its pick | 0 | 9 | 43, 45, 54, 90, 97, 101, 118, 163, 170 |
| Carry detour | gripper leaves the pick-place line by > 5 cm | 0 | 7 | 90, 97, 101, 118, 139, 144, 179 |
| Near miss | last frame < 1 cm inside a success square | 0 | 7 | 15, 67, 102, 114, 151, 162, 164 |
| Eval fail | last frame outside a success square | 0 | 1 | 43 |
| Plate pushed (vision) | last-frame plate offset > 2.5 cm | – | 1 | 43 (10.3 cm) |

![異常 episode 的軌跡與數量](figures/dv/dv_overview.png)

v0 的 32 筆只有 1 筆異常；它的問題在於抬升高度（平均 27 cm，即修正前的 runaway lift），v1 降到 9–10 cm。v1 的異常集中在四類：

**刀叉互相帶起（37 筆）。** 夾叉子時把已放好的刀子一起帶起 2–7 cm，或夾刀子時帶起疊在上面的叉子。成因是幾何：叉子起點與已放好的刀子 x 座標相差不到 2 cm 時，34/34 筆都會帶起刀子；相差超過 4 cm 時 0/113 筆。刀叉長軸沿 y 方向，8 cm 最小間距只限制 root 點，長條形本體仍會重疊。評估使用同一條重置規則，叉子的評估起始區域（x 7.00–7.10）與刀子的目標方框（x 7.07–7.17）重疊，rollout 同樣會遇到。除 episode 43 外這些 demonstration 都成功，示範了這種情況下的正確行為，我們予以保留。

![刀叉互相帶起的成因](figures/dv/dv_colift.png)

**盤子被推動（episode 43）。** 叉子生成時疊在刀子上；夾刀時叉子被一起抬起，在 10 s 落在盤子旁；盤子追蹤顯示盤子在同一時刻位移 6 cm，最後偏移 10.3 cm。state machine 以盤子的即時位置計算放置目標，於是刀叉相對被推開的盤子擺放正確，相對評估時的盤子位置則落在方框外。其餘 185 筆的盤子偏移都在 2.5 cm 以內。這筆 demonstration 會教 policy 推動盤子，v2 將它移除。

![Episode 43](figures/dv/dv_ep43.png)
![盤子追蹤與光照](figures/dv/dv_plate_light.png)

**搬運路徑偏離與碰撞（12 筆）。** 7 筆在夾到刀子後夾爪偏離直線路徑 12–38 cm，其中 episode 101 把刀子甩到 x = 7.44，途中把叉子撞開 28 cm（`figures/dv/dv_ep101.png`）；另有 5 筆在夾刀時把叉子推動 2–6 cm。這 7 筆中有 5 筆的 joint target 在單一幀內跳動超過 0.33 rad，正常 episode 為 0.08–0.15 rad。每筆 episode 最大的單幀跳動都發生在第 484 幀，也就是 state machine 從「抬起」切換到「移向目標」的瞬間；25 筆超過 0.2 rad。dataset 沒有記錄刀叉姿態角，偏離的確切原因（夾取 yaw 或 IK 解切換）無法從錄製訊號確定。這 12 筆最後都成功，但 ACT 會直接模仿 action chunk 中的跳動，建議 v2 移除或人工複查。

**放置偏向盤子。** state machine 把刀叉放在距盤子中心 0.10 m 處，評估方框中心在 0.12 m。所有 demonstration 都偏向盤子一側（叉子平均 +1.3 cm、刀子 −1.5 cm），最差的叉子只剩 0.4 cm 餘裕，7 筆不到 1 cm（`figures/dv/dv_margin.png`）。policy 往盤子方向多偏 3 cm 就失敗，往外有 7 cm 餘裕，這個不對稱來自資料本身。

**影像本身。** 前方相機距桌面約 1.9 m，刀叉在畫面中只有約 20 像素，夾取時常被夾爪擋住；刀叉細節主要來自手腕相機。兩支相機以 30 Hz 更新而 dataset 以 60 fps 錄製，相鄰兩幀影像有一半相同；rollout 使用同一設定，兩者一致。光照沒有造成過曝（沒有像素飽和），但強光會降低盤子的色彩對比（r = −0.49）。v1 有 113/186 筆在開頭約 1 s 內背景亮度逐漸變化（10 幀內中位數 4.7、最大 12.9 灰階），v0 只有 1/32 筆；錄製的光照值在整筆 episode 內固定，這個變化與上一筆的光照差只有弱相關（r ≤ 0.31），機制無法從資料確定。episode 2 從第 1080 幀起盤子在兩支相機中都變成半透明輪廓，是 186 筆中唯一的盤子渲染異常。

## 覆蓋範圍內外的 rollout 成功率

`compare` 把每個 rollout run 的起始條件放進各軸的格子；一個 run 在所有軸都被覆蓋時，才算 in distribution。v1 的光照與語言指稱已全部覆蓋，因此 in distribution 由 Object Poses 決定：刀叉兩者的起點都要落在達標的格子。依評估的 reset 規則模擬，預期 68% 的 run 在分布內，50 輪中約 16 輪在分布外，數量足以比較兩邊的成功率。

*待補：v1、v2 rollout log 跑完 `compare` 後填入。*

| Rollout | Runs | In distribution | Success (in) | Success (out) |
|---|---|---|---|---|
| v1 (`act_cutlery_v1_100k`) | 50 | TBD | TBD | TBD |
| v2 | 50 | TBD | TBD | TBD |

## 資料是否足夠與 v2 的修改

光照與語言指稱的覆蓋已經足夠，v2 沿用相同設定。物體位置還差 6 格共 8 筆，demonstration 品質則有四項可以修正。v2 做以下修改：

1. 定點補收：每個缺格把該物體的 `pose_ranges` 縮到該格（±0.5 cm），各收約 5 筆成功 episode，共約 30 筆。照原設定隨機補收需要再多約 100 筆成功，每個角落格才有約 85% 的機率補滿。
2. 移除 episode 43；另外 11 筆路徑偏離或撞到餐具的 episode（45, 54, 90, 97, 101, 118, 139, 144, 163, 170, 179）先用 LeRobot dataset visualizer 人工複查，再決定是否移除。
3. 把 state machine 的 `_PLACE_OFFSET` 從 0.10 改為 0.12，讓放置位置對準評估方框中心，兩側各有 5 cm 餘裕。
4. 保留刀叉互相帶起的 episode：評估同樣會出現這種起始條件。
5. v1 `compare` 之後，優先補收失敗 run 起點所在的格子。
