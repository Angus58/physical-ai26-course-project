# 4.1 Data Quality Analysis

預設收資料設定產生的 v0 完全落在評估分布之外；修正後的 v1 涵蓋全部光照條件與語言指稱，物體位置 32 格中 26 格達標。用 v1 訓練的 policy 在公開評估成功 37/50（74%）；分布內外、與最近示範的距離、光照都無法把成敗分開。13 個失敗中 7 個來自兩種刀叉起點相近的配置，與逐幀檢查 v1 demonstration 時發現的刀叉互相帶起一致；另外 4 個連續沒夾起，資料無法解釋。v2 因此補收刀叉起點相近的配置，整批重收時再修正放置位置。v0、v1、v2 使用同一組 spec，結果可以直接比較。

LaTeX 版本：`data_quality.tex`，附錄圖表在 `data_quality_appendix.tex`（預覽：`tectonic data_quality_preview.tex`）。

## v2 Data Collection Tasks

座標與 spec 相同（env-local，公尺）；沒列出的物體與光照維持 v1 設定（刀子 x 6.89–7.01、y 3.09–3.20，叉子 x 6.99–7.11、y 3.00–3.11，光源 2000–8500、2800–6800 K，name/color 各 50%）。

| | Task | Setting | Episodes |
|---|---|---|---|
| T1 | Close starts (zone B) | knife x 6.98–7.00, fork x 7.00–7.02; y as v1. Every start has fork–knife x < 4 cm; the 8 cm rule rejects about 1/3 | 20 |
| T2 | Gap cells | 6 cells below; per cell, narrow that object to the cell, keep the other as v1 | 6 × 5 |
| T3 | `_PLACE_OFFSET` 0.10 → 0.12 | full recollection only: 186 episodes with v1 ranges, then T1 and T2 | 186 |
| T4 | Hold the 11 flagged demos | 45, 54, 90, 97, 101, 118, 139, 144, 163, 170, 179; delete only after T1 adds clean zone B demos. Keep ep 43 and co-lift demos | – |

| Object | Cell (i, j) | x (m) | y (m) | Episodes | Expected | Needed |
|---|---|---|---|---|---|---|
| fork | (0, 3) | 7.000–7.025 | 3.075–3.100 | 3 | 6.3 | +2 |
| fork | (0, 0) | 7.000–7.025 | 3.000–3.025 | 4 | 9.7 | +1 |
| fork | (3, 1) | 7.075–7.100 | 3.025–3.050 | 4 | 9.7 | +1 |
| knife | (3, 0) | 6.975–7.000 | 3.100–3.125 | 3 | 6.3 | +2 |
| knife | (2, 1) | 6.950–6.975 | 3.125–3.150 | 4 | 8.6 | +1 |
| knife | (2, 3) | 6.950–6.975 | 3.175–3.200 | 4 | 9.7 | +1 |

收法二選一：

- 接在 v1 後面（分工表的做法，複製 v1 後 `--resume`）：做 T1、T2、T4，約加收 50 筆，`_PLACE_OFFSET` 維持 0.10。
- 整批重收：做全部四項，配置 A（評估起點的 21%）隨之消失，時間允許時選這個。

T1 的起點在 v1 有 12/16 筆出現路徑偏離或碰撞；state machine 判定成功的都保留，收完由 C 逐幀檢查後回報。

## Generalization Axes and Spec Requirements

我們檢查 STAR-Gen 的三個軸，範圍等於公開評估檔的隨機化範圍。位置格子取 2.5 cm：細長的刀叉起點偏移這個距離時，抓取點就要跟著改變。每格至少 5 筆，每個物體共需 80 筆，約為 v1 落在評估範圍內筆數的一半；某格不足即代表局部分布缺口，與資料總量無關。光照切 3×3 格，每格寬約 1830 intensity、1170 K，前方相機在這個尺度可以看出亮度與色偏差異。ACT 不讀 task text，Object Properties 不影響本組 policy；我們仍檢查它，以確認 name/color 比例與評估一致。

| Axis (STAR-Gen) | Requirement | Grid / minimum |
|---|---|---|
| Object Poses (VB-POSE) | fork x 7.00–7.10, y 3.00–3.10 m | 4×4, ≥5 / cell |
| | knife x 6.90–7.00, y 3.10–3.20 m | 4×4, ≥5 / cell |
| Image Augmentations (V-AUG) | intensity 2500–8000, 3000–6500 K | 3×3, ≥5 / cell |
| Object Properties (S-PROP) | name and color reference | ≥20 / reference |

## Dataset Verification: v0 (Default Collection Settings)

v0 三軸都未達標：刀叉起點全部落在評估區域外，光照集中在 1 格，color 指稱幾乎沒有出現。逐幀檢查只發現 1 筆刀叉互相帶起，但抬升高度平均 27 cm，這是修正前 state machine 的 runaway lift，v1 降到 10 cm。v0 不適合訓練，只用來測試訓練與 rollout 流程。

| | v0 (`fb39018`) | v1 (`a49f448`) |
|---|---|---|
| Episodes | 32 | 186 |
| Fork / knife start in eval area | 0 / 0 | 146 / 148 |
| Fork / knife cells met | 0/16 / 0/16 | 13/16 / 13/16 |
| Lighting cells met | 1/9 | **9/9** |
| References seen | 2/4 | **4/4** |
| Last frame meets eval success rule | 32/32 | 186/186 |

![v0 完全落在評估分布外，v1 填滿評估分布](figures/dq/initial_positions_v0_v1.png)
![光照與 3×3 spec 格子](figures/dq/lighting_v0_v1.png)

## Dataset Verification: v1 (Corrected Collection Settings)

### Coverage

v1 的光照與指稱達標，位置兩個物體各缺 3 格（缺格表在 v2 任務，熱圖見附錄）。缺最多的叉子 (0,3) 與刀子 (3,0) 都緊鄰兩個區域的交界：reset 時刀叉距離小於 8 cm 就重新抽樣，Monte Carlo 模擬顯示這兩格的期望筆數只有 6.3，其他格為 9.7。評估使用同一規則，起點落在這兩格的機率也較低（4.5% vs. 平均 6.6%）。 B 刻意把收資料範圍放寬約 1 cm 以備 private test，落在評估範圍內的筆數因此從 186 降到約 147，每格期望從約 12 筆降到 9.7 筆；依 binomial 計算，每個物體預期約 1 格不足 5 筆，缺到 3 格的機率約 7%，屬於抽樣偏低。缺的都只差 1–2 筆，rollout 也顯示它們不影響成功率。末幀檢查依盤子當下的位置判定，與評估相同，186 筆全部成功；B 原先回報的 185/186 是以盤子原位判定。

### Demonstration Quality

覆蓋率只看第一幀。我們另外逐幀檢查每筆 episode：刀叉位置取自 dataset，夾爪軌跡由 joint state 經 forward kinematics 算出，再投影回前方相機影片標註；dataset 沒有記錄盤子，我們從影像分割盤子並追蹤其位置（雜訊 < 1.5 cm）。v1 有 134 筆沒有異常。

- **Episode 43** 是唯一推動盤子的示範：叉子生成時疊在刀子上，夾刀時被一起抬起後掉落，把盤子推開 10.3 cm；其餘 185 筆的盤子偏移都在 2.5 cm 以內。state machine 依盤子當下的位置放置，評估也依盤子當下的位置判定，所以這筆仍然成功，並示範了盤子被推開後的補救；評估同樣可能出現疊放的起點，我們予以保留。
- **刀叉互相帶起**（37 筆）只在叉子起點與已放好刀子的 x 差小於 2 cm 時發生（34/34，差 > 4 cm 時 0/113）；評估會出現同樣的起點，這些成功示範予以保留。
- **路徑偏離與碰撞**出現在 episode 45, 54, 90, 97, 101, 118, 139, 144, 163, 170, 179：夾刀後手臂偏離直線路徑 12–38 cm，或在夾取前撞開另一支餐具。偏離路徑的 7 筆中有 5 筆在 state machine 從抬起切換到搬運的第 484 幀出現超過 0.33 rad 的單幀 joint target 跳動（正常 0.08–0.15 rad）。
- **放置偏差**影響所有示範：state machine 放在距盤子 0.10 m，評估方框中心在 0.12 m，最差只剩 0.4 cm 餘裕。

| Defect | v0 | v1 | v1 episodes |
|---|---|---|---|
| Plate pushed (> 2.5 cm, vision) | – | 1 | 43 |
| Stacked at spawn (> 0.8 cm above table) | 0 | 6 | 43, 118, 144, 163, 170, 179 |
| Co-lift (other utensil rises > 1 cm) | 1 | 37 | – |
| Carry detour (gripper > 5 cm off path) | 0 | 7 | 90, 97, 101, 118, 139, 144, 179 |
| Knocked (resting utensil moves > 2 cm) | 0 | 9 | 43, 45, 54, 90, 97, 101, 118, 163, 170 |
| Near miss (< 1 cm margin) | 0 | 7 | 15, 67, 102, 114, 151, 162, 164 |

### Rollout Success Within and Beyond Coverage

`compare` 把每個 rollout run 的起點放進各軸的格子，所有軸都被覆蓋的 run 才算 in distribution。v1 的光照與指稱已全部覆蓋，因此由 Object Poses 決定：35/50 個 run 在分布內，與 Monte Carlo 預估的 68% 一致。分布內成功率 77%、分布外 67%，兩者的 95% 信賴區間大幅重疊。格子只看單一物體，我們另外計算每個 run 與最近一筆 v1 demonstration 在刀叉四維起點上的距離：成功 run 平均 1.8 cm、失敗 run 平均 1.7 cm；光照切成三等分後，各段成功率介於 64% 與 86% 之間，信賴區間同樣重疊。v1 的資料量與覆蓋範圍已經足夠，失敗另有原因。

| Rollout | Overall | In distribution | Out of distribution |
|---|---|---|---|
| v1 (`act_cutlery_v1_100k`) | 37/50, 74% (60–84) | 27/35, 77% (61–88) | 10/15, 67% (42–85) |
| v2 | – | – | – |

seed 42，50 回合，RTX 3090；括號為 Wilson 95% 信賴區間。完整輸出：`dq/v1_compare.txt`、`dv/out/v1_rollout_analysis.txt`。

### Failure Analysis

我們把 E 判讀的 13 個失敗對照起點幾何。兩種刀叉起點相近的配置造成 7 個失敗。

- 配置 A：叉子起點距離已放好的刀子 x 不到 2 cm。state machine 把刀子放在 x = 7.10，叉子起點最遠也到 7.10，夾叉時夾爪碰到刀子，成功 2/6，失敗中 3 個帶起刀子、1 個沒夾起叉子。v1 有 44 筆配置 A 的示範，比例與評估相當（24% vs. 21%），問題出在放置位置，增加筆數無法解決。
- 配置 B：刀叉起點 x 相差不到 4 cm。夾刀時連叉子一起抬起，成功 0/3；v1 有 16 筆這種起點（評估 6%），其中 12 筆正是逐幀檢查標出的異常示範（ep 43 與上述 11 筆，疊放生成的 6 筆全在其中），乾淨的只有 4 筆，policy 沒有足夠的好範例學會處理。
- 其餘配置成功 35/41（85%）。剩下 4 個沒夾起（ep 44–47）的起點、最近示範距離與光照都和成功的 run 沒有差別，資料無法解釋，v2 不針對它補收。盤子被推動（ep 13）與刀子掉落（ep 34）各 1 次，未見規律。

| Failure | Episodes | Zone | Data-side cause | v2 action |
|---|---|---|---|---|
| Knife pick lifts fork | 11, 21, 36 | B | 3 of 16 demos show it | targeted zone B |
| Fork pick lifts placed knife | 14, 20, 49 | A | knife placed at x = 7.10 | `_PLACE_OFFSET` |
| Fork not grasped | 0 | A | same as above | `_PLACE_OFFSET` |
| Not grasped | 44, 45, 46, 47 | – | none found | – |
| Plate pushed | 13 | – | none found | – |
| Knife dropped in carry | 34 | – | none found | – |

![Rollout 起點與成敗（灰點為 v1 demonstration）；A、B 為兩種刀叉起點相近的配置](figures/dv/dv_rollout_geometry.png)

![(a) 失敗成因依起點配置著色；(b) 與最近 v1 demonstration 的距離；(c) 光照。只有起點配置把成敗分開](figures/dv/dv_rollout_factors.png)

## Data Sufficiency and the v2 Iteration

v1 的光照與指稱已經足夠；物體位置差 6 格共 8 筆，影響小。v2 的重點是 A、B 兩種配置，它們占 13 個失敗中的 7 個，任務見開頭。v2 收完後用同一組 spec 重跑 verify、逐幀檢查與 `compare`，填入 rollout 表的 v2 列。

## Appendix

![v1 覆蓋率熱圖（fork）](figures/dq/v1/object_pose__fork.png)
![v1 覆蓋率熱圖（knife）](figures/dq/v1/object_pose__knife.png)
![v1 覆蓋率熱圖（lighting）](figures/dq/v1/image_augmentation__rect_light.png)

![異常 episode 的軌跡與數量](figures/dv/dv_overview.png)
![刀叉互相帶起的成因](figures/dv/dv_colift.png)
![Episode 101：夾刀後手臂偏離 38 cm，把叉子撞開](figures/dv/dv_ep101.png)
![末幀相對評估方框中心的 x 偏移](figures/dv/dv_margin.png)
![盤子追蹤與光照](figures/dv/dv_plate_light.png)
![compare：v1 覆蓋率與 rollout 成功率（fork）](figures/dq/v1_compare/object_pose__rollout_local__fork.png)
![compare：v1 覆蓋率與 rollout 成功率（knife）](figures/dq/v1_compare/object_pose__rollout_local__knife.png)
![Episode 43：疊放 → 一起被抬起 → 叉子掉落撞開盤子 → 依盤子新位置放好，仍算成功](figures/dv/dv_ep43.png)
