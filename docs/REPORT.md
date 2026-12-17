# 圖結構與大小核 CPU 上的平行 Connected Components：完整報告（CPU + GPU）

> 數據來源：`results/cpu_*.csv`、`results/gpu_*.csv`（彙整見 `results/summary.md`、`results/gpu_summary.md`），圖表在 `figures/`。
> 所有時間：1 次 warm-up + 5 次量測取 median，只計演算法本身；每次結果都和 serial union-find 逐點比對。
>
> 這份是 `main` 分支的完整報告。只含 CPU 端的版本在 `cpu-experiments`（`docs/REPORT.md`），GPU 端的詳細報告是 `gpu-experiments` 的 `docs/GPU_NOTES.md`（`main` 也有）。

## 1. 題目定義

Connected components（CC）：把無向圖的頂點分成互相連通的群組。它是很多圖分析的前處理（社群偵測、影像分割、電路／網路分析等），
本身計算量是 O(n + m)，所以瓶頸在**不規則的記憶體存取**與**負載不平衡**，而不是算術。

研究問題：

- **RQ1 結構**：不同圖結構（道路、格網、三角網格、隨機、power-law、web、社群、極端的 path）下，各種平行 CC 演算法的表現差多少？為什麼？
- **RQ2 異質核心**：在 4 大核（Zen5, 5.1 GHz）＋ 4 小核（Zen5c, 3.5 GHz）的 CPU 上，排程方式如何影響負載平衡？「依核心速度加權」的 static 切分有沒有用？
- **RQ3 優化**：能否在 baseline（ECL-CC）表現差的圖上改進，且不讓其他圖變慢？每項優化各貢獻多少？

## 2. Baseline：ECL-CC（Jaiganesh & Burtscher, HPDC'18）

每個頂點 v 有 parent 指標 `nstat[v]`，形成一個森林，root 是元件代表（元件內最小 ID）。

1. **init**：`nstat[v]` = 第一個比 v 小的鄰居（沒有就是自己）。不用 atomic，已經連起一大堆邊。
2. **compute**：對每條 `v > u` 的邊，找兩端的 root（`representative`，邊找邊做 *intermediate pointer jumping*：把路徑上的指標往上跳一層），
   兩個 root 不同就用 CAS 把較大的 root 掛到較小的 root 下面；CAS 失敗就用新值重試。
3. **flatten**：每個點直接指向 root。

OpenMP 版用 `schedule(guided)`；GPU 版依度數分三層（thread / warp / block）。

## 3. 對照演算法

| 演算法 | 想法 | 預期弱點 |
|---|---|---|
| Serial union-find、BFS | 單執行緒參考 | 無平行 |
| Label propagation | 每輪把最小 label 推給鄰居（frontier + atomic min） | 輪數 ≈ 直徑，道路／path 圖爆掉 |
| Shiloach-Vishkin | hook + shortcut 迭代 | 每輪掃所有邊 |
| Afforest（Sutton et al., IPDPS'18；GAP benchmark） | 先只連每個點的前 2 個鄰居 → 估出最大元件 → 主迴圈略過最大元件的點 | 沒有巨大元件時無效 |

## 4. 我們的優化（`src/ecl_opt.cpp`，皆可單獨開關）

1. **Skip init edge**：init 已經把 v 連到第一個較小鄰居；若它在位置 0（排序過的鄰接表一定如此），compute 不用再處理。
   正確性：位置 0 若比 v 小，它必然是 init 選中的那條邊；若比 v 大，本來就不歸 v 處理。
2. **排程**：ECL-CC 只處理 `v > u` 的邊，**工作量隨頂點 ID 增加**；`guided` 一開始發很大的 chunk，造成不平衡。改用 `dynamic,1024`。
   另外實作 `hetero`：依核心最高頻率加權的 static 切分（大核分到較多）。
3. **Edge-balanced + heavy split**：以「點數＋邊數」切成等量工作，度數超過門檻的點拆成多個工作（CPU 版的三層分工）。
4. **Directed sampling（把 Afforest 的想法移植到 ECL-CC）**：先只處理每個點前 k 條中 `v > u` 的邊，抽 1024 個點估最大元件，
   主迴圈略過最大元件內的點。和 Afforest 不同，只取 ECL-CC 本來就要處理的邊，所以**取樣不增加工作量**。
   正確性：被略過的點 a 與未略過的點 b 之間的邊，由 b 負責（不論方向）；其餘邊由較大端負責。取樣時用固定快照（byte array）判斷是否在最大元件，避免執行中狀態改變造成漏邊。
5. **Auto**：取樣只有在「取樣邊以外還有很多邊」時划算 → 平均度數 ≥ 4 才開取樣與 edge-balancing（v1）。
   **v2（最終版）再加一條：度數分布偏斜（最大度數 ÷ 平均度數 ≥ 16）時改成雙向抽樣。** 依據是 v1 的消融數據（見 6.4）：
   需要抽樣的 14 張圖中，格網、三角網格、均勻隨機圖的偏斜度 ≤ 4.3，有向抽樣較快或相同（r4 差 0.1%）；power-law、網頁、引用、合著圖的偏斜度 ≥ 58.5，雙向抽樣全部較快（快 2–28%）。
   門檻 16 取在兩群之間（約為兩者的幾何平均），4.3–58.5 之間的任何值在這 18 張圖上都得到相同選擇。最大度數需要多掃一次 nindex（O(n)），計入計時。
   兩條規則都在 11 張設計時沒用過的圖上驗證過（E9，6.9）：方向規則成立，平均度數規則在 FEM 矩陣上失準。

6. **Init 只看第一個鄰居（`--init-first`，E8；由 E7 的階段時間與計數器分析找到）**：ECL-CC 的 init 逐一掃鄰接表直到找到比 v 小的鄰居；
   若 v 沒有較小的鄰居，整串鄰接表都白掃。鄰接表排序過時第一個鄰居就是最小的，只看它即可，結果與原本的 init 完全相同；
   鄰接表沒排序也仍然正確（第一個鄰居 > v 時 v 暫時是 root，主迴圈會處理它所有較小的鄰居；位置 0 仍是 init 邊，skip init edge 照樣成立）。
   每個點工作量固定，所以這個迴圈改用 static 排程（量到的加速包含「只看一個鄰居」與「static 排程」兩者）。
7. **大頁面（`--hugepages`，E7）**：圖與 parent 陣列用 2 MB 對齊並 `madvise(MADV_HUGEPAGE)`。節點的 THP 設定是 `madvise`，不加這個時所有陣列都是 4 KB 頁（AnonHugePages = 0）。
   這是系統層面的設定，對所有演算法都適用，所以不算進「我們的版本」，單獨報告。

**最終版本** = `-a ecl-opt --auto --sched dynamic --init-first`（1–6）。E1–E6 是在加入第 6 項之前做的（variant `dynamic+auto2`），E8 在同一批量測中比較加入前後。

試過但沒有幫助（保留在程式中、寫進報告當 negative result）：取樣前先壓縮 init 森林（`--compress-init`）；雙向取樣（`--sample-undirected`）在某些圖較好、某些較差。

## 5. 實驗設計

| 實驗 | 問題 | 設定 |
|---|---|---|
| E1 algos | RQ1 | 18 張圖 × 7 種演算法，8 threads |
| E2 scaling | RQ2 | 1→4 threads 只用大核、6/8 加入小核；另測只用小核 |
| E3 sched | RQ2 | big4 / little4 / mixed8 × 13 種排程，紀錄每個 thread 完成時間 |
| E3b ratio | RQ2 | hetero 的大小核權重 1.0–2.5 |
| E4 ablation | RQ3 | 逐項加入優化 |
| E5 reorder | RQ1 | 原始 / BFS / degree / random 頂點編號 |
| E6 params | RQ3 | heavy 門檻、取樣輪數 k |
| E7 hp + perf | RQ1–3 | 12 張圖 × 3 演算法 × {4 KB, 2 MB 頁}；`perf stat` 硬體計數器（只計 5 次計時的執行） |
| E8 init1 | RQ3 | 18 張圖：原版／ours（auto v2）／ours + init-first／Afforest／SV，同一批 |
| E9 newg | RQ3 | 11 張沒用過的圖：auto 可能做的三種選擇（不抽樣／有向／雙向）各跑一次，看 auto 是否選到最快的；2 輪 × 9 次 |

## 6. 結果與討論

所有數字為 1 次 warm-up 後 5 次的中位數（8 threads = 4 大核 + 4 小核，`OMP_PROC_BIND=close`，大核在前），每次結果都與 serial union-find 逐點比對。完整表格見 `results/summary.md`，原始資料見 `results/cpu_*.csv`。唯一未通過驗證的紀錄是 label propagation 在 europe_osm、path-16m 超過 60 秒上限而中止。

**版本說明**：E1、E2、E4、E5 用最終的 auto v2 規則（variant `dynamic+auto2`）重跑；auto v1（只看平均度數）時的原始數據保留在 `results/v1/`。E3、E3b、E6 沒有重跑（不涉及 auto 規則）。消融實驗中 europe_osm 那一批原版 ECL-CC 異常偏慢（164.5 ms，其他兩批 124–127 ms），單獨重跑該圖，異常的紀錄保留在 `results/logs/ablation_europe_outlier_rows.csv`。

### 6.1 RQ1：圖結構決定哪個演算法快（E1，`figures/e1_*.png`）

| 圖 | 原版 ECL-CC | ours | Afforest | SV | LP |
|---|---:|---:|---:|---:|---:|
| USA-road | 81.6 | 82.9 | 75.7 | 247.5 | 27,151 |
| europe_osm | 127.1 | 110.2 | 145.9 | 379.6 | >60,000 |
| kron_g500-21 | 33.9 | 11.3 | 14.9 | 106.8 | 46.1 |
| LiveJournal | 37.9 | 17.1 | 17.0 | 67.0 | 46.1 |
| uk-2002 | 98.2 | 78.1 | 72.5 | 404.1 | 285.4 |
| cit-Patents | 25.2 | 20.2 | 29.0 | 95.2 | 83.1 |
| path-16m | 94.8 | 84.6 | 159.5 | 691.4 | >60,000 |

（單位 ms，節錄；18 張圖完整表見 summary.md。）

- **直徑決定迭代式演算法能不能用。** LP / SV 每輪掃過所有邊，輪數與直徑成正比：road-USA（直徑 ≥ 8,263）LP 27.2 s，是原版 ECL-CC 的 333 倍；europe、path 超過 60 s。只有直徑 ≤ 30 的 as-skitter（1.14×）、coPapersDBLP（1.27×）LP 勝過原版。
- **Union-find 家族與直徑無關。** ECL-CC 與 Afforest 在 18 張圖上都落在原版的 0.59–2.99 倍之間。
- **最快的演算法**：ours 11 張、Afforest 6 張（road-USA、delaunay、LiveJournal、in-2004、uk-2002、as-skitter）、SV 1 張（2d-2e20，只有 0.9 ms）；原版 0 張。幾何平均加速：ours 1.63×（範圍 0.98–2.99）、Afforest 1.37×。
- **抽樣的適用範圍**：有巨大元件且度數高的圖抽樣最有效（kron 2.99×、coPapersDBLP 2.65×、amazon 2.43×）；平均度 ≈ 2 的圖前 2 條邊幾乎就是全部的邊，抽樣等於多做一遍：Afforest 在 path 0.59×、er-sparse 0.71×、europe 0.87×。
- **抽樣方向**：cit-Patents 只抽 v > u 的邊（auto v1）時只有 71.8% 的點進入最大元件、0.88×（輸原版，見 6.4）；auto v2 兩個方向都抽，98.2%、1.25×。
- **ours 唯一沒贏的圖**：road-USA 0.98×（平均度 2.41，auto 關閉抽樣，與原版持平）。Afforest 在網頁圖與 as-skitter 上仍比我們快（as-skitter 2.86× vs 2.03×、in-2004 1.57× vs 1.30×、uk-2002 1.36× vs 1.26×）。

### 6.2 RQ2：大小核 CPU 上的排程（E3，`figures/e3_*.png`）

- **負載不平衡的主因是工作量隨頂點 ID 遞增，不是大小核。** ECL-CC 只處理 `v > u` 的邊，ID 越大的點較小的鄰居越多。
  static 排程下最慢／最快 thread 完成時間比：kron 5.8×、rmat 6.4×、2D 格網 8.0×、cit-Patents 99×。
  只用 4 顆大核（同質）時，static 仍比原版 ECL-CC 慢 1.5–1.7×（rmat 1.71、patents 1.61、kron 1.53）。
- **大小核的影響在度數均勻的圖上看得最清楚。** static 下小核 thread 平均完成時間 ÷ 大核：road-USA 1.42、europe 1.41、delaunay 1.48、uk-2002 1.54，
  與時脈比 5.09/3.51 = 1.45 相近。依速度加權的 `hetero` static 把這個比例降到 1.03–1.11，road-USA 由 95.7 ms 降到 88.3 ms（−8%）。
  但 `hetero` 只消除鋸齒、消不掉 ID 造成的遞增，power-law 圖上仍慢 1.5–1.7×。
- **dynamic 不需要任何硬體資訊就同時解決兩者。** 4 種排程（static / hetero / guided / dynamic,1024）中 dynamic,1024 在 12 張圖有 8 張最快（2D 格網 0.45×、LiveJournal 0.55×、as-skitter 0.60× 原版時間）；
  guided 在 road-USA、delaunay、in-2004、uk-2002 略快 2–8%（頂點編號局部性好的圖，推測小 chunk 打散了 cache 局部性）。
- sanity check：big4 / little4（同質）上 `hetero` 與 `static` 結果相同，符合預期。

### 6.3 Strong scaling（E2，`figures/e2_scaling.png`）

- road-USA 原版 ECL-CC：1 大核 419 ms → 4 大核 128 ms（3.3×）→ 加入 4 小核 84.4 ms（4.96×）。1 顆小核 593 ms，比大核慢 1.41×。
- 單一小核比大核慢 1.21–1.61 倍（12 張圖中位數 1.41，時脈比 1.45）。
- **加入小核有用**：從 4 大核到 4 大 + 4 小，原版再快 1.46–1.76 倍；若小核速度 = 大核 ÷ 1.41，估算 (4 + 4/1.41)/4 ≈ 1.71。as-skitter（1.76）略高於估算，可能來自 cache／記憶體頻寬的差異。
- 小圖（2d-2e20，1M 點，2.6 ms）原版 8 threads 只到 1.46×，ours（dynamic）到 3.5×：原版 guided 的大 chunk 在小圖上切得太粗。
- ours 在 kron 8 threads 相對原版 1 thread 達 16.4×、r4-2e23 9.5×（抽樣讓總工作量下降，所以超過 thread 數）。

### 6.4 RQ3：消融實驗（E4，`figures/e4_ablation.png`）

18 張圖幾何平均，相對原版 ECL-CC：

| 設定 | geomean |
|---|---:|
| 重寫版（guided，不跳過 init 邊；應與原版相同） | 0.957 |
| + skip init edge | 0.998 |
| + dynamic,1024 | 1.203 |
| + edge-balanced | 1.192 |
| + sampling (k=2) | 1.444 |
| + edge-balanced + sampling | 1.395 |
| + edge-balanced + 雙向 sampling | 1.466 |
| + edge-balanced + sampling + compress-init | 1.353 |
| auto v1（平均度 ≥ 4 才抽樣，有向） | 1.562 |
| **auto v2（再依偏斜度選方向，ours）** | **1.655** |
| Afforest | 1.365 |

- 最大的三步是 dynamic 排程（1.00 → 1.20）、抽樣（→ 1.44）、依結構選擇（v1 1.56 → v2 1.66）。
- 重寫版 0.957、skip init edge +4%：guided 排程的版本兩批之間波動大（v1 那批分別是 1.019 與 1.083），這兩步的差異在量測誤差範圍內。
- 抽樣兩極化：kron 2.88×、amazon 2.68×、coPapersDBLP 2.67×，但 europe 0.64×、road 0.81×、path 0.88×。**auto v1（平均度 ≥ 4 才抽樣）** 讓兩邊都拿到較好的那一個。
- **auto v2（偏斜度 ≥ 16 時雙向抽樣）**：cit-Patents 0.88 → 1.22×、in-2004 1.12 → 1.32×、uk-2002 1.09 → 1.28×、kron 2.90 → 3.24×、rmat22 1.21 → 1.35×；格網、delaunay、r4 的選擇與 v1 相同（差異 ≤ 2%，屬量測誤差）。
  雙向抽樣讓更多點進入最大元件：cit-Patents 71.8% → 98.2%、uk-2002 77.5% → 92.0%、in-2004 68.4% → 81.3%、kron 62.3% → 73.6%。
- **門檻的選法與限制**：v1 數據中，需要抽樣的 14 張圖偏斜度分成兩群（≤ 4.3 與 ≥ 58.5），4.3–58.5 之間的任何門檻在這 18 張圖上的選擇都相同；但門檻仍是由同一批圖選出，沒有獨立的驗證集——這點由 E9 補上（6.9）。
- **負面結果**：edge-balanced（1.192 < dynamic 的 1.203）——dynamic,1024 已經夠平衡，多建 task 反而是開銷；compress-init（1.353 < 1.395）——多掃一遍的成本大於縮短路徑的好處。
- 這批與 E1 為獨立執行：原版 ECL-CC 時間兩批相差 −8% 至 +4%，ours −9% 至 +4%；所以 E1 的 geomean 是 1.63×、這裡是 1.66×。

### 6.5 頂點編號（E5，`figures/e5_reorder.png`）

8 張圖 × 4 種編號（原始 / BFS / 度數由大到小 / 隨機）：

- **隨機編號**讓格網與道路圖慢 2–5 倍（Afforest europe 4.8×、ours 2d 4.1×），power-law 圖幾乎不變（rmat、kron 的編號原本就是亂的）→ 道路圖快是因為原始編號的局部性。
- **BFS 編號**對道路圖幫助最大：road-USA 原版 86 → 43 ms、Afforest 78 → 35 ms、ours 82 → 52 ms。
- **hub 排前面（度數排序、從最大度數點開始的 BFS）對不同演算法效果相反**：原版 ECL-CC 在 kron 由 34 ms 變成 85–94 ms（慢 2.5–2.8×）、rmat 慢 1.7–1.8×、in-2004（度數排序）慢 2.6×；ours 快 1.7–2.7 倍、Afforest 快 2.9–3.7 倍（ours kron 11 → 6–7 ms、rmat 18 → 7–8 ms；Afforest rmat 20.5 → 5.6 ms）。
  原因（E7 驗證，見 6.7）：hub 排在最前面時，guided 的第一個（也是最大的）chunk 把 hub 整批給同一個 thread，其他 thread 很快做完就閒著；換成 dynamic 排程，同樣的重排反而讓我們的重寫版從 31 ms 變成 19 ms。抽樣則因為前 2 條邊剛好都連到 hub，一下子就把大多數點連進最大元件。
- 結論：比較演算法時頂點編號本身就能造成近 3 倍差異，論文數據需要註明編號。

### 6.6 參數（E6）

- **heavy 門檻**（edge-balanced 拆高度數點）：門檻 ≥ 4096 時各圖都在最佳值 4% 內；門檻太小（64）會慢到 2.05×（uk-2002）、1.71×（in-2004）：task 太多。預設 4096。
- **抽樣輪數 k**：ours k = 2 在 12 張圖中大多最佳或接近；k = 1 時跳過 init 邊後實際沒有抽到新邊，kron 57.9 ms vs 12.1 ms。cit-Patents k = 3–4 較好（22 ms vs 28 ms）。Afforest r = 2 最佳（as-skitter、2d 例外 r = 1）。
- **hetero 權重**（E3b）：最佳大小核權重 1.2–2.0，多數在 1.4–1.6，與時脈比 1.45 一致；但即使最佳權重，power-law 圖仍比 dynamic 慢。

### 6.7 硬體計數器與大頁面（E7，`figures/e7_*.png`）

方法：`perf stat -a -A`（每顆 CPU 分開）搭配 `--control` fifo，由 ccbench 在每次計時的執行前後開關計數，所以只算 5 次計時的執行、不含讀檔與驗證。
事件：cycles、instructions、L2 DTLB miss（page walk）、L1D demand fill、DRAM demand fill（每次最多 5 個事件，避免多工取樣）。計數時用 `OMP_WAIT_POLICY=passive`，閒置的 thread 睡眠而不是空轉，計數才只反映實際工作。
大頁面用 `--hugepages`，時間是兩輪交錯量測共 10 次的中位數。所有 720 筆計時紀錄 verified=1；原始資料 `results/cpu_hp.csv`、`results/cpu_perf.csv`，手動診斷紀錄 `results/logs/e7_kron_degree_diagnosis.txt`。

- **大頁面：page walk 幾乎消失，時間只快 0–11%。** ours 每條邊的 L2 DTLB miss 降到原本的 1/13–1/52（europe 0.046 → 0.0009；三種演算法全部在 1/3.5–1/175 之間）。
  時間的幾何平均加速：原版 1.005、ours 1.026、Afforest 1.045（最多 Afforest cit-Patents 1.11、europe 1.08；原版 0.93–1.08 之間，guided 的波動比效果大）。
  → page walk 每條邊只有 0.002–0.09 次，**TLB 不是 CC 的主要瓶頸**。
- **Afforest 在網頁圖上快，是因為做的事少，不是記憶體行為比較好。** 每條邊的指令數 ours ／ Afforest：uk-2002 7.3 ／ 4.3、in-2004 11.0 ／ 6.6、as-skitter 13.0 ／ 6.7、LiveJournal 9.4 ／ 5.3；
  每條邊的 DRAM demand fill 兩者相近（uk-2002 0.0096 ／ 0.0118），IPC 反而是 ours 較高（uk-2002 1.53 ／ 0.94）。
  各階段時間顯示 ours 在 uk-2002 上 init 就花了 25.8 ms（全部 78 ms 的 1/3），由此找到 E8 的優化。
- **抽樣省下的是指令。** kron 上原版每條邊 13.7 個指令、ours 1.8 個（少 7.6 倍），時間快 3 倍；IPC 從 2.4 降到 0.9——剩下的工作多是隨機存取。
- **BFS 重排讓道路圖快一倍，是因為 cache miss 少了。** road-USA 原版：指令數不變（每條邊 41.5 → 41.0），cycles 40.5 → 22.9，DRAM demand fill 0.017 → 0.0096，L1D demand fill 0.067 → 0.044，IPC 1.02 → 1.79。
  Afforest 的 DRAM demand fill 降更多（0.036 → 0.0086），所以 BFS 重排後 Afforest 最快。
- **hub 排前面讓原版變慢，是排程問題（驗證了 6.5 的推測）。** kron 度數排序後原版時間 34 → 86–151 ms（不同批與等待策略），但每條邊的 cycles 反而變少（5.8 → 3.7）。
  `msr/mperf ÷ msr/tsc`（核心沒有 halt 的時間比例）顯示 8 顆核心合計只有約 1.5 顆在跑：拿到第一個大 chunk 的 thread 在做，其他的已經做完在睡。
  控制實驗：我們的重寫版用 guided 時一樣是 33 → 81 ms，改成 dynamic 則是 31 → 19 ms（重排後反而更快），static 74 → 107 ms。拿到那個 chunk 的是哪顆核心每次不同，5 次時間在 94–151 ms 之間跳動。
- **小核的 IPC 比大核高。** 8 threads 同時跑時，小核 IPC ÷ 大核 IPC 的中位數是 1.12（36 組中 0.95–1.41）；負載下實測時脈（cycles ÷ 非 halt 時間）約 4.8 GHz 對 3.4 GHz（約 1.4 倍）。
  時脈較低時等記憶體所需的 cycle 數較少，所以小核實際只比大核慢約 1.4 ÷ 1.12 ≈ 1.25 倍，比時脈比 1.45 小——這也是依時脈加權（hetero）不準的原因之一。

### 6.8 由分析找到的優化：init 只看第一個鄰居（E8，`figures/e8_init_first.png`）

同一批量測（18 張圖、8 threads、5 次中位數，全部 verified=1，`results/cpu_init1.csv`）：

| | 相對原版的幾何平均 | 18 張圖的範圍 | 最快的圖數（原版／ours／Afforest／SV） |
|---|---:|---:|---|
| ours（auto v2） | 1.64× | 1.07–2.89× | — |
| **ours + init-first（最終版）** | **1.73×** | **1.15–3.38×** | 13 ／ Afforest 4 ／ SV 1 |
| Afforest | 1.35× | 0.58–2.63× | |

- init-first 本身：幾何平均再快 1.06 倍（0.98–1.17）；kron 1.17、cit-Patents 1.11、citationCiteseer 1.10、road-USA 1.09。init 階段 road-USA 13.8 → 7.8 ms、cit-Patents 4.7 → 2.9 ms、kron 3.8 → 2.2 ms。
- **18 張圖全部比原版快至少 1.15 倍**；之前唯一持平的 road-USA 現在是 1.16×（70.0 ms，也快過 Afforest 的 76.5 ms）。
- uk-2002 的 init 只從 25.8 降到 24.8 ms：它的 init 時間主要是每個點讀一條不同的 cache line（記憶體頻寬），不是白掃，所以 Afforest 在網頁圖上仍較快（Afforest 快的 4 張：as-skitter、in-2004、uk-2002、LiveJournal（差 2%））。
- 預試（`results/logs/init1_pretest_nova-c05_1216.csv`，另一批）結果一致：1.65 → 1.76×、init-first 1.06×。
- 6.10 的 GPU 對照以這個最終版為 CPU 基準：CPU 最快時間 road-USA 75.7 → 70.0、cit-Patents 20.2 → 17.7、kron 11.3 → 9.9 ms，GPU 與 CPU 各自勝出的圖不變。

### 6.9 auto 規則在沒用過的圖上是否成立（E9，`figures/e9_unseen_graphs.png`）

**做法**：在看任何結果之前，挑 11 張設計 auto 時沒用過的圖，涵蓋原本 18 張缺少的類型（`scripts/get_graphs.sh new`，來源見 `results/graphs_manifest.csv`）：
FEM／結構矩陣（audikw_1）、DNA 電泳矩陣（cage15）、電路（rajat31）、隨機幾何圖（rgg_n_2_23_s0）、合著／合作（coAuthorsDBLP、coPapersCiteseer、hollywood-2009）、社群（com-Orkut）、網頁（web-Google）、討論頁（wiki-Talk）、道路（roadNet-CA）。
每張圖把 auto 可能做的三種選擇都明確跑一次（不抽樣、有向抽樣、雙向抽樣），再看 auto 選的是不是最快的。配置分兩輪、第二輪順序反過來，各 9 次，取 18 次的中位數；兩輪的比值差在 2.5% 以內。全部 verified=1（`results/cpu_newg.csv`、`results/graph_stats_e9.csv`）。

| 圖 | 平均度數 | 偏斜度 | 不抽樣 ms | 有向 ms | 雙向 ms | auto 選 | 最快 | 選的 ÷ 最快 |
|---|---:|---:|---:|---:|---:|---|---|---:|
| roadNet-CA | 2.81 | 4.3 | 5.82 | 7.04 | 6.90 | 不抽樣 | 不抽樣 | 1.00 |
| rajat31 | 3.33 | 376 | 11.96 | 14.45 | 13.15 | 不抽樣 | 不抽樣 | 1.00 |
| wiki-Talk | 3.89 | 25714 | 2.87 | 3.66 | 3.40 | 不抽樣 | 不抽樣 | 1.00 |
| cage15 | 18.24 | 2.5 | 22.26 | 23.58 | 23.11 | 有向 | **不抽樣** | 1.06 |
| rgg_n_2_23_s0 | 15.14 | 2.6 | 54.89 | 34.61 | 36.32 | 有向 | 有向 | 1.00 |
| audikw_1 | 81.28 | 4.2 | 11.68 | 16.98 | 16.82 | 有向 | **不抽樣** | **1.45** |
| coPapersCiteseer | 73.88 | 16.1 | 4.45 | 2.01 | 2.02 | 雙向 | 有向（差 0.6%） | 1.01 |
| coAuthorsDBLP | 6.54 | 51.4 | 0.81 | 0.80 | 0.71 | 雙向 | 雙向 | 1.00 |
| hollywood-2009 | 98.91 | 116 | 15.84 | 6.34 | 6.09 | 雙向 | 雙向 | 1.00 |
| com-Orkut | 76.28 | 437 | 37.88 | 17.66 | 17.97 | 雙向 | 有向（差 1.8%） | 1.02 |
| web-Google | 9.43 | 672 | 4.46 | 4.88 | 4.25 | 雙向 | 雙向 | 1.00 |

- **方向規則（偏斜度 ≥ 16 雙向）成立。** 平均度數 ≥ 4 的 8 張圖中，方向選錯最多只慢 2.1%（cage15；com-Orkut 1.8%、coPapersCiteseer 0.6%，都在兩輪的波動範圍內）。
  差距明顯（> 4%）的 4 張全部選對：雙向快 12.7%（coAuthorsDBLP，偏斜度 51）、14.9%（web-Google）、4.0%（hollywood），有向快 4.9%（rgg，偏斜度 2.6）。
  連同設計時的 18 張，門檻放在 4.3–51 之間都得到相同結論，16 在這個範圍內；偏斜度剛好 16.1 的 coPapersCiteseer 兩個方向一樣快，表示門檻附近選哪邊都沒差。
- **「平均度數 ≥ 4 才抽樣」在 FEM 類矩陣上失準。** 度數小於 4 的 3 張都正確選了不抽樣（包括偏斜度 25714 的 wiki-Talk：抽樣反而慢 18%）。
  但 audikw_1（平均度數 81）抽樣後最大元件只涵蓋 0.47% 的點（Afforest 的估計也是 0.47%），什麼都跳不過，只多了抽樣的 3.5 ms，整體慢 45%；cage15 只涵蓋 61%，慢 6%。
  設計時的 18 張圖中，凡是抽樣有利的，最大元件都涵蓋 74–100%。平均度數只是「抽樣能不能形成巨大元件」的間接指標；FEM 矩陣度數高，但每個點的前兩個鄰居只連到附近的點，形成很多小塊。
- **另一個沒預料到的結果：排程。** 最終版在 11 張圖上的幾何平均是原版的 **1.35×**（範圍 0.34–3.63×），Afforest 1.33×；但有 4 張比原版慢：rajat31 0.34×、audikw_1 0.75×、cage15 0.80×、roadNet-CA 0.86×。
  控制實驗（`results/logs/e9_schedule_diagnosis.csv`，不抽樣、只換排程）：

  | ms | 原版 | ours guided | ours dynamic,1024 | ours guided + init-first |
  |---|---:|---:|---:|---:|
  | rajat31 | 4.10 | 3.92 | 11.89 | 3.74 |
  | roadNet-CA | 4.45 | 4.29 | 5.65 | 4.05 |
  | cage15 | 18.98 | 18.10 | 22.20 | 18.10 |
  | rgg_n_2_23_s0 | 41.85 | 39.61 | 54.36 | 39.73 |
  | audikw_1 | 10.89 | 13.84 | 11.70 | 10.86 |

  原因主要是 dynamic,1024：同樣不抽樣，換回 guided 後 rajat31 從 11.9 ms 降到 3.9 ms，也比原版快。
  設計時 dynamic 勝過 guided 主要靠格網（2d 1.86×、grid-4k 2.6×）和 LiveJournal（1.54×）；在這幾張頂點編號局部性很好的電路、幾何、FEM 圖上，guided 讓每個 thread 處理一長段連續的點反而較好。原因（例如 cache 局部性或 CAS 競爭）我們沒有再用計數器確認。
- **結論**：方向門檻可以從「限制」改成「已在 11 張新圖上驗證」；但 auto 的另外兩個選擇（是否抽樣、排程）是用設計集選出來的，在新類型的圖上會失準。
  可能的改法：先用很少的點試抽樣，估計最大元件的大小，再決定要不要抽樣；排程依編號局部性選 guided 或 dynamic。這兩個改法若要用，需要再找另一組新圖驗證，否則又是用驗證集調參數。

### 6.10 GPU 對照（RTX 5090，GPU 組員；詳見 `docs/GPU_NOTES.md`、`results/gpu_*.csv`，圖表 `figures/gpu_*.png`）

計時規則與 CPU 相同（kernel 只算 init+compute+flatten；H2D／D2H 另計），所有結果 verified=1。
CPU 最快 = 原版／ours 最終版（`--init-first`）／Afforest 中最快者（8 threads，E8 的數字，`results/cpu_init1.csv`；2d 上 SV 0.86 ms 比這三者都快，依定義不列入）。
\* r4-2e23、rmat22 用 ECL 網站的版本，CPU 數字是 auto v2 在這兩張圖上的重跑（`results/cpu_algos.csv` 的 `*-ecl`），E8 沒有重測。
GPU 端到端 = pinned H2D + 最佳 kernel + D2H，比值用未四捨五入的時間計算（取自 `results/gpu_summary.md`，與 `docs/GPU_NOTES.md` 一致）。
最後一欄「只傳一半的邊 (a)」來自另一個 job（`results/gpu_half.csv`，完整與一半在同一個 job 內量），其中的完整 CSR 端到端與本表差異 < 1%（2d 約 5%）。

| 圖 | CPU 最快 ms | CPU G 邊/s | GPU 原版 ms | GPU 優化 ms | H2D pinned ms | GPU 端到端 ms | 端到端 GPU 加速 | 只傳一半的邊 (a) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| USA-road | 70.0 | 0.82 | 2.135 | 2.135 | 11.5 | 17.0 | 4.11× | 5.50× |
| europe_osm | 105.1 | 1.03 | 4.880 | 3.702 | 22.4 | 33.3 | 3.15× | 4.04× |
| cit-Patents | 17.7 | 1.86 | 1.190 | 0.385 | 5.2 | 6.3 | 2.84× | 4.07× |
| delaunay_n24 | 47.9 | 2.10 | 2.467 | 1.191 | 16.6 | 20.1 | 2.38× | 3.53× |
| r4-2e23（ECL 版）* | 25.3 | 2.65 | 1.265 | 0.595 | 10.6 | 12.5 | 2.02× | 3.17× |
| rmat22（ECL 版）* | 23.4 | 2.81 | 1.427 | 0.379 | 9.9 | 10.9 | 2.15× | 3.38× |
| 2d-2e20 | 1.05 | 3.99 | 0.289 | 0.206 | 0.75 | 1.2 | 0.89× | 1.25× |
| LiveJournal | 17.0 | 5.03 | 1.631 | 0.293 | 12.8 | 13.8 | 1.24× | 2.01× |
| in-2004 | 3.9 | 6.90 | 0.402 | 0.244 | 4.0 | 4.5 | 0.87× | 1.52× |
| uk-2002 | 73.1 | 7.16 | 8.528 | 2.219 | 76.3 | 81.2 | 0.90× | 1.51× |
| as-skitter | 3.1 | 7.16 | 0.386 | 0.086 | 3.4 | 3.8 | 0.82× | 1.36× |
| kron_g500-21 | 9.9 | 18.37 | 2.210 | 0.586 | 25.9 | 26.8 | 0.37× | 0.66× |

- **kernel**：GPU 優化版比 CPU 最快者快 16–62 倍（2d 小圖 5 倍）。
- **抽樣在 GPU 上同樣有效**（同一套 k=2、1024 樣本、gflag 快照）：power-law／web 圖 3.1–5.6×、delaunay／r4 約 2×、道路圖 1.0×；雙向抽樣在 uk-2002、cit-Patents 較好，與 CPU 觀察一致。
- **抽樣方向的最佳門檻 CPU 與 GPU 不同**（GPU 組員的觀察，見 `docs/GPU_NOTES.md` §1）：把 v2 規則（偏斜度 ≥ 16 → 雙向）套到 GPU 上，web 圖與 cit-Patents 選對了，但 LiveJournal、rmat22、kron 會選雙向，在 GPU 上比有向慢 24%／10%／6%（CPU 上這三張雙向較快）。推測雙向多出的 hook／atomic 在 GPU 上較貴，尚未驗證。也就是說，依結構選擇的規則需要依硬體各自校準。
- **門檻（thread／warp／block 分級）**：無抽樣時 T_LOW=32–64 讓 power-law 圖快 12–22%，拿掉 block 層讓 kron 慢 2.4×；但與抽樣不疊加（±5%），因為 hub 都在最大元件內已被跳過。
- **傳輸是瓶頸**：H2D＋D2H 佔 GPU 總時間 86–97%。pinned H2D ≈ 28 GB/s ≈ 7 G 條邊/s（int32 CSR）→ **CPU 吞吐量低於約 7 G 邊/s 時搬到 GPU 才划算**：12 張圖中 GPU 端到端贏 7 張、CPU 贏 5 張。例外是 2d（太小，固定開銷）與 in-2004（6.90，就在分界線上）。
  加入 init-first 之前（auto v2）勝負相同，只是 GPU 的比值較大（road 4.4×、cit-Patents 3.2×、kron 0.42×）。
- **只傳一半的邊（lower-triangle CSR，`figures/gpu_half.png`，`docs/GPU_NOTES.md` §4）**：ECL-CC 只用到比自己小的鄰居，而鄰接表排序過，所以只傳每個串列的前綴（剛好 50% 的邊），kernel 不改、結果相同（全部 verified=1）。
  - H2D 降到 51–66%（`nindex` 不變，平均度數低的道路圖省得少），端到端少 22–44%；事前估計與實測一致（road H2D 估 7.4、測 7.48 ms；uk-2002 估 1.4×、測 1.51×）。
  - **(a) 圖事先就以這種格式存放**：GPU 端到端 **11 勝 1 敗**，只剩 kron 輸（0.66×）；分界線從約 7 提高到 13–14 G 條邊/s（以完整邊數計）。
  - **(b) 每次執行才在主機端轉換**：轉換 8.5–401 ms（GPU job 只給 2 個 CPU）是省下傳輸時間（0.3–37 ms）的 10 倍以上，12 張全輸（0.09–0.35×）；就算用 8 threads 理想加速也一樣。所以一半格式必須離線轉好。
  - 只有一半的邊時抽樣幾乎失效（kron kernel 0.57 → 1.63 ms）：最大元件裡的點仍要讀自己的串列與鄰居的 gflag；但 kernel 只佔端到端幾個百分點。
- **分界線的樣本外驗證（11 張 E9 新圖，`figures/gpu_newg.png`，`docs/GPU_NOTES.md` §5）**：先用 E9 量到的 CPU 最快時間，依上面的分界線寫下每張圖誰會贏並 commit，再跑 GPU（275 次執行全部 verified=1）。
  - 預測命中：完整 CSR **9/11**，half-CSR 事先存好 **11/11**。沒中的兩張都是預測 GPU 勝：rajat31 實際 0.87×（CPU 3.90 G 邊/s），rgg_n_2_23_s0 剛好平手（1.00×）。
  - 原因：7 G 邊/s 只算了邊陣列的傳輸，是 GPU 端到端吞吐量的**上限**。度數低的圖還要傳與點數成正比的 `nindex`、傳回 label（rajat31 平均度數 3.3，約多 1.6 ms），kernel 也佔 9–16%。23 張圖實測的 GPU 端到端吞吐量是 3.2–6.8 G 邊/s。
  - 修正後的準則：**CPU 吞吐量 < 約 3.4 G 邊/s 時 GPU 一定贏、> 約 7 時 CPU 一定贏**（23 張圖全部符合），中間要看平均度數與 kernel 佔比（rajat31、rgg、cage15、audikw_1、2d、in-2004、LiveJournal 落在這一段）。
  - GPU 上的抽樣方向：CPU 的偏斜度規則在 8 張會抽樣的圖上選對 6 張，選錯的只差 6–9%；度數 < 4 的圖在 GPU 上抽樣仍快 1.16–1.65×，CPU 的「度數 < 4 不抽樣」不適用於 GPU。但 kernel 只佔端到端 1–22%，方向不影響 GPU 與 CPU 誰勝。
- **Zero-copy：kernel 直接透過 PCIe 讀主機上的邊（`figures/gpu_zc.png`，`docs/GPU_NOTES.md` §6）**：`nlist` 放在 mapped pinned memory，不先複製（`ecl_cc_bench -Z`）；每次計時前清掉 96 MB 的 L2。23 張圖 × 11 個版本 × 5 次，1265 筆全部 verified=1。
  - 不抽樣時 23 張全都比 pinned 慢：等效頻寬 2.2–17.7 GB/s（pinned 複製約 28 GB/s），road-USA、europe_osm、r4、delaunay 只有 2.2–2.8 GB/s（其次是 cit-Patents 4.1）。
  - **加上抽樣，高度數、偏斜的圖大勝**：抽樣後 giant component 的點不讀自己的串列，那些邊根本不過 PCIe。端到端 kron 27.4 → 6.6 ms（4.2×）、hollywood 3.4×、com-Orkut 2.5×、coPapersCiteseer 2.3×。kron、hollywood、com-Orkut **從 CPU 勝翻成 GPU 勝**（1.51×、1.26×、1.15×）。
  - 只用完整 CSR、pinned 與 zero-copy 取較快者：GPU 17 勝 6 敗（23 張）；再加上事先存好的 half CSR：22 勝 1 敗（只剩 coPapersCiteseer 0.91×）。
  - 不適用的情況：度數高但不偏斜的 audikw_1（抽樣沒效果，慢 49%）、低度數的圖（多半慢 1.4–2.6×，wiki-Talk 例外只慢 4%）、連 `nindex` 都 zero-copy（隨機讀取，kron 51.9 ms）、zero-copy＋half（half 的抽樣略不過 giant 點）。
  - 這和 CPU 端的抽樣是同一個道理：抽樣在 CPU 上省的是記憶體讀取，在 GPU 上省的是 PCIe 傳輸。**傳輸方式要看圖的結構選**：低度數、大直徑的圖整塊複製；高度數、偏斜的圖用 zero-copy＋抽樣。
- rmat22、r4-2e23：GPU 端使用 ECL 網站的版本（md5 見 `results/graphs_manifest.csv`），與 CPU 其他實驗自行產生的版本不同（ECL rmat22：65,660,814 邊、428,640 個元件；ECL r4-2e23：67,108,846 邊、連通）。

## 7. 結論

1. **圖的結構決定演算法的選擇。** 直徑大（道路、格網、長路徑）時迭代式的 LP / SV 慢上百倍，只能用 union-find 類；度數高且有巨大元件時，抽樣能跳過 74–100% 的點；度數分布偏斜時，抽樣要兩個方向都抽。
2. **大小核 CPU 上，最大的負載不平衡來自演算法本身。** ECL-CC 只處理 v > u 的邊，工作量隨 ID 遞增，static 下最慢／最快 thread 差 5.8–99 倍；依時脈加權（hetero）只能消除大小核造成的鋸齒（小核／大核 1.42–1.54 → 1.03–1.11）。不需要硬體資訊的 dynamic,1024 最穩；加入 4 顆小核可再快 1.5–1.8 倍，與依單核速度估算的 1.7 倍相當。
3. **我們的 ECL-CC**（skip init edge + dynamic,1024 + 抽樣 + 依平均度數決定是否抽樣、依偏斜度決定方向）在 18 張圖上幾何平均 1.63–1.66×（兩批獨立實驗），高於 Afforest 的 1.37×。
   再加上由計數器分析找到的 init-first，**最終版幾何平均 1.73×、18 張圖全部至少快 1.15 倍、13 張最快**（同一批 Afforest 1.35×）。
   在 11 張設計時沒用過的圖上（E9）是 1.35×（Afforest 1.33×），其中 4 張比原版慢：設計集上的數字有部分來自針對這 18 張圖做的選擇。
4. **硬體計數器告訴我們「為什麼」**：大頁面讓 page walk 幾乎消失卻只快 0–11%（TLB 不是瓶頸）；Afforest 在網頁圖快是因為指令少 40–50%；BFS 重排讓 cache miss 變少；hub 排前面讓原版變慢是 guided 排程的問題，換成 dynamic 反而變快。
5. **限制**：web 圖（uk-2002、in-2004）、LiveJournal 與 as-skitter 上 Afforest 仍較快；偏斜度門檻已在 11 張新圖上驗證（方向選錯最多慢 2.1%），但「平均度數 ≥ 4 才抽樣」在 FEM 矩陣上失準（audikw_1 慢 45%），dynamic,1024 在電路／幾何／FEM 圖上比 guided 慢（rajat31 3 倍）；頂點編號可讓結果差近 3 倍；只測一種 CPU。
6. **GPU**：kernel 快 16–62 倍，但傳輸佔 86–97%；只有 CPU 處理得慢的圖（道路、引用、三角網格、隨機圖）端到端值得搬到 GPU（2.0–4.1×），kron 等 CPU 本來就快的 power-law 圖 CPU 較快（0.37×）。只傳一半的邊、且圖事先存成這種格式時，GPU 贏 11 張（只剩 kron 輸）；每次執行才轉換則全輸。在 11 張新圖上事先寫下的預測，完整 CSR 對 9 張、half-CSR 對 11 張；7 G 邊/s 其實是上限，修正為「< 3.4 GPU 一定贏、> 7 CPU 一定贏」。Zero-copy＋抽樣讓 giant component 的邊不必過 PCIe，kron、hollywood、com-Orkut 從 CPU 勝翻成 GPU 勝；pinned 與 zero-copy 依圖的結構選擇時，GPU 在 23 張圖中勝 17 張（加上事先存好的 half CSR 是 22 張）。
7. **未來工作**：用少量點試抽樣、估計最大元件大小後再決定是否抽樣；依頂點編號的局部性選擇排程（兩者都要用另一組新圖驗證）；減少 ours 在網頁圖上的指令數（例如讓 init 與抽樣合併成一次掃描）；GPU 上進一步壓縮資料（例如 delta 編碼）或讓傳輸與計算重疊，並依圖的度數與偏斜度自動選擇 pinned 或 zero-copy；在其他大小核 CPU（例如 Intel P／E core）上驗證排程結論。
