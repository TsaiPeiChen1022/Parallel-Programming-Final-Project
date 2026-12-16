# 圖結構與大小核 CPU 上的平行 Connected Components（報告稿／講稿素材）

> 數據來源：`results/*.csv`（彙整見 `results/summary.md`），圖表在 `figures/`。
> 所有時間：1 次 warm-up + 5 次量測取 median，只計演算法本身；每次結果都和 serial union-find 逐點比對。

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
5. **Auto**：取樣只有在「取樣邊以外還有很多邊」時划算 → 平均度數 ≥ 4 才開取樣與 edge-balancing。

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

## 6. 結果與討論

所有數字為 1 次 warm-up 後 5 次的中位數（8 threads = 4 大核 + 4 小核，`OMP_PROC_BIND=close`，大核在前），每次結果都與 serial union-find 逐點比對。完整表格見 `results/summary.md`，原始資料見 `results/cpu_*.csv`。唯一未通過驗證的紀錄是 label propagation 在 europe_osm、path-16m 超過 60 秒上限而中止。

### 6.1 RQ1：圖結構決定哪個演算法快（E1，`figures/e1_*.png`）

| 圖 | 原版 ECL-CC | ours | Afforest | SV | LP |
|---|---:|---:|---:|---:|---:|
| USA-road | 80.5 | 82.4 | 76.5 | 247.9 | 27,101 |
| europe_osm | 123.6 | 110.0 | 143.4 | 382.4 | >60,000 |
| kron_g500-21 | 34.5 | 12.6 | 15.3 | 98.5 | 51.8 |
| LiveJournal | 34.2 | 17.8 | 17.0 | 67.5 | 51.6 |
| uk-2002 | 101.7 | 90.6 | 72.3 | 402.7 | 324.4 |
| cit-Patents | 24.7 | 27.6 | 29.6 | 95.9 | 83.5 |
| path-16m | 92.4 | 84.3 | 163.4 | 693.9 | >60,000 |

（單位 ms，節錄；18 張圖完整表見 summary.md。）

- **直徑決定迭代式演算法能不能用。** LP / SV 每輪掃過所有邊，輪數與直徑成正比：road-USA（直徑 ≥ 8,263）LP 27.1 s，是原版 ECL-CC 的 336 倍；europe、path 超過 60 s。只有直徑 ≤ 30 的 as-skitter（1.04×）、coPapersDBLP（1.01×）LP 與原版持平。
- **Union-find 家族與直徑無關。** ECL-CC 與 Afforest 在 18 張圖上都落在原版的 0.57–2.87 倍之間。
- **最快的演算法**：ours 10 張、Afforest 6 張（road-USA、delaunay、LiveJournal、in-2004、uk-2002、as-skitter）、SV 1 張（2d-2e20，只有 0.9 ms）、原版 1 張（cit-Patents）。幾何平均加速：ours 1.54×、Afforest 1.34×。
- **抽樣的適用範圍**：有巨大元件且度數高的圖抽樣最有效（kron 2.74×、coPapersDBLP 2.87×、amazon 2.38×）；平均度 ≈ 2 的圖前 2 條邊幾乎就是全部的邊，抽樣等於多做一遍：Afforest 在 path 0.57×、er-sparse 0.67×、europe 0.86×。
- **ours 輸的圖**：cit-Patents 0.89×（有向抽樣後只有 71.8% 的點進入最大元件，雙向抽樣可到 98.2%、1.26×）、road-USA 0.98×（auto 關閉抽樣，與原版持平）。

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

- road-USA 原版 ECL-CC：1 大核 421 ms → 4 大核 131 ms（3.2×）→ 加入 4 小核 85 ms（4.95×）。1 顆小核 583 ms，比大核慢 1.38×。
- 單一小核比大核慢 1.21–1.53 倍（中位數 1.39，時脈比 1.45）。
- **加入小核有用**：從 4 大核到 4 大 + 4 小，原版再快 1.39–1.69 倍；若小核速度 = 大核 ÷ 1.39，理論上限 (4 + 4/1.39)/4 ≈ 1.72。
- 小圖（2d-2e20，1M 點，2.7 ms）原版 8 threads 只到 1.4×，ours（dynamic）到 3.2×：原版 guided 的大 chunk 在小圖上切得太粗。
- ours 在 kron 8 threads 相對原版 1 thread 達 14.9×、r4-2e23 9.6×（抽樣讓總工作量下降，所以超過 thread 數）。

### 6.4 RQ3：消融實驗（E4，`figures/e4_ablation.png`）

18 張圖幾何平均，相對原版 ECL-CC：

| 設定 | geomean |
|---|---:|
| 重寫版（guided，不跳過 init 邊；應與原版相同） | 1.019 |
| + skip init edge | 1.083 |
| + dynamic,1024 | 1.301 |
| + edge-balanced | 1.235 |
| + sampling (k=2) | 1.487 |
| + edge-balanced + sampling | 1.441 |
| + edge-balanced + 雙向 sampling | 1.488 |
| + edge-balanced + sampling + compress-init | 1.382 |
| **auto（ours）** | **1.606** |
| Afforest | 1.396 |

- 最大的兩步是 dynamic 排程（1.08 → 1.30）與抽樣（→ 1.49）。
- 抽樣兩極化：kron 2.96×、coPapersDBLP 3.28×、amazon 2.60×，但 europe 0.60×、road 0.80×、path 0.86×。**auto 規則（平均度 ≥ 4 才抽樣）** 讓兩邊都拿到較好的那一個，因此高於任何固定設定。
- 抽樣後被跳過的點比例：LiveJournal、as-skitter、europe 等 ≈ 99.9%；kron 62%、rmat 38%（rmat 有 52% 孤立點）、cit-Patents 72%。
- **負面結果**：edge-balanced（1.235 < dynamic 的 1.301）——dynamic,1024 已經夠平衡，多建 task 反而是開銷；compress-init（1.382 < 1.441）——多掃一遍的成本大於縮短路徑的好處。
- **雙向抽樣**在 power-law / web 圖全面較好（kron 3.39 vs 2.96、uk-2002 1.34 vs 1.15、cit-Patents 1.26 vs 0.91），在格網與三角網格較差（2d 1.52 vs 1.68、delaunay 1.10 vs 1.25）。依度數分布（例如 max/avg degree）選擇方向是下一步。
- 這批與 E1 為獨立執行：原版 ECL-CC 時間兩批相差 −2% 至 +19%（guided 排程較不穩定），ours 在 ±6% 內；所以 E1 的 geomean 是 1.54×、這裡是 1.61×。

### 6.5 頂點編號（E5，`figures/e5_reorder.png`）

8 張圖 × 4 種編號（原始 / BFS / 度數由大到小 / 隨機）：

- **隨機編號**讓格網與道路圖慢 2–5 倍（Afforest europe 4.9×、ours 2d 4.0×），power-law 圖幾乎不變（rmat、kron 的編號原本就是亂的）→ 道路圖快是因為原始編號的局部性。
- **BFS 編號**對道路圖幫助最大：road-USA 原版 85 → 42 ms、Afforest 79 → 35 ms、ours 81 → 51 ms。
- **hub 排前面（度數排序、從最大度數點開始的 BFS）對不同演算法效果相反**：原版 ECL-CC 在 kron 由 34 ms 變成 94–107 ms（慢 2.8–3.2×）、rmat 慢 1.7–2.1×、in-2004 慢 2.4×；ours 快 1.8–2.9 倍、Afforest 快 2.9–3.7 倍（ours kron 13 → 6–7 ms、rmat 21 → 7–8 ms；Afforest rmat 20.6 → 5.5 ms）。
  推測：hub 的鄰接表很長，排在最前面時 guided 的第一個大 chunk 把它們整批給同一個 thread；而抽樣的前 2 條邊剛好都連到 hub，一下子就把大多數點連進最大元件。
- 結論：比較演算法時頂點編號本身就能造成 3 倍差異，論文數據需要註明編號。

### 6.6 參數（E6）

- **heavy 門檻**（edge-balanced 拆高度數點）：門檻 ≥ 4096 時各圖都在最佳值 4% 內；門檻太小（64）會慢到 2.05×（uk-2002）、1.71×（in-2004）：task 太多。預設 4096。
- **抽樣輪數 k**：ours k = 2 在 12 張圖中大多最佳或接近；k = 1 時跳過 init 邊後實際沒有抽到新邊，kron 57.9 ms vs 12.1 ms。cit-Patents k = 3–4 較好（22 ms vs 28 ms）。Afforest r = 2 最佳（as-skitter、2d 例外 r = 1）。
- **hetero 權重**（E3b）：最佳大小核權重 1.2–2.0，多數在 1.4–1.6，與時脈比 1.45 一致；但即使最佳權重，power-law 圖仍比 dynamic 慢。

### 6.7 GPU 對照（RTX 5090，GPU 組員；詳見 `docs/GPU_NOTES.md`、`results/gpu_*.csv`）

計時規則與 CPU 相同（kernel 只算 init+compute+flatten；H2D／D2H 另計），所有結果 verified=1。CPU 最快 = 原版／ours／Afforest 中最快者（8 threads）。

| 圖 | CPU 最快 ms | CPU G 邊/s | GPU 原版 ms | GPU 優化 ms | H2D pinned ms | 端到端 GPU 加速 |
|---|---:|---:|---:|---:|---:|---:|
| USA-road | 76.5 | 0.75 | 2.135 | 2.135 | 11.5 | 4.5× |
| europe_osm | 110.0 | 0.98 | 4.880 | 3.702 | 22.4 | 3.3× |
| cit-Patents | 24.7 | 1.34 | 1.190 | 0.385 | 5.2 | 4.0× |
| delaunay_n24 | 49.8 | 2.02 | 2.467 | 1.191 | 16.6 | 2.5× |
| rmat22（ECL 版）| 24.2 | 2.71 | 1.427 | 0.379 | 9.9 | 2.2× |
| r4-2e23（ECL 版）| 23.8 | 2.82 | 1.265 | 0.595 | 10.6 | 1.9× |
| 2d-2e20 | 1.1 | 3.81 | 0.289 | 0.206 | 0.75 | 0.93× |
| LiveJournal | 17.0 | 5.04 | 1.631 | 0.293 | 12.8 | 1.2× |
| in-2004 | 3.9 | 6.97 | 0.402 | 0.244 | 4.0 | 0.86× |
| uk-2002 | 72.3 | 7.24 | 8.528 | 2.219 | 76.3 | 0.89× |
| as-skitter | 3.0 | 7.40 | 0.386 | 0.086 | 3.4 | 0.79× |
| kron_g500-21 | 12.6 | 14.45 | 2.210 | 0.586 | 25.9 | 0.47× |

- **kernel**：GPU 優化版比 CPU ours 快 21–72 倍（2d 小圖 5 倍）；若改和 CPU 三者中最快者比，為 5–64 倍（`docs/GPU_NOTES.md` 採此基準，例如 r4-2e23 對 ours 53 倍、對 Afforest 40 倍）。
- **抽樣在 GPU 上同樣有效**（同一套 k=2、1024 樣本、gflag 快照）：power-law／web 圖 3.1–5.6×、delaunay／r4 約 2×、道路圖 1.0×；雙向抽樣在 uk-2002、cit-Patents 較好，與 CPU 觀察一致。
- **門檻（thread／warp／block 分級）**：無抽樣時 T_LOW=32–64 讓 power-law 圖快 12–22%，拿掉 block 層讓 kron 慢 2.4×；但與抽樣不疊加（±5%），因為 hub 都在最大元件內已被跳過。
- **傳輸是瓶頸**：H2D＋D2H 佔 GPU 總時間 86–97%。pinned H2D ≈ 28 GB/s ≈ 7 G 條邊/s（int32 CSR）→ **CPU 吞吐量低於約 7 G 邊/s 時搬到 GPU 才划算**；2d 太小（固定開銷）為例外，in-2004（6.97）在分界線上。
- rmat22、r4-2e23：GPU 端使用 ECL 網站的版本（md5 見 `results/graphs_manifest.csv`），與 CPU 其他實驗自行產生的版本不同（ECL rmat22：65,660,814 邊、428,640 個元件；ECL r4-2e23：67,108,846 邊、連通）。上表這兩列的 CPU 數字是在 ECL 版本上補測的（`results/cpu_algos.csv` 的 `rmat22-ecl`、`r4-2e23-ecl`）：rmat22 原版 32.7 / ours 24.2 / Afforest 26.1 ms；r4-2e23 原版 59.0 / ours 31.6 / Afforest 23.8 ms。

## 7. 結論

1. **圖的結構決定演算法的選擇。** 直徑大（道路、格網、長路徑）時迭代式的 LP / SV 慢上百倍，只能用 union-find 類；度數高且有巨大元件時，抽樣能跳過 60–100% 的點。
2. **大小核 CPU 上，最大的負載不平衡來自演算法本身。** ECL-CC 只處理 v > u 的邊，工作量隨 ID 遞增，static 下最慢／最快 thread 差 5.8–99 倍；依時脈加權（hetero）只能消除大小核造成的鋸齒（小核／大核 1.42–1.54 → 1.03–1.11）。不需要硬體資訊的 dynamic,1024 最穩；加入 4 顆小核可再快 1.4–1.7 倍，接近理論上限。
3. **我們的 ECL-CC**（skip init edge + dynamic,1024 + 有向抽樣 + 依平均度數開關）在 18 張圖上幾何平均 1.54–1.61×（兩批獨立實驗），高於 Afforest 的 1.34–1.40×，18 張圖中 10 張最快。
4. **限制**：cit-Patents 仍慢 11%；web 圖（uk-2002、in-2004）與 as-skitter 上 Afforest 較快；頂點編號可讓結果差 3 倍；只測一種 CPU。
5. **GPU**：kernel 快 20–70 倍，但傳輸佔 86–97%；只有 CPU 處理得慢的圖（道路、引用、三角網格）端到端值得搬到 GPU（2.5–4.5×），kron 等 power-law 圖 CPU 較快。
6. **未來工作**：依度數分布自動選擇有向／雙向抽樣；GPU 上的資料壓縮或 overlap 傳輸以降低搬資料成本。
