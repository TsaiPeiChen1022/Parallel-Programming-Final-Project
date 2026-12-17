# GPU side notes (RTX 5090)

## Environment

| item | value |
|---|---|
| GPU | NVIDIA GeForce RTX 5090 (GB202, sm_120), 170 SMs, 1536 threads/SM, 32 GB GDDR7 |
| host | gpu4 (2× AMD EPYC 9654), Slurm `srun -p nvidia --gres=gpu:nvidia:1` |
| toolchain | CUDA 13.4 (`nvcc -O3 -arch=sm_120`), driver 595.112 |
| ECL-CC | `ECL-CC_11.cu` kernels unchanged; `ThreadsPerBlock` and the 16/352 degree thresholds exposed as macros |

Note: the original `__launch_bounds__(256, 2048/256)` asks for 2048 threads/SM; sm_120 has 1536, so ptxas ignores the min-blocks hint (warning only). Grid = SMs × 1536 / 256 = 1020 blocks, same formula as the original.

## Methodology (COLLAB_GPU.md §3)

- Timed region: `init → compute1 → compute2 → compute3 → flatten` (sampled variant: `init → sample_edges → flatten → find_giant → mark_giant → compute1..3 → flatten`), with `cudaEventRecord` on the default stream, the same way as the original.
- Excluded: file read, allocation, verification. H2D (nindex + nlist) and D2H (labels) are timed separately for every run, giving `transfer_s = h2d + d2h`; the split goes into `note` (`h2d=…;d2h=…`).
- 1 warm-up + 5 timed runs. Before every run the label array is filled with 0xFF (`cudaMemset`), so no run can inherit the previous result.
- Correctness: every run is compared vertex by vertex with a serial union-find reference whose labels are normalised to the smallest vertex ID in each component (the form ECL-CC outputs directly); `ncc` must match too. All runs in all CSVs have `verified=1`.
- Graphs: 2d-2e20 / r4-2e23 / rmat22 come from the ECL site; the other 9 graphs are converted from SuiteSparse `.mtx` (symmetrise, drop self-loops, sort, dedupe; `gpu/mtx2egr.cpp`). The converter's output for amazon0601 is byte-identical to the ECL `.egr`, and every edge count matches the CPU side.

## Sampled variant (aligned with CPU side, k = 2)

- `sample2-dir`: after init, each v hooks positions `[1,k)` of its adjacency where `u < v` (position 0 is covered by init).
- `sample2-both`: each v hooks positions `[0,k)` in both directions.
- Then flatten, take 1024 vertices with the same xorshift64 sequence as the CPU side (seed 88172645463325252), and let one 1024-thread block find the most frequent root `c` (ties → smaller ID). `mark_giant` writes a byte snapshot `gflag[v] = (root(v) == c)`.
- Main phase: skip v with `gflag[v]`; for the rest, process edge (v,u) when `(u < v && pos ≥ k) || gflag[u]`. The thread/warp/block split by degree is unchanged.
- The 1024 sample indices are a constant table built and uploaded before timing (4 KB).

## 結果（全部 12 張圖、所有版本、所有 5 次量測皆 verified=1；完整表格見 `results/gpu_summary.md`）

圖表（`gpu/plot_gpu.py`）：§1 → `figures/gpu_kernel.png`、§2 → `figures/gpu_thresholds.png`、§3 → `figures/gpu_time_breakdown.png`（pinned H2D + 最佳 kernel + D2H 的比例，與 `gpu_summary.md` 的端到端定義相同；這個定義下傳輸佔 83–98%，下表的 86–97% 是 pageable 傳輸相對原版 kernel）、§4 → `figures/gpu_half.png`（完整 vs 一半的 E2E 拆解，與相對 CPU 的加速比 (a)／(b)）。

CSV：`results/gpu_smallgraphs.csv`（6 張小圖的正確性檢查，baseline／sample2-dir／sample2-both 共 18 組全部通過）、`results/gpu_baseline.csv`、`gpu_sample.csv`（sample2-dir / sample2-both）、`gpu_transfer.csv`（pinned host memory）、`gpu_thresh.csv`（13 組門檻／block size）、`gpu_opt.csv`（門檻＋sampling 組合）、`gpu_half.csv`（只傳一半邊的 lower CSR，§4）。
同一個表內的數字都來自同一個 Slurm job（同一張 GPU）；不同 job 之間觀察到約 ±10% 的系統性差異，所以 speedup 只在同一 job 內比較。

### 1. Baseline 與 sampling（median ms，kernel only）

| graph | ncc | GPU ECL-CC | sample2-dir | sample2-both | 最佳 speedup | CPU 最佳 (8T, ms) | GPU 最佳 vs CPU 最佳 |
|---|---|---|---|---|---|---|---|
| 2d-2e20.sym | 1 | 0.289 | **0.206** | 0.251 | 1.40× | 1.05 | 5.1× |
| USA-road-d.USA | 1 | **2.135** | 2.234 | 2.182 | 1.00× | 69.99 | 32.8× |
| europe_osm | 1 | 4.880 | **3.702** | 3.997 | 1.32× | 105.06 | 28.4× |
| delaunay_n24 | 1 | 2.467 | **1.191** | **1.191** | 2.07× | 47.93 | 40.2× |
| r4-2e23.sym | 1 | 1.265 | **0.595** | 0.605 | 2.13× | 25.30 | 42.5× |
| rmat22.sym | 428640 | 1.427 | **0.379** | 0.418 | 3.77× | 23.40 | 61.7× |
| kron_g500-logn21 | 553159 | 2.210 | **0.586** | 0.619 | 3.77× | 9.91 | 16.9× |
| soc-LiveJournal1 | 1876 | 1.631 | **0.293** | 0.362 | 5.57× | 17.04 | 58.2× |
| in-2004 | 134 | 0.402 | 0.271 | **0.244** | 1.65× | 3.94 | 16.1× |
| uk-2002 | 38359 | 8.528 | 3.039 | **2.219** | 3.84× | 73.10 | 32.9× |
| cit-Patents | 3627 | 1.190 | 0.941 | **0.385** | 3.09× | 17.74 | 46.1× |
| as-skitter | 756 | 0.386 | **0.086** | 0.088 | 4.49× | 3.10 | 36.0× |

（r4-2e23 / rmat22 用的是 ECL 網站的版本（67,108,846 / 65,660,814 邊，ncc 1 / 428,640）。CPU 端另外用自己的 graphtool 產生過同名的圖（不同圖），比較表中的 CPU 數字是 CPU 端在 ECL 版本上重跑的結果（`cpu_algos.csv` 的 `rmat22-ecl`、`r4-2e23-ecl`，md5 與 GPU 端相同）。12 張圖的 ncc 兩端全部一致。CPU 數字是 CPU 端最終版（auto v2 方向規則＋`--init-first`，`results/cpu_init1.csv`，main `a679742`）的 8 執行緒 median，取 original／ours／Afforest 三者最快者；r4-2e23／rmat22 的 ECL 版本沒有在最終版重跑，這兩列沿用 auto v2 版在 ECL 圖上的數字。）

觀察：
- GPU baseline kernel 吞吐量 27 Gedges/s（road）到 82 Gedges/s（kron）。
- Sampling 在 GPU 上效果比 CPU 更明顯：power-law／社群／web 圖 3.1–5.6×，均勻度數的 delaunay／r4 約 2×。道路圖（平均度數 2.4）幾乎每條邊都在前 k=2 個位置，沒有可略過的工作，所以約 1.0×，和 CPU 的 auto 規則（avg deg < 4 不 sampling）一致。
- 雙向 sampling（both）在 uk-2002（3.04→2.22 ms）和 cit-Patents（0.94→0.39 ms，2.4×）明顯較好，和 CPU 端的發現一致（cit-Patents、web 圖）；在 LiveJournal、rmat22、kron、2d 格網則 dir 稍好。若在 GPU 上套用 CPU 端 auto v2 的方向規則（最終版沿用）（max/avg degree ≥ 16 才雙向），web 圖與 cit-Patents 會選對；LiveJournal／rmat22／kron 會選到 both，比 GPU 上最佳的 dir 慢 24% / 10% / 6%。GPU 和 CPU 上最佳的抽樣方向門檻不完全相同（推測是 GPU 上雙向抽樣多出的 hook／atomic 競爭較貴，未另外驗證）。

### 2. 三層工作分配門檻敏感度（`gpu_thresh.csv`，未 sampling）

| 變化 | 結果 |
|---|---|
| T_LOW 16→4 | 均勻低度數圖嚴重退化：delaunay 2.47→9.53 ms（3.9×）、r4 1.26→5.35 ms（4.2×）。度數 5–8 的點被丟給整個 warp，31/32 lane 閒置，worklist atomic 也大增 |
| T_LOW 16→32/64 | power-law 圖變快：cit-Patents −22%、rmat22 −19%、LiveJournal −14%、uk-2002 −12%；道路／delaunay 不受影響。預設的 16 是論文在較舊 GPU 上選的值；在 5090 上 32–64 較佳 |
| T_HIGH 64…4096 | 幾乎不敏感（±5%）|
| T_HIGH=∞（拿掉 block 層級）| 高 max degree 的圖明顯退化：kron 2.2→5.3 ms（2.4×）、as-skitter 1.65×、in-2004 1.45×、uk-2002 1.3×。block 層級對 hub 點（kron max deg 213,904）是必要的 |
| ThreadsPerBlock 128 / 512 / 1024 | 512 略好（kron −10%）；1024 讓道路圖變慢約 20%（每個 SM 只放得下 1 個 block，occupancy 降到 67%）|

**門檻調整和 sampling 不會疊加**（`gpu_opt.csv`，同一 job）：sampling 版本把 T_LOW 改成 32/64 或 block 改成 512，差異都在 ±5% 雜訊內。原因是門檻調整的收益主要來自高度數點，而這些點幾乎都落在巨大元件裡，sampling 之後整個被略過。所以最終的「GPU optimized」直接採用 sample2（dir／both 取較佳者）。

### 3. 傳輸成本：什麼情況下 GPU 才划算

| graph | H2D pageable (ms) | H2D pinned (ms) | 傳輸佔 GPU 總時間 (pageable) | GPU 端到端 (pinned H2D + 最佳 kernel + D2H) | vs CPU 最佳 |
|---|---|---|---|---|---|
| USA-road-d.USA | 33.9 | 11.5 | 95% | 17.0 ms | **4.11×** GPU 勝 |
| europe_osm | 65.9 | 22.4 | 94% | 33.3 ms | **3.15×** |
| delaunay_n24 | 48.5 | 16.6 | 95% | 20.1 ms | **2.38×** |
| r4-2e23.sym | 31.1 | 10.6 | 96% | 12.5 ms | **2.02×** |
| cit-Patents | 14.7 | 5.2 | 93% | 6.3 ms | **2.84×** |
| rmat22.sym | 28.6 | 9.9 | 95% | 10.9 ms | **2.15×** |
| soc-LiveJournal1 | 37.1 | 12.8 | 96% | 13.8 ms | **1.24×** |
| 2d-2e20.sym | 1.6 | 0.75 | 86% | 1.2 ms | 0.89× CPU 勝 |
| uk-2002 | 231.1 | 76.3 | 96% | 81.2 ms | 0.90× |
| in-2004 | 11.0 | 4.0 | 97% | 4.5 ms | 0.87× |
| as-skitter | 9.2 | 3.4 | 96% | 3.8 ms | 0.82× |
| kron_g500-logn21 | 76.4 | 25.9 | 97% | 26.8 ms | 0.37× |

- 實測 H2D：pageable 約 9.4 GB/s、pinned 約 28.4 GB/s（uk-2002 的 2.17 GB）；pinned 讓傳輸快 3 倍。
- 傳輸佔 GPU 總時間 86–97%，演算法本身只佔個位數百分比。端到端 GPU 勝 7 張、CPU 勝 5 張。road-USA 和 kron 的傳輸比例差不多（95% vs 97%），但結論相反：
  - **判斷準則**：CSR 每條邊約 4 bytes，pinned PCIe 等於「約 7 Gedges/s 的傳輸吞吐量」。CPU 版本吞吐量低於這個值（road 0.82、europe 1.03、cit-Patents 1.86、r4 2.65、rmat22 2.81 Gedges/s：大直徑或局部性差、CPU 跑得慢）時，搬到 GPU 划算；CPU 已經很快（kron 18.4、as-skitter 7.2、uk-2002 7.2 Gedges/s：sampling 讓 CPU 幾乎不用碰大部分邊）時，光是 PCIe 就比 CPU 算完還久。
  - 圖如果已經在 GPU 上（例如是 GPU pipeline 的一部分），kernel-only 比較 GPU 快 5–62×（對 CPU 最佳）。

### 4. 只傳一半的邊（lower-triangle CSR，`gpu_half.csv`）

**想法**（CPU 端提議）：原版 ECL-CC 只用到比自己小的鄰居（init 取第一個較小鄰居，compute1/2/3 只處理 v > u 的邊）。12 張圖的鄰接串列都是遞增排序、沒有自迴圈（已逐張檢查），所以「< v 的鄰居」正好是每個串列的前綴，lower CSR 剛好是 50.0% 的邊。只傳 `nindex_lo` + `nlist_lo`，kernel 完全不改，就得到相同的 label（12 張大圖與 6 張小圖全部 verified=1）。

**實作**（`ecl_cc_bench -H`）：host 端每次量測前從完整 CSR 重建 lower CSR（每點 binary search 找前綴長度 → prefix sum → 複製前綴），寫進事先配置好的 pinned buffer，這段時間另外記為 `lo_build`。thread／warp／block 三層改用 lower degree 分配（也就是實際工作量）。`half-sample2-dir` 用 CPU 端提的規則：giant 點 v 只處理非 giant 的 u；其他點處理 `pos ≥ k || gflag[u]`；抽樣取 lower list 的 `[1,k)`（和完整 CSR 是同一批邊）。雙向抽樣在 lower CSR 上無法做（沒有往上的邊）。

同一個 Slurm job 內量測（median ms；E2E = pinned H2D + 最佳 kernel + D2H；CPU 最佳同 §3）：

| graph | H2D 完整 | H2D 一半 | 比例 | 最佳 kernel 完整 | kernel 一半 | 一半＋抽樣 | E2E 完整 | E2E 一半 (a) | vs CPU：完整 → (a) | E2E 含建表 (b) | (b) vs CPU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2d-2e20 | 0.75 | 0.47 | 0.63 | 0.200 | 0.322 | 0.209 | 1.12 | 0.84 | 0.94× → **1.25×** | 9.4 | 0.11× |
| USA-road-d.USA | 11.51 | 7.48 | 0.65 | 2.121 | 1.846 | 2.411 | 17.03 | 12.73 | 4.11× → **5.50×** | 212.5 | 0.33× |
| europe_osm | 22.42 | 14.82 | 0.66 | 3.752 | 4.210 | 3.995 | 33.38 | 26.02 | 3.15× → **4.04×** | 319.4 | 0.33× |
| delaunay_n24 | 16.55 | 9.49 | 0.57 | 1.187 | 2.585 | 1.705 | 20.12 | 13.58 | 2.38× → **3.53×** | 205.3 | 0.23× |
| r4-2e23 | 10.64 | 5.94 | 0.56 | 0.600 | 0.905 | 0.833 | 12.44 | 7.97 | 2.03× → **3.17×** | 95.4 | 0.27× |
| rmat22 | 9.85 | 5.25 | 0.53 | 0.378 | 1.057 | 1.058 | 10.83 | 6.91 | 2.16× → **3.38×** | 71.2 | 0.33× |
| kron_g500-logn21 | 25.93 | 13.15 | 0.51 | 0.565 | 1.735 | 1.626 | 26.81 | 15.09 | 0.37× → 0.66× | 106.8 | 0.09× |
| soc-LiveJournal1 | 12.76 | 6.75 | 0.53 | 0.290 | 1.246 | 1.047 | 13.75 | 8.49 | 1.24× → **2.01×** | 100.0 | 0.17× |
| in-2004 | 4.04 | 2.14 | 0.53 | 0.265 | 0.241 | 0.254 | 4.51 | 2.59 | 0.87× → **1.52×** | 20.5 | 0.19× |
| uk-2002 | 76.31 | 39.49 | 0.52 | 2.202 | 6.322 | 6.209 | 81.15 | 48.34 | 0.90× → **1.51×** | 449.3 | 0.16× |
| cit-Patents | 5.20 | 2.89 | 0.56 | 0.374 | 1.058 | 0.920 | 6.11 | 4.36 | 2.90× → **4.07×** | 51.3 | 0.35× |
| as-skitter | 3.38 | 1.83 | 0.54 | 0.084 | 0.249 | 0.198 | 3.73 | 2.28 | 0.83× → **1.36×** | 26.2 | 0.12× |

（E2E 完整這一欄是本次 job 內重量的值，和 §3 的差異 < 1%；最小的 2d-2e20 約 5%，所以這張表的 2d 比值和 §3 略有不同。）

觀察：
- **H2D 降到原本的 51–66%**：`nlist` 減半，但 `nindex` 不變，所以平均度數低的圖（road 2.4、europe 2.1）省得較少。量測值和 CPU 端事前的估計吻合（road ≈ 7.4 ms → 實測 7.48；kron ≈ 13 → 13.15；uk-2002 端到端 ≈ 1.4× → 1.50×）。
- **(a) 圖已經以 half-CSR 形式存放**：端到端 GPU 從 7 勝 5 敗變成 **11 勝 1 敗**，只剩 kron 輸（0.37× → 0.66×）。每條無向邊只傳 4 bytes（原本 8），損益兩平點大約從 7 提高到 13–14 Gedges/s（以完整邊數計），kron 的 CPU 吞吐量 18.4 Gedges/s 仍在線上。uk-2002、in-2004、as-skitter、2d 從 CPU 勝翻成 GPU 勝。
- **(b) 每次從完整 CSR 現場建表**：建表時間（2 threads 8.5–401 ms）是省下的 H2D（0.3–37 ms）的 10 倍以上，GPU 在 12 張圖上全輸（0.09–0.35×）。建表是 memory-bound 的 host 掃描：單執行緒的最佳化版（單趟線性掃描，`gpu/lo_build_bench.cpp`，`results/logs/lo_build_bench.log`）也只快 1.5×（road 319 → 203 ms），就算 8 執行緒理想加速（road ≈ 25–40 ms）也還是遠大於省下的 4 ms。結論：half-CSR 必須是**事先離線轉好、直接存放的格式**，不能每次執行時才轉。
  - 註：這個叢集每個 GPU job 最多只給 2 個 CPU（`-c 8` 會被拒絕），所以 host 建表用 `-T 2`。第一次誤用 8 threads 擠在 2 個 CPU 上的紀錄保留在 `results/logs/gpu_half_run_T8on2cpus.out`，不列入 CSV。
- **kernel**：不抽樣時，half 版在多數圖上反而比完整版快（kron 2.26 → 1.74、LiveJournal 1.64 → 1.25、uk-2002 8.52 → 6.32、in-2004 0.42 → 0.24 ms），delaunay／2d 略慢。推測是三層分配改看 lower degree 後，hub 點分到 warp／block 的工作變少（未另外驗證）。
- **half + 抽樣幾乎失去抽樣的好處**：kron 0.57 → 1.63、uk-2002 2.20 → 6.21、LiveJournal 0.29 → 1.05 ms，只比不抽樣的 half 版好一點（甚至 road 更慢）。原因如 CPU 端所預期：完整 CSR 的抽樣能整個略過 giant 點的串列；lower CSR 裡 giant 點連到非 giant 點的邊只存在 giant 點自己的串列上，所以每個 giant 點都還要讀完自己的 lower list 和每個鄰居的 `gflag`。不過因為 kernel 只佔 E2E 的幾個百分點，對 E2E 影響很小，(a) 欄取兩種 half kernel 的較快者。

### 5. 樣本外驗證：11 張新圖（E9／G1）

**事前預測（在跑任何 GPU 量測之前寫下並 commit）。** §3／§4 的判斷準則是從同一批 12 張圖歸納出來的，所以用 CPU 端 E9 的 11 張新圖（`results/cpu_newg.csv`、`results/graph_stats_e9.csv`，在 cpu-experiments／main）做樣本外檢驗。準則：完整 CSR 時，CPU 吞吐量 < 約 7 Gedges/s → GPU 端到端勝；half-CSR 事先存好時，分界線約 13–14 Gedges/s。CPU 最佳 = 原版 ECL-CC／CPU 最終版／Afforest 三者最快者（8 threads，18 次 median），預測由 CPU 端依此準則填寫：

| graph | 邊數（有向） | CPU 最佳 (ms) | CPU Gedges/s | 預測：完整 CSR | 預測：half-CSR 事先存好 |
|---|---|---|---|---|---|
| roadNet-CA | 5,533,214 | 4.72 | 1.17 | GPU | GPU |
| web-Google | 8,644,102 | 3.99 | 2.17 | GPU | GPU |
| coAuthorsDBLP | 1,955,352 | 0.70 | 2.81 | GPU（圖很小，固定開銷可能讓結果翻轉，像 2d） | GPU |
| wiki-Talk | 9,319,130 | 2.97 | 3.13 | GPU | GPU |
| rajat31 | 15,627,502 | 4.01 | 3.90 | GPU | GPU |
| rgg_n_2_23_s0 | 127,002,786 | 26.20 | 4.85 | GPU | GPU |
| cage15 | 94,044,692 | 19.11 | 4.92 | GPU | GPU |
| audikw_1 | 76,708,152 | 12.63 | 6.07 | GPU（接近分界線） | GPU |
| com-Orkut | 234,370,166 | 15.79 | 14.84 | CPU | CPU |
| coPapersCiteseer | 32,073,440 | 1.92 | 16.70 | CPU | CPU |
| hollywood-2009 | 112,751,422 | 6.14 | 18.35 | CPU | CPU |

量測計畫（同 §3／§4 的規則、同一張 GPU、同一個 Slurm job）：完整 CSR pinned（原版 kernel、sample2-dir、sample2-both）、half-CSR（`-H`，不抽樣與 sample2-dir）。記錄 kernel、H2D、D2H、端到端。另外看每張圖在 GPU 上哪個抽樣方向較快（wiki-Talk、rajat31、roadNet-CA 的平均度數 < 4，CPU 的 auto 規則不會抽樣）。

**結果**（`results/gpu_newg.csv`，一個 Slurm job，11 張圖 × 5 個版本 × 5 次量測，275 筆全部 verified=1；圖檔 md5 和 CPU 端 `graphs_manifest.csv` 逐 byte 相同）。E2E 定義同 §3／§4：

| graph | CPU Gedges/s | H2D 完整 | 最佳 kernel 完整 | kernel 佔比 | E2E 完整 | E2E half (a) | 預測／實測：完整 CSR | 預測／實測：half (a) | (b) 含建表 |
|---|---|---|---|---|---|---|---|---|---|
| roadNet-CA | 1.17 | 1.08 | 0.128 | 8% | 1.62 | 1.16 | GPU／**GPU 2.90×** | GPU／**GPU 4.05×** | 0.24× |
| web-Google | 2.17 | 1.46 | 0.195 | 10% | 1.87 | 1.15 | GPU／**GPU 2.14×** | GPU／**GPU 3.46×** | 0.31× |
| coAuthorsDBLP | 2.79 | 0.33 | 0.115 | 22% | 0.52 | 0.38 | GPU／**GPU 1.34×** | GPU／**GPU 1.83×** | 0.17× |
| wiki-Talk | 3.14 | 1.71 | 0.162 | 7% | 2.37 | 1.65 | GPU／**GPU 1.26×** | GPU／**GPU 1.80×** | 0.17× |
| rajat31 | 3.90 | 2.88 | 0.755 | 16% | 4.59 | 3.22 | GPU／CPU 0.87× ✗ | GPU／**GPU 1.25×** | 0.16× |
| rgg_n_2_23_s0 | 4.85 | 22.10 | 2.431 | 9% | 26.20 | 13.91 | GPU／平手 1.00× ✗ | GPU／**GPU 1.88×** | 0.19× |
| cage15 | 4.92 | 14.30 | 1.156 | 7% | 16.39 | 9.15 | GPU／**GPU 1.17×** | GPU／**GPU 2.09×** | 0.28× |
| audikw_1 | 6.07 | 11.28 | 0.726 | 6% | 12.21 | 6.51 | GPU／**GPU 1.03×** | GPU／**GPU 1.94×** | 0.22× |
| com-Orkut | 14.84 | 33.68 | 0.245 | 1% | 34.57 | 19.54 | CPU／CPU 0.46× | CPU／CPU 0.81× | 0.08× |
| coPapersCiteseer | 16.70 | 4.61 | 0.137 | 3% | 4.84 | 2.67 | CPU／CPU 0.40× | CPU／CPU 0.72× | 0.07× |
| hollywood-2009 | 18.36 | 16.71 | 0.239 | 1% | 17.19 | 8.98 | CPU／CPU 0.36× | CPU／CPU 0.68× | 0.08× |

（時間單位 ms；比值 = CPU 最佳 / GPU E2E，> 1 表示 GPU 勝。）

**(a) 預測命中率：完整 CSR 9/11，half-CSR 事先存好 11/11。** 兩個沒中的都是預測 GPU 勝、實際沒有：
- **rajat31（CPU 3.90 Gedges/s，0.87×）**：平均度數只有 3.3，「每條邊 4 bytes」的假設不成立：`nindex` 的 H2D（4n bytes）和 label 的 D2H（4n bytes）都跟點數成正比，加起來約 1.6 ms，相當於每條邊多 2.4 bytes。kernel 也不能忽略（0.76 ms，佔 16%：低度數、大直徑的圖要多輪）。
- **rgg_n_2_23_s0（CPU 4.85，1.00×，兩者都是 26.20 ms）**：剛好平手，job 之間的 ±10% 變異就足以翻轉。這張圖的 pinned H2D 只量到 24.5 GB/s（其他圖 26–28），kernel 2.4 ms（9%），D2H 1.7 ms（6%）。
- **為什麼會偏**：7 Gedges/s 其實是 GPU 端到端吞吐量的**上限**（只算 nlist、不算 kernel），只有高度數、kernel 可忽略的圖才接近。實測的 GPU 端到端吞吐量（邊數 / E2E）在 23 張圖上是 3.2–6.8 Gedges/s，度數越低越慢（road 3.4、rajat31 3.4、2d 3.75，kron／com-Orkut 6.8）。修正後的準則：**CPU 吞吐量 < 約 3.4 Gedges/s 時 GPU 一定贏、> 約 7 時 CPU 一定贏**（23 張圖全部符合），中間是灰色地帶，要看平均度數（點陣列的傳輸量）和 kernel 佔比；兩個 miss、2d、in-2004 都落在這一段。只把點陣列加進傳輸模型（每條邊 4 + 8n/m bytes，不含 kernel）仍然預測不中 rajat31／rgg，kernel 時間不可省略。
- **half (a) 全中**：分界線上移到 13–14（上限；23 張圖實測 half-CSR 的 GPU 吞吐量 4.2–12.6），這組新圖的 CPU 吞吐量不是 ≤ 6.1 就是 ≥ 14.8，沒有落在灰色地帶，所以全部命中。com-Orkut 是最接近的（0.81×）。
- **(b) 每次現場建表**仍然全輸（0.07–0.31×），和 §4 一致。

**(b) GPU 上的抽樣方向**（完整 CSR kernel，`dir/both` < 1 表示有向較快；CPU auto v2 規則：平均度數 ≥ 4 才抽樣，max/avg ≥ 16 用雙向）：

| graph | 平均度數 | max/avg | CPU 規則 | GPU 較快 | dir/both | 抽樣加速（原版 / 最佳） |
|---|---|---|---|---|---|---|
| roadNet-CA | 2.8 | 4 | 不抽樣 | dir | 0.86 | 1.40× |
| wiki-Talk | 3.9 | 25714 | 不抽樣 | dir | 0.88 | 1.65× |
| rajat31 | 3.3 | 376 | 不抽樣 | dir | 0.83 | 1.16× |
| web-Google | 9.4 | 672 | both | both | 1.01 | 1.45× |
| coAuthorsDBLP | 6.5 | 51 | both | both | 1.03 | 1.33× |
| hollywood-2009 | 98.9 | 116 | both | both | 1.19 | 3.74× |
| com-Orkut | 76.3 | 437 | both | dir | 0.94 | 12.3× |
| coPapersCiteseer | 73.9 | 16.1 | both | dir | 0.91 | 2.60× |
| rgg_n_2_23_s0 | 15.1 | 2.6 | dir | dir | 0.98 | 1.94× |
| cage15 | 18.2 | 2.5 | dir | dir | 0.97 | 2.15× |
| audikw_1 | 81.3 | 4.2 | dir | 原版（不抽樣） | 0.98 | 0.88×（抽樣反而慢） |

- 在會抽樣的 8 張圖上，CPU 規則選對 6 張；選錯的 com-Orkut、coPapersCiteseer 都只差 6–9%。雙向只有在 hollywood-2009 明顯較好（19%，和 §1 的 uk-2002、cit-Patents 一樣是 web／引用類圖）；其他圖兩個方向差 < 3%，或有向稍好。和 §1 的結論一致：GPU 上方向的影響遠小於「要不要抽樣」。
- **低度數的圖在 GPU 上抽樣仍然有用**（roadNet 1.40×、wiki-Talk 1.65×、rajat31 1.16×），CPU 規則在平均度數 < 4 時不抽樣，GPU 上不必沿用這個門檻；反過來 audikw_1（有限元素網格、度數平均）抽樣反而慢 12%。不過 kernel 只佔端到端 1–22%，抽樣方向對 GPU 勝負沒有影響。

`figures/gpu_newg.png`（由 `gpu/plot_gpu.py` 第 5 段產生；gpu4 沒有 matplotlib，由 CPU 端執行並提交）：兩張散佈圖，x 軸是 CPU 吞吐量、y 軸是 CPU 最佳 / GPU E2E，畫出原本 12 張圖（空心）與 11 張新圖（實心，miss 標紅），以及 7 和 13.5 Gedges/s 的分界線。

### 6. Zero-copy：kernel 直接透過 PCIe 讀主機記憶體裡的邊（G2，`gpu_zc.csv`）

**實作**（`ecl_cc_bench -Z`／`-Zi`）：`nlist` 用 `cudaHostAlloc(..., cudaHostAllocMapped)` 配置，`cudaHostGetDevicePointer` 取得裝置指標，kernel 直接讀主機記憶體，不另外做 `nlist` 的 H2D；`nindex`、`nstat` 留在 GPU 記憶體（`-Zi` 連 `nindex` 也 zero-copy）。kernel 完全沒改。可以和抽樣（`-k 2 -m dir|both`）、half CSR（`-H`）組合。RTX 5090 的 L2 有 96 MB，會把小圖的邊留到下一次量測，所以 zero-copy 每次計時前先寫一個 4×L2 大小的 buffer 把 L2 清掉。E2E = H2D（zero-copy 只剩 `nindex`）+ 最佳 kernel（含 PCIe 讀取）+ D2H。

**量測**：12 張原圖、11 張新圖各一個 Slurm job（每個 GPU job 約 5 分鐘上限；第一次 23 張放同一個 job 被時間上限砍掉，紀錄留在 `results/logs/gpu_zc_timelimit_aborted*`，不列入結果）。每個 job 都包含 pinned 完整／half 的對照組。23 張 × 11 個版本 × 5 次，1265 筆全部 verified=1；6 張小圖 × 6 種 zero-copy 組合（`gpu_smallgraphs.csv`）也全部通過。

| graph | 平均度數 | E2E pinned 完整 | E2E zero-copy 完整（最佳版本） | zc / pinned | vs CPU：pinned → 兩者較快 |
|---|---|---|---|---|---|
| kron_g500-logn21 | 86.8 | 27.37 | 6.55（有向抽樣） | **0.24** | 0.36× → **1.51×** |
| hollywood-2009 | 98.9 | 16.57 | 4.87（有向抽樣） | **0.29** | 0.37× → **1.26×** |
| com-Orkut | 76.3 | 34.30 | 13.77（有向抽樣） | **0.40** | 0.46× → **1.15×** |
| coPapersCiteseer | 73.9 | 4.83 | 2.11（有向抽樣） | **0.44** | 0.40× → 0.91× |
| soc-LiveJournal1 | 17.7 | 14.02 | 12.13（有向抽樣） | **0.87** | 1.22× → 1.40× |
| wiki-Talk | 3.9 | 2.33 | 2.43 | 1.04 | 1.27× |
| as-skitter | 13.1 | 3.83 | 4.02 | 1.05 | 0.81× |
| rmat22 | 15.7 | 11.08 | 12.32 | 1.11 | 2.11× |
| uk-2002 | 28.3 | 82.23 | 93.43 | 1.14 | 0.89× |
| in-2004 | 19.7 | 4.61 | 5.44 | 1.18 | 0.85× |
| coAuthorsDBLP | 6.5 | 0.51 | 0.69 | 1.36 | 1.38× |
| rgg_n_2_23_s0 | 15.1 | 23.14 | 33.34 | 1.44 | 1.13× |
| audikw_1 | 81.3 | 11.89 | 17.70（不抽樣） | 1.49 | 1.06× |
| 2d-2e20 | 4.0 | 1.19 | 1.81 | 1.52 | 0.88× |
| rajat31 | 3.3 | 4.60 | 7.02 | 1.53 | 0.87× |
| europe_osm | 2.1 | 33.76 | 54.80 | 1.62 | 3.11× |
| web-Google | 9.4 | 1.76 | 2.90 | 1.65 | 2.27× |
| roadNet-CA | 2.8 | 1.60 | 2.71 | 1.70 | 2.96× |
| r4-2e23 | 8.0 | 12.99 | 22.82 | 1.76 | 1.95× |
| delaunay_n24 | 6.0 | 20.90 | 44.22 | 2.12 | 2.29× |
| cit-Patents | 8.8 | 6.44 | 13.68（雙向抽樣） | 2.12 | 2.75× |
| USA-road-d.USA | 2.4 | 17.73 | 45.26 | 2.55 | 3.95× |
| cage15 | 18.2 | 16.13 | 41.30 | 2.56 | 1.18× |

（ms；除註明外，zero-copy 最佳版本都是有向抽樣。完整數字含 `-Zi`、zero-copy half 見 `results/gpu_summary.md`。）

觀察：
- **不抽樣的 zero-copy 在 23 張圖上全都比 pinned 慢**：kernel 得透過 PCIe 讀完整個 `nlist`，存取不像整塊 `cudaMemcpy` 那樣連續。以「整個 nlist 的大小 / kernel 時間」計算的等效頻寬只有 2.2–17.7 GB/s（pinned 複製約 28 GB/s）：高度數的圖鄰接串列長、讀取連續，可達 15–18 GB/s；道路圖、delaunay 這類低度數的圖只有 2–3 GB/s。
- **zero-copy＋抽樣在高度數、偏斜的圖上大勝**：抽樣後 giant component 的點整個略過自己的串列，**那些邊根本不用過 PCIe**；pinned 版本卻得先把整張圖搬過去。kron 端到端快 4.2×（27.4 → 6.6 ms），hollywood 3.4×、com-Orkut 2.5×、coPapersCiteseer 2.3×、LiveJournal 1.16×。這幾張正是 §3／§5 中 CPU 贏的圖：**kron、hollywood、com-Orkut 從 CPU 勝翻成 GPU 勝**，只剩 coPapersCiteseer（0.91×）。只用完整 CSR（不需要特殊格式），pinned 與 zero-copy 取較快者，GPU 從 14 勝變 **17 勝 6 敗**（23 張；這個 job 裡 rgg 量到 1.13×，§5 是平手，屬於 job 間變異）。
- **度數高但不偏斜的圖不適用**：audikw_1（有限元素網格，max/avg 只有 4）抽樣沒有效果，zero-copy 慢 49%。zero-copy 需要「抽樣能略過大部分的邊」，也就是 giant component 佔絕大多數、而且平均度數高。
- **`-Zi`（nindex 也 zero-copy）在每張圖都更慢**（例如 kron 51.9 ms、road 152 ms）：每個點都要隨機讀 `nindex`，省下的 H2D 不到 1 ms。
- **zero-copy＋half 也全輸給 pinned half**（1.7–4.8×）：half CSR 的抽樣無法略過 giant 點的串列（§4），所有的邊還是要過 PCIe。
- **結論**：pinned 與 zero-copy 互補。低度數、大直徑的圖（道路、網格、delaunay）用 pinned 整塊複製；高度數、偏斜的圖（社群、web、kron）用 zero-copy＋抽樣，只讀真正需要的邊。若再加上事先存好的 half CSR，23 張圖中 GPU 勝 22 張（只剩 coPapersCiteseer 0.91×）。

## Reproduce

```bash
cd gpu && make && for c in 4_352_b256 8_352_b256 16_352_b256 32_352_b256 64_352_b256 16_64_b256 16_128_b256 16_1024_b256 16_4096_b256 16_1000000000_b256 16_352_b128 16_352_b512 16_352_b1024 32_352_b512; do make bin/ecl_cc_t$c; done
g++ -O3 -fopenmp -o bin/mtx2egr mtx2egr.cpp && cd ..
srun -p nvidia --gres=gpu:nvidia:1 gpu/run_all.sh     # baseline / sample / transfer / thresh (same job)
srun -p nvidia --gres=gpu:nvidia:1 gpu/run_opt.sh     # thresholds + sampling combined
srun -p nvidia --gres=gpu:nvidia:1 -c 2 gpu/run_half.sh   # half CSR (lower triangle) vs full, same job
gpu/prep_newg.sh                                       # 11 out-of-sample graphs -> /work/$USER/graphs, symlinked into graphs/
srun -p nvidia --gres=gpu:nvidia:1 -c 2 gpu/run_newg.sh   # out-of-sample check (§5), all variants in one job
srun -p nvidia --gres=gpu:nvidia:1 -c 2 gpu/run_zc_small.sh            # zero-copy correctness on the small graphs
srun -p nvidia --gres=gpu:nvidia:1 -c 2 gpu/run_zc.sh orig && srun -p nvidia --gres=gpu:nvidia:1 -c 2 gpu/run_zc.sh newg   # zero-copy (§6)
python3 gpu/summarize_gpu.py results > results/gpu_summary.md
python3 gpu/plot_gpu.py results figures              # figures/gpu_kernel.png, gpu_thresholds.png, gpu_time_breakdown.png, gpu_half.png, gpu_newg.png
```
Graphs go in `graphs/<name>.egr` (not in git: uk-2002 is 2.1 GB, over GitHub's 100 MB per-file limit). `results/gpu_graphs_manifest.csv` lists each graph's source URL, size and md5 (`gpu/make_manifest.sh`); download/conversion logs are in `results/logs/graph_prep.log`. The original ECL-CC sources are kept untouched in `third_party/ecl-cc/` (with `license.html`). SuiteSparse conversion example:
`curl -fsSL https://suitesparse-collection-website.herokuapp.com/MM/DIMACS10/road_usa.tar.gz | tar xzO road_usa/road_usa.mtx | gpu/bin/mtx2egr - graphs/USA-road-d.USA.egr`
