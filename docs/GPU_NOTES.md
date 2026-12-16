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

圖表（`gpu/plot_gpu.py`）：§1 → `figures/gpu_kernel.png`、§2 → `figures/gpu_thresholds.png`、§3 → `figures/gpu_time_breakdown.png`（pinned H2D + 最佳 kernel + D2H 的比例，與 `gpu_summary.md` 的端到端定義相同；這個定義下傳輸佔 83–98%，下表的 86–97% 是 pageable 傳輸相對原版 kernel）。

CSV：`results/gpu_smallgraphs.csv`（6 張小圖的正確性檢查，baseline／sample2-dir／sample2-both 共 18 組全部通過）、`results/gpu_baseline.csv`、`gpu_sample.csv`（sample2-dir / sample2-both）、`gpu_transfer.csv`（pinned host memory）、`gpu_thresh.csv`（13 組門檻／block size）、`gpu_opt.csv`（門檻＋sampling 組合）。
同一個表內的數字都來自同一個 Slurm job（同一張 GPU）；不同 job 之間觀察到約 ±10% 的系統性差異，所以 speedup 只在同一 job 內比較。

### 1. Baseline 與 sampling（median ms，kernel only）

| graph | ncc | GPU ECL-CC | sample2-dir | sample2-both | 最佳 speedup | CPU 最佳 (8T, ms) | GPU 最佳 vs CPU 最佳 |
|---|---|---|---|---|---|---|---|
| 2d-2e20.sym | 1 | 0.289 | **0.206** | 0.251 | 1.40× | 1.16 | 5.6× |
| USA-road-d.USA | 1 | **2.135** | 2.234 | 2.182 | 1.00× | 75.7 | 35.5× |
| europe_osm | 1 | 4.880 | **3.702** | 3.997 | 1.32× | 110.2 | 29.8× |
| delaunay_n24 | 1 | 2.467 | **1.191** | **1.191** | 2.07× | 49.6 | 41.6× |
| r4-2e23.sym | 1 | 1.265 | **0.595** | 0.605 | 2.13× | 25.3 | 42.5× |
| rmat22.sym | 428640 | 1.427 | **0.379** | 0.418 | 3.77× | 23.4 | 61.7× |
| kron_g500-logn21 | 553159 | 2.210 | **0.586** | 0.619 | 3.77× | 11.3 | 19.3× |
| soc-LiveJournal1 | 1876 | 1.631 | **0.293** | 0.362 | 5.57× | 17.0 | 58.0× |
| in-2004 | 134 | 0.402 | 0.271 | **0.244** | 1.65× | 3.9 | 16.0× |
| uk-2002 | 38359 | 8.528 | 3.039 | **2.219** | 3.84× | 72.5 | 32.7× |
| cit-Patents | 3627 | 1.190 | 0.941 | **0.385** | 3.09× | 20.2 | 52.5× |
| as-skitter | 756 | 0.386 | **0.086** | 0.088 | 4.49× | 3.0 | 34.9× |

（r4-2e23 / rmat22 用的是 ECL 網站的版本（67,108,846 / 65,660,814 邊，ncc 1 / 428,640）。CPU 端另外用自己的 graphtool 產生過同名的圖（不同圖），比較表中的 CPU 數字是 CPU 端在 ECL 版本上重跑的結果（`cpu_algos.csv` 的 `rmat22-ecl`、`r4-2e23-ecl`，md5 與 GPU 端相同）。12 張圖的 ncc 兩端全部一致。CPU 數字是 CPU 端最終版（auto v2：sampling 時若 max/avg degree ≥ 16 就雙向抽樣；cpu-experiments `12c377a`）的 8 執行緒 median，取 original／ours v2／Afforest 三者最快者。）

觀察：
- GPU baseline kernel 吞吐量 27 Gedges/s（road）到 82 Gedges/s（kron）。
- Sampling 在 GPU 上效果比 CPU 更明顯：power-law／社群／web 圖 3.1–5.6×，均勻度數的 delaunay／r4 約 2×。道路圖（平均度數 2.4）幾乎每條邊都在前 k=2 個位置，沒有可略過的工作，所以約 1.0×，和 CPU 的 auto 規則（avg deg < 4 不 sampling）一致。
- 雙向 sampling（both）在 uk-2002（3.04→2.22 ms）和 cit-Patents（0.94→0.39 ms，2.4×）明顯較好，和 CPU 端的發現一致（cit-Patents、web 圖）；在 LiveJournal、rmat22、kron、2d 格網則 dir 稍好。若在 GPU 上套用 CPU 端 auto v2 的方向規則（max/avg degree ≥ 16 才雙向），web 圖與 cit-Patents 會選對；LiveJournal／rmat22／kron 會選到 both，比 GPU 上最佳的 dir 慢 24% / 10% / 6%。GPU 和 CPU 上最佳的抽樣方向門檻不完全相同（推測是 GPU 上雙向抽樣多出的 hook／atomic 競爭較貴，未另外驗證）。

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
| USA-road-d.USA | 33.9 | 11.5 | 95% | 17.0 ms | **4.44×** GPU 勝 |
| europe_osm | 65.9 | 22.4 | 94% | 33.3 ms | **3.31×** |
| delaunay_n24 | 48.5 | 16.6 | 95% | 20.1 ms | **2.46×** |
| r4-2e23.sym | 31.1 | 10.6 | 96% | 12.5 ms | **2.02×** |
| cit-Patents | 14.7 | 5.2 | 93% | 6.3 ms | **3.23×** |
| rmat22.sym | 28.6 | 9.9 | 95% | 10.9 ms | **2.15×** |
| soc-LiveJournal1 | 37.1 | 12.8 | 96% | 13.8 ms | **1.23×** |
| 2d-2e20.sym | 1.6 | 0.75 | 86% | 1.2 ms | 0.98× CPU 勝 |
| uk-2002 | 231.1 | 76.3 | 96% | 81.2 ms | 0.89× |
| in-2004 | 11.0 | 4.0 | 97% | 4.5 ms | 0.86× |
| as-skitter | 9.2 | 3.4 | 96% | 3.8 ms | 0.79× |
| kron_g500-logn21 | 76.4 | 25.9 | 97% | 26.8 ms | 0.42× |

- 實測 H2D：pageable 約 9.4 GB/s、pinned 約 28.4 GB/s（uk-2002 的 2.17 GB）；pinned 讓傳輸快 3 倍。
- 傳輸佔 GPU 總時間 86–97%，演算法本身只佔個位數百分比。端到端 GPU 勝 7 張、CPU 勝 5 張。road-USA 和 kron 的傳輸比例差不多（95% vs 97%），但結論相反：
  - **判斷準則**：CSR 每條邊約 4 bytes，pinned PCIe 等於「約 7 Gedges/s 的傳輸吞吐量」。CPU 版本吞吐量低於這個值（road 0.76、europe 0.98、cit-Patents 1.64、r4 2.65、rmat22 2.81 Gedges/s：大直徑或局部性差、CPU 跑得慢）時，搬到 GPU 划算；CPU 已經很快（kron 16.1、as-skitter 7.4、uk-2002 7.2 Gedges/s：sampling 讓 CPU 幾乎不用碰大部分邊）時，光是 PCIe 就比 CPU 算完還久。
  - 圖如果已經在 GPU 上（例如是 GPU pipeline 的一部分），kernel-only 比較 GPU 快 6–62×（對 CPU 最佳）。

## Reproduce

```bash
cd gpu && make && for c in 4_352_b256 8_352_b256 16_352_b256 32_352_b256 64_352_b256 16_64_b256 16_128_b256 16_1024_b256 16_4096_b256 16_1000000000_b256 16_352_b128 16_352_b512 16_352_b1024 32_352_b512; do make bin/ecl_cc_t$c; done
g++ -O3 -fopenmp -o bin/mtx2egr mtx2egr.cpp && cd ..
srun -p nvidia --gres=gpu:nvidia:1 gpu/run_all.sh     # baseline / sample / transfer / thresh (same job)
srun -p nvidia --gres=gpu:nvidia:1 gpu/run_opt.sh     # thresholds + sampling combined
python3 gpu/summarize_gpu.py results > results/gpu_summary.md
python3 gpu/plot_gpu.py results figures              # figures/gpu_kernel.png, gpu_thresholds.png, gpu_time_breakdown.png
```
Graphs go in `graphs/<name>.egr` (not in git: uk-2002 is 2.1 GB, over GitHub's 100 MB per-file limit). `results/gpu_graphs_manifest.csv` lists each graph's source URL, size and md5 (`gpu/make_manifest.sh`); download/conversion logs are in `results/logs/graph_prep.log`. The original ECL-CC sources are kept untouched in `third_party/ecl-cc/` (with `license.html`). SuiteSparse conversion example:
`curl -fsSL https://suitesparse-collection-website.herokuapp.com/MM/DIMACS10/road_usa.tar.gz | tar xzO road_usa/road_usa.mtx | gpu/bin/mtx2egr - graphs/USA-road-d.USA.egr`
