# Parallel-Programming-Final-Project
Connected Components

## 作業要求:
1. 自行定義一個利用平行計算方法的研究題目
2. 目的是展示如何利用平行計算方法實現一個計算的應用，或改善原有程式的效能
3. 必須要有程式實作，期末會安排每組10分鐘的助教demo(與作業5一起)
   demo時簡述時做了甚麼code即可，助教會評估實作的難易度
4. 一份簡報投影片，在期末做15分鐘的口頭報告(上傳預錄影片)

## 繳交內容:
1. 在deadline(12/20 23:59)前，上傳(1)報告投影片和(2)錄製影片的google drive link
2. 程式碼不需要繳交，但要在課程的程式環境(或自行準備的環境)，完成demo

## 評分標準: (評分表會在分組完成後公告)
1. 題目的定義
2. 作法的合理性
3. 實作的技術難度
4. 結果的評量方式與討論
5. 內容的表達清晰度

## 配分:
1. Demo: 30%
2. 口頭報告: 70%

## 報告形式:
* 預錄影片

---

# 專題內容（CPU 端）：圖結構與大小核 CPU 上的平行 Connected Components

> 這是 **`cpu-experiments`** 分支，只包含 CPU 端的程式與實驗。GPU 端在 `gpu-experiments`，兩邊合併後的完整專題在 `main`。

**題目**：以 ECL-CC（Jaiganesh & Burtscher, HPDC'18）為 baseline，研究
(1) RQ1：不同圖結構（道路、格網、三角網格、隨機、power-law、web、社群、極端的 path）下各平行 CC 演算法的效能差異；
(2) RQ2：在大小核（AMD Zen5 + Zen5c）CPU 上的負載平衡與排程；
(3) RQ3：針對 baseline 表現較差的圖設計優化，並用 ablation 量化每一項的貢獻。

## 分支

| 分支 | 內容 |
|---|---|
| `main` | `cpu-experiments` 與 `gpu-experiments` 合併的結果：完整程式、全部實驗數據、CPU＋GPU 完整報告與投影片 |
| `cpu-experiments` | 只有 CPU 端（nova 叢集，AMD Zen5 + Zen5c 大小核）：OpenMP 程式、CPU 實驗 CSV／log／圖表、CPU 報告與投影片 |
| `gpu-experiments` | 只有 GPU 端（RTX 5090）：CUDA 程式、GPU 實驗 CSV／log／圖表、GPU 報告與投影片 |

## 主要結果（8 threads = 4 大核 + 4 小核，詳見 [docs/REPORT.md](docs/REPORT.md)）

| 項目 | 結果 |
|---|---|
| 最終版 vs 原版 ECL-CC（18 張圖幾何平均） | **1.73×**，18 張圖全部至少快 1.15 倍（E8，同一批 Afforest 1.35×）；加入 init-first 之前 1.63×（E1）／1.66×（消融） |
| 18 張圖中最快 | 最終版 13 張、Afforest 4 張（網頁圖、LiveJournal、as-skitter）、SV 1 張（E8） |
| 直徑的影響 | label propagation 在 road-USA 比原版慢 333 倍，europe／path 超過 60 秒 |
| 大小核負載不平衡 | static 下最慢／最快 thread 差 5.8–99 倍，主因是 ECL-CC 只處理 v > u 的邊；dynamic,1024 最穩 |
| 加入 4 顆小核 | 4 大核 → 4 大 + 4 小，原版再快 1.46–1.76 倍（依單核速度估算 ≈ 1.71） |
| 抽樣方向（auto v2） | 度數分布偏斜（max/avg ≥ 16）時雙向抽樣：cit-Patents 0.88× → 1.25× |
| 頂點編號 | hub 排前面讓原版 kron 慢 2.5–2.8 倍，卻讓 ours 快 1.7–2.7 倍；原因是 guided 的第一個大 chunk（E7 驗證） |
| 硬體計數器（E7） | 大頁面讓 page walk 降到 1/13–1/52（ours），時間只快 0–11%（TLB 不是瓶頸）；Afforest 在網頁圖快是因為指令少 40–50%；BFS 重排讓 road-USA 的 IPC 1.0 → 1.8 |
| init 只看第一個鄰居（E8） | 由 E7 分析找到：幾何平均再快 1.06 倍，road-USA 從持平變成 1.16× |
| 11 張沒用過的圖（E9） | 方向門檻成立（選錯最多慢 2.1%）；但「平均度數 ≥ 4 才抽樣」在 FEM 矩陣失準（audikw_1 慢 45%），dynamic,1024 在電路／幾何圖比 guided 慢（rajat31 3 倍）；最終版 1.35×（Afforest 1.33×），4 張比原版慢 |

## 目錄

| 路徑 | 內容 |
|---|---|
| `src/ecl_baseline.cpp` | 原始 ECL-CC OpenMP kernel（未修改，只包一層計時） |
| `src/ecl_opt.cpp` | 我們的優化版 ECL-CC（各項優化皆可用參數開關） |
| `src/others.cpp` | 對照組：Afforest、label propagation、Shiloach-Vishkin、serial union-find / BFS |
| `src/main.cpp`, `src/cc.h`, `src/graph_io.cpp` | `ccbench` benchmark driver（輸出 CSV，每次執行都和 serial union-find 逐點比對；`--reorder bfs\|degree\|random` 做頂點重排） |
| `src/graphtool.cpp` | MatrixMarket / edge list → `.egr` 轉檔、合成圖產生器（grid / ER / R-MAT / path） |
| `third_party/ecl-cc/` | 原始 ECL-CC OpenMP 程式 `ECL-CC_11.cpp`、`ECLgraph.h`、ECL 轉檔工具與授權 `license.html`（未修改） |
| `Makefile` | 產生 `bin/ccbench`、`bin/graphtool`、`bin/ecl-cc-orig` |
| `scripts/get_graphs.sh` | 下載並轉換測試圖（`WITH_ECL=1` 另外下載 ECL 網站版 rmat22／r4-2e23；`new` 下載 E9 的 11 張驗證圖） |
| `scripts/make_manifest.sh` | 產生圖檔清單 `results/graphs_manifest.csv`（名稱、大小、md5、點數、邊數、來源） |
| `scripts/run_exp.sh`, `scripts/submit.sh` | 實驗腳本（每個 Slurm job ≤ 10 分鐘、同一台節點） |
| `scripts/plot.py` | 從 `results/cpu_*.csv` 產生 `figures/*.png` 與 `results/summary.md` |
| `scripts/demo.sh` | 10 分鐘 TA demo（約 7 秒跑完，輸出範例見 `results/logs/demo_output.txt`） |
| `results/cpu_*.csv` | 原始實驗數據（每次量測一列） |
| `results/summary.md` | 所有實驗的彙整表 |
| `results/graph_stats.csv`, `results/graph_stats_e9.csv`, `results/graphs_manifest.csv` | 圖的結構統計（度數、直徑、元件數…；`_e9` 是 E9 的 11 張）、圖檔清單 |
| `results/v1/` | auto v1 規則時期的原始數據（E1、E2、E4、E5 已用 v2 重跑，舊數據保留） |
| `results/logs/` | 每個 Slurm job 的 log、異常紀錄、demo 輸出、E7 的手動診斷紀錄 |
| `figures/` | 圖表（`e1_*` 演算法比較、`e2_*` scaling、`e3_*` 排程、`e4_*` 消融、`e5_*` 頂點編號、`e6_*` 參數、`e7_*` 大頁面與計數器、`e8_*` init-first、`e9_*` 沒用過的圖） |
| `docs/REPORT.md` | CPU 端報告（題目、方法、8 組實驗的結果與討論、結論） |
| `docs/slides/` | 投影片原始檔（CPU 部分，1920×1080 HTML，每頁 `<aside>` 是講稿） |

測試圖（.egr）太大不放 git（uk-2002 有 2.1 GB），以 `results/graphs_manifest.csv` 的 URL、大小與 md5 重建。

## 實驗

| 實驗 | 研究問題 | 內容 | 數據 | 圖 |
|---|---|---|---|---|
| E1 algos | RQ1 | 18 張圖 × 7 種演算法（8 threads） | `cpu_algos.csv` | `e1_*.png` |
| E2 scaling | RQ2 | 1 小／1 大／4 大／4 大 + 4 小 | `cpu_scaling.csv` | `e2_scaling.png` |
| E3 sched | RQ2 | static／hetero／guided／dynamic × big4／little4／mixed8，每個 thread 的完成時間 | `cpu_sched.csv` | `e3_*.png` |
| E3b ratio | RQ2 | hetero 的大小核權重掃描 | `cpu_ratio.csv` | `e3b_ratio_sweep.png` |
| E4 ablation | RQ3 | 每項優化逐一加上去、auto v1 vs v2 | `cpu_ablation.csv` | `e4_ablation.png` |
| E5 reorder | RQ1 | 原始／BFS／度數／隨機頂點編號 | `cpu_reorder.csv` | `e5_reorder.png` |
| E6 params | RQ3 | heavy 門檻、抽樣輪數 k | `cpu_params.csv` | `e6_heavy_threshold.png` |
| E7 hp | RQ1–3 | 4 KB vs 2 MB 頁；`perf stat` 硬體計數器（每顆 CPU、只計計時的執行） | `cpu_hp.csv`, `cpu_perf.csv` | `e7_hugepages.png`, `e7_counters.png` |
| E8 init1 | RQ3 | init-first，與原版／ours／Afforest／SV 同一批 | `cpu_init1.csv` | `e8_init_first.png` |
| E9 newg | RQ3 | 11 張設計 auto 時沒用過的圖：不抽樣／有向／雙向各跑一次，看 auto 是否選到最快；另有排程控制實驗（`logs/e9_schedule_diagnosis.csv`） | `cpu_newg.csv`, `graph_stats_e9.csv` | `e9_unseen_graphs.png` |

## 優化版 ECL-CC（`-a ecl-opt`）的選項

| 選項 | 說明 |
|---|---|
| `--sched static\|dynamic\|guided\|hetero` | 迴圈排程。`hetero` = 依核心速度（大核/小核）加權的 static 切分 |
| `--chunk N` | OpenMP chunk（dynamic 預設 1024） |
| `--eb` | edge-balanced：以「點數＋邊數」切成等量工作，度數超過門檻的點拆成多個工作（對應 GPU 版 thread/warp/block 三層分工） |
| `--heavy N` | 拆分高度數點的門檻（預設自動） |
| `--sample K` | Afforest 式取樣：先只處理每個點的前 K 條邊、找出最大元件，主迴圈略過最大元件內的點。只取 ECL-CC 本來就會處理的邊（`v > 鄰居`），所以不增加工作量 |
| `--sample-undirected` | 取樣時兩個方向都取（Afforest 原始做法） |
| `--no-skip0` | 關閉「略過 init 已連結的第 0 條邊」 |
| `--init-first` | init 只看第一個鄰居（排序過的鄰接表中最小的那個），O(1)／點、static 排程；結果與原 init 相同，未排序也正確 |
| `--auto` | 依圖結構自動決定：平均度數 ≥ 4 才開取樣（k=2）與 edge-balancing；其中最大度數 ÷ 平均度數 ≥ 16（度數分布偏斜）時改為雙向抽樣 |
| `--auto-skew X` | 上述偏斜度門檻（預設 16；0 = 舊規則 v1，只看平均度數、一律有向抽樣） |
| `--trace` | 紀錄每個 thread 的完成時間（看負載不平衡） |
| `--hugepages` | （ccbench 全域選項）圖與 parent 陣列使用 2 MB transparent huge pages（`madvise`），對所有演算法都適用 |
| 環境變數 `CC_PERF_CTL`, `CC_PERF_ACK` | 搭配 `perf stat --control fifo:CTL,ACK -D -1`，只在計時的執行期間計數（見 `scripts/run_exp.sh hp`） |


最終版本 = `-a ecl-opt --auto --sched dynamic --init-first`（CSV 中的 variant `dynamic+auto2+i1`）。E1–E6 是加入 init-first 之前做的（`dynamic+auto2`），E8 在同一批中比較兩者。

## 在課程叢集上重現

```bash
make                                   # bin/ccbench, bin/graphtool, bin/ecl-cc-orig
# 測試圖放在運算節點本機磁碟（home 配額只有 4 GB）
srun -p mixed -w nova-c05 -N1 -n1 -c8 --exclusive -t 10 scripts/get_graphs.sh all   # 可能要跑 2-3 次
scripts/submit.sh algos nova-c05       # 其他實驗: scaling sched ratio ablation reorder params stats hp init1
python3 scripts/plot.py                # -> figures/*.png, results/summary.md（需要 matplotlib、pandas、numpy）
```

單次執行範例：

```bash
OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES="{0},{2},{4},{6},{1},{3},{5},{7}" \
  bin/ccbench -r 5 --cfg "-a ecl-base" --cfg "-a ecl-opt --auto --sched dynamic --init-first" --cfg "-a afforest" \
  /tmp/pp26s125_cc/graphs/soc-LiveJournal1.egr
```

TA demo：

```bash
srun -p mixed -w nova-c05 -N1 -n1 -c8 --exclusive -t 10 scripts/demo.sh
```

## 實驗環境

- nova 叢集運算節點：AMD Ryzen AI 7 350，4 × Zen5（CPU 0,2,4,6，最高 5.09 GHz）+ 4 × Zen5c（CPU 1,3,5,7，最高 3.51 GHz），16 MB L3，30 GB RAM
- g++ 13.3，`-O3 -march=native -fopenmp`
- 計時只含演算法本身（不含讀檔、驗證），1 次 warm-up + 5 次量測取 median
- 每個實驗固定在同一台節點、`--exclusive`
