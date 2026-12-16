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

# 專題內容：圖結構與異質核心下的平行 Connected Components

**題目**：以 ECL-CC（Jaiganesh & Burtscher, HPDC'18）為 baseline，研究
(1) 不同圖結構（道路、格網、三角網格、隨機、power-law、web、社群）下各平行 CC 演算法的效能差異，
(2) 在大小核（AMD Zen5 + Zen5c）CPU 上的負載平衡與排程，
(3) 針對 baseline 表現較差的圖設計優化，並用 ablation 量化每一項的貢獻。
GPU 端（ECL-CC CUDA）在另一台 server 進行，數據格式見 [docs/COLLAB_GPU.md](docs/COLLAB_GPU.md)。

## 目錄

| 路徑 | 內容 |
|---|---|
| `src/ecl_baseline.cpp` | 原始 ECL-CC OpenMP kernel（未修改，只包一層計時） |
| `src/ecl_opt.cpp` | 我們的優化版 ECL-CC（各項優化皆可用參數開關） |
| `src/others.cpp` | 對照組：Afforest、label propagation、Shiloach-Vishkin、serial union-find / BFS |
| `src/main.cpp` | `ccbench` benchmark driver（輸出 CSV，每次執行都和 serial union-find 比對驗證） |
| `src/graphtool.cpp` | MatrixMarket / edge list → `.egr` 轉檔、合成圖產生器（grid / ER / R-MAT / path） |
| `gpu/` | GPU（RTX 5090）ECL-CC benchmark、抽樣與門檻實驗、轉檔與執行腳本（說明見 `docs/GPU_NOTES.md`） |
| `third_party/` | 原始 ECL-CC 程式（OpenMP、CUDA）與授權 |
| `scripts/get_graphs.sh` | 下載並轉換測試圖 |
| `scripts/run_exp.sh`, `scripts/submit.sh` | 實驗腳本（每個 Slurm job ≤ 10 分鐘） |
| `scripts/plot.py` | 從 `results/*.csv` 產生圖表與 `results/summary.md` |
| `results/` | 原始實驗數據（CPU：`cpu_*.csv`；GPU：`gpu_*.csv`）、log、彙整表、圖檔清單（`graphs_manifest.csv`、`gpu_graphs_manifest.csv`：大小、md5、來源） |
| `figures/` | 圖表 |
| `docs/` | 報告（`REPORT.md`）、GPU 分析（`GPU_NOTES.md`）、協作說明、投影片原始檔（`slides/`） |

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
| `--auto` | 依圖結構自動決定：平均度數 ≥ 4 才開取樣（k=2）與 edge-balancing；其中最大度數 ÷ 平均度數 ≥ 16（度數分布偏斜）時改為雙向抽樣 |
| `--auto-skew X` | 上述偏斜度門檻（預設 16；0 = 舊規則 v1，只看平均度數、一律有向抽樣） |
| `--trace` | 紀錄每個 thread 的完成時間（看負載不平衡） |

最終版本 = `-a ecl-opt --auto --sched dynamic`。

## 在課程叢集上重現

```bash
make                                   # bin/ccbench, bin/graphtool
# 測試圖放在運算節點本機磁碟（home 配額只有 4 GB）
srun -p mixed -w nova-c05 -N1 -n1 -c8 --exclusive -t 10 scripts/get_graphs.sh all   # 可能要跑 2-3 次
scripts/submit.sh algos nova-c05       # 其他實驗: scaling sched ratio ablation reorder params stats
python3 scripts/plot.py                # -> figures/*.png, results/summary.md
```

單次執行範例：

```bash
OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES="{0},{2},{4},{6},{1},{3},{5},{7}" \
  bin/ccbench -r 5 --cfg "-a ecl-base" --cfg "-a ecl-opt --auto --sched dynamic" --cfg "-a afforest" \
  /tmp/pp26s125_cc/graphs/soc-LiveJournal1.egr
```

## 實驗環境

- nova 叢集運算節點：AMD Ryzen AI 7 350，4 × Zen5（CPU 0,2,4,6，最高 5.09 GHz）+ 4 × Zen5c（CPU 1,3,5,7，最高 3.51 GHz），16 MB L3，30 GB RAM
- g++ 13.3，`-O3 -march=native -fopenmp`
- 計時只含演算法本身（不含讀檔、驗證），1 次 warm-up + 5 次量測取 median
- 每個實驗固定在同一台節點、`--exclusive`
