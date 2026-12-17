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

# 專題內容：圖結構與大小核 CPU 上的平行 Connected Components，以及 GPU 對照

> 這是 **`main`** 分支：`cpu-experiments`（CPU 端）與 `gpu-experiments`（GPU 端）合併的結果，包含兩邊所有的程式、數據、圖表，以及完整的報告與投影片。

**題目**：以 ECL-CC（Jaiganesh & Burtscher, HPDC'18）為 baseline，研究
(1) RQ1：不同圖結構（道路、格網、三角網格、隨機、power-law、web、社群、極端的 path）下各平行 CC 演算法的效能差異；
(2) RQ2：在大小核（AMD Zen5 + Zen5c）CPU 上的負載平衡與排程；
(3) RQ3：針對 baseline 表現較差的圖設計優化，並用 ablation 量化每一項的貢獻；
(4) GPU 對照：同樣的抽樣搬到 RTX 5090 上的效果、ECL-CC GPU 版工作分配門檻、加上資料傳輸後什麼圖值得搬到 GPU。

## 分支

| 分支 | 內容 |
|---|---|
| `main` | `cpu-experiments` 與 `gpu-experiments` 合併的結果：完整程式、全部實驗數據、CPU＋GPU 完整報告與投影片 |
| `cpu-experiments` | 只有 CPU 端（nova 叢集，AMD Zen5 + Zen5c 大小核）：OpenMP 程式、CPU 實驗 CSV／log／圖表、CPU 報告與投影片 |
| `gpu-experiments` | 只有 GPU 端（RTX 5090）：CUDA 程式、GPU 實驗 CSV／log／圖表、GPU 報告與投影片 |

## 主要結果（詳見 [docs/REPORT.md](docs/REPORT.md)；GPU 細節見 [docs/GPU_NOTES.md](docs/GPU_NOTES.md)）

CPU：Ryzen AI 7 350，8 threads = 4 大核 + 4 小核。GPU：RTX 5090。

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
| GPU：原版 kernel 吞吐量 | 每秒 27 G 條邊（road）到 82 G 條邊（kron） |
| GPU：抽樣（k = 2） | power-law／社群／web 圖 3.1–5.6×、delaunay／r4 約 2×、道路圖 1.0×（`figures/gpu_kernel.png`） |
| GPU：抽樣方向 | 雙向在 uk-2002、cit-Patents 較好（cit-Patents 2.4×）；LiveJournal、rmat22、kron、2d 有向較好。CPU 端的方向規則（max/avg degree ≥ 16 → 雙向）套到 GPU 上會讓 LiveJournal／rmat22／kron 慢 24%／10%／6%：最佳門檻因硬體而異 |
| GPU：工作分配門檻 | T_LOW 32–64 讓 power-law 圖快 12–22%；T_LOW 4 讓 delaunay／r4 慢 3.9–4.2×；拿掉 block 層讓 kron 慢 2.4×（`figures/gpu_thresholds.png`）；但和抽樣不疊加（±5%） |
| GPU：傳輸成本 | pageable 傳輸佔 GPU 總時間 86–97%；pinned H2D 約 28 GB/s，比 pageable 快 3 倍；pinned H2D + 最佳 kernel + D2H 中傳輸仍佔 83–98%（`figures/gpu_time_breakdown.png`） |
| GPU vs CPU（Ryzen AI 7 350，8 threads，CPU 端最快的版本） | 只看 kernel：GPU 快 5–62 倍；端到端：GPU 勝 7 張（road-USA 4.11×、europe 3.15×、cit-Patents 2.84×…）、CPU 勝 5 張（kron 0.37×）。分界線：CPU 每秒處理不到約 7 G 條邊的圖才值得搬到 GPU |
| GPU：只傳一半的邊（lower CSR） | H2D 降到 51–66%，kernel 不改、結果相同。若圖事先就以 half-CSR 存放，端到端 GPU 變成 **11 勝 1 敗**（uk-2002 0.90× → 1.51×、road-USA 4.11× → 5.50×，只剩 kron 0.66× 輸），分界線提高到約 13–14 G 條邊/秒；若每次執行才從完整 CSR 轉換，轉換時間（8.5–401 ms）遠大於省下的傳輸，GPU 全輸（0.09–0.35×）。half-CSR 下抽樣無法略過 giant 點，幾乎沒有效果 |
| GPU：樣本外驗證，11 張新圖（事先寫下預測） | 預測命中：完整 CSR **9/11**、half-CSR 事先存好 **11/11**。沒中的 rajat31（0.87×）與 rgg_n_2_23_s0（1.00×，平手）：7 G 條邊/秒其實是上限，低度數的圖要多傳點陣列（nindex、label），kernel 也不可忽略；實測 GPU 端到端吞吐量 3.2–6.8 G 條邊/秒。修正後：CPU < 約 3.4 → GPU 一定贏、> 約 7 → CPU 一定贏（23 張圖全符合），中間看度數與 kernel 佔比。抽樣方向：CPU 規則在 8 張中選對 6 張，選錯的只差 6–9%（`figures/gpu_newg.png`） |
| GPU：Zero-copy（kernel 直接透過 PCIe 讀主機上的邊） | 不抽樣時 23 張圖全都比 pinned 慢（等效頻寬 2–18 GB/s，pinned 複製 28 GB/s）。**加上抽樣後，高度數、偏斜的圖大勝**：giant component 的邊根本不用過 PCIe，kron 端到端快 4.2×、hollywood 3.4×、com-Orkut 2.5×；kron／hollywood／com-Orkut 從 CPU 勝翻成 GPU 勝。只用完整 CSR、pinned 與 zero-copy 取較快者，GPU 17 勝 6 敗（23 張）；加上事先存好的 half CSR 是 22 勝 1 敗。道路、網格等低度數的圖仍應整塊複製（`figures/gpu_zc.png`） |

CPU 的數字取自 CPU 端最終版本（auto v2＋`--init-first`，`results/cpu_init1.csv`；r4-2e23／rmat22 的 ECL 版本沿用 auto v2 的數字），寫在 `gpu/summarize_gpu.py` 的 `CPU_MS`；CPU 的原始數據在 `cpu-experiments` 分支。

## 目錄

| 路徑 | 內容 |
|---|---|
| `src/ecl_baseline.cpp` | 原始 ECL-CC OpenMP kernel（未修改，只包一層計時） |
| `src/ecl_opt.cpp` | 我們的優化版 ECL-CC（各項優化皆可用參數開關） |
| `src/others.cpp` | 對照組：Afforest、label propagation、Shiloach-Vishkin、serial union-find / BFS |
| `src/main.cpp`, `src/cc.h`, `src/graph_io.cpp` | `ccbench` benchmark driver（輸出 CSV，每次執行都和 serial union-find 逐點比對；`--reorder bfs\|degree\|random` 做頂點重排） |
| `src/graphtool.cpp` | MatrixMarket / edge list → `.egr` 轉檔、合成圖產生器（grid / ER / R-MAT / path） |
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
| `gpu/ecl_cc_bench.cu` | GPU benchmark driver：ECL-CC kernel（未修改，只把門檻與 block 大小改成編譯期巨集）、抽樣版本（`sample2-dir`／`sample2-both`）、計時、與 serial union-find 逐點比對 |
| `gpu/ECLgraph.h` | ECL 的 `.egr` 讀檔 |
| `gpu/Makefile` | `bin/ecl_cc_bench` 與各門檻版本 `bin/ecl_cc_t<T_LOW>_<T_HIGH>_b<block>`（`ARCH ?= -arch=sm_120`） |
| `gpu/mtx2egr.cpp` | SuiteSparse MatrixMarket → `.egr`（對稱化、去自迴圈、排序去重） |
| `gpu/run_gpu.sh` | 對一個版本跑整份圖清單，寫入 `results/<csv>.csv` |
| `gpu/run_all.sh` | 同一個 Slurm job 內跑 baseline／sample／transfer／thresh（同一張 GPU，數字可直接比） |
| `gpu/run_thresh.sh`, `gpu/run_opt.sh` | 門檻／block 掃描；門檻 + 抽樣組合 |
| `gpu/run_half.sh` | 只傳一半邊（lower CSR，`ecl_cc_bench -H`）與完整 CSR 在同一個 job 內對照 |
| `gpu/run_zc.sh`, `gpu/run_zc_small.sh` | zero-copy（`ecl_cc_bench -Z`／`-Zi`）與 pinned 對照；12 張原圖、11 張新圖各一個 job；小圖正確性 |
| `gpu/prep_newg.sh`, `gpu/run_newg.sh` | 樣本外驗證：下載轉檔 11 張新圖（存在 `/work/$USER/graphs`，家目錄配額不夠）；同一個 job 跑完整／half 各版本 |
| `gpu/lo_build_bench.cpp` | host 端 lower CSR 建表的單執行緒微基準（兩種寫法） |
| `gpu/make_manifest.sh` | 產生圖檔清單 `results/gpu_graphs_manifest.csv`（來源 URL、大小、md5） |
| `gpu/summarize_gpu.py` | `results/gpu_*.csv` → `results/gpu_summary.md`（中位數表、傳輸、與 CPU 對照） |
| `gpu/plot_gpu.py` | `results/gpu_*.csv` → `figures/gpu_*.png` |
| `results/gpu_*.csv` | 原始實驗數據（每次量測一列，格式見 `docs/COLLAB_GPU.md`） |
| `results/gpu_summary.md` | 彙整表 |
| `results/gpu_graphs_manifest.csv` | 圖檔清單 |
| `third_party/ecl-cc/` | 原始 ECL-CC 程式（OpenMP `ECL-CC_11.cpp`、CUDA `ECL-CC_11.cu`、`ECLgraph.h`）、ECL 轉檔工具與授權 `license.html`（未修改） |
| `results/logs/` | 每個實驗的 log（CPU：`<實驗>_<節點>_<時間>.log`；GPU：`gpu_*.log`、圖檔下載／轉檔紀錄 `graph_prep.log`、`graph_prep_newg.log`）、異常紀錄、demo 輸出、E7 的手動診斷紀錄 |
| `figures/` | CPU：`e1_*` 演算法比較、`e2_*` scaling、`e3_*` 排程、`e4_*` 消融、`e5_*` 頂點編號、`e6_*` 參數、`e7_*` 大頁面與計數器、`e8_*` init-first、`e9_*` 沒用過的圖；GPU：`gpu_kernel.png`、`gpu_thresholds.png`、`gpu_time_breakdown.png`、`gpu_half.png`（只傳一半的邊）、`gpu_newg.png`（樣本外驗證：分界線 vs 實測）、`gpu_zc.png`（zero-copy vs pinned） |
| `docs/REPORT.md` | 完整報告（CPU 九組實驗 + GPU 對照、結論） |
| `docs/GPU_NOTES.md` | GPU 端詳細報告：環境、方法、結果、重現步驟 |
| `docs/COLLAB_GPU.md` | CPU／GPU 兩端共用的計時規則與 CSV 格式 |
| `docs/slides/` | 完整投影片原始檔（22 頁，1920×1080 HTML，每頁 `<aside>` 是講稿）；`slides/lobster_template.pptx` 是組員上傳的 PowerPoint 範本；`cc_lobster.pptx` 是套用該範本的 PowerPoint 版（22 頁，講稿在備忘稿），由 `build_pptx.py` 從 HTML 投影片產生；`TALK.md` 是 15 分鐘錄影的時間分配與縮短版講稿 |

測試圖（.egr）太大不放 git（uk-2002 有 2.1 GB），以 `results/graphs_manifest.csv`（CPU）與 `results/gpu_graphs_manifest.csv`（GPU）的 URL、大小與 md5 重建。rmat22、r4-2e23 兩端用的都是 ECL 網站的版本做對照（CPU 端的名稱是 `rmat22-ecl`、`r4-2e23-ecl`）。

## 實驗

CPU（`results/cpu_*.csv`，圖表 `figures/e*.png`）：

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

GPU（`results/gpu_*.csv`，圖表 `figures/gpu_*.png`）：

| 實驗 | 內容 | 數據 |
|---|---|---|
| 正確性 | 6 張小圖 × baseline／sample2-dir／sample2-both | `gpu_smallgraphs.csv` |
| baseline | 原版 ECL-CC kernel，12 張圖 | `gpu_baseline.csv` |
| sampling | k = 2，有向／雙向 | `gpu_sample.csv` |
| transfer | pinned host memory 的 H2D／D2H | `gpu_transfer.csv` |
| thresholds | T_LOW 4–64、T_HIGH 64–∞、block 128–1024，共 13 組 | `gpu_thresh.csv` |
| opt | 門檻／block 調整 + 抽樣的組合 | `gpu_opt.csv` |
| half | 只傳 lower-triangle CSR（一半的邊）；host 建表時間另計；含 half + 有向抽樣 | `gpu_half.csv` |
| newg | 11 張沒用過的圖（CPU 端 E9 同一批），完整 CSR（原版／有向／雙向抽樣）與 half（不抽樣／有向抽樣）；預測先寫進 GPU_NOTES §5 再量 | `gpu_newg.csv` |
| zc | zero-copy：`nlist`（`-Zi` 連 `nindex`）放在 mapped host memory，kernel 透過 PCIe 讀；和抽樣、half 組合；每次計時前清 L2 | `gpu_zc.csv` |

所有時間：1 次 warm-up + 5 次量測取 median；kernel 時間只算 init → compute → flatten（`cudaEvent`），H2D／D2H 另外記在 `transfer_s` 與 `note`。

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

## 重現

### CPU（課程叢集 nova）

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

### GPU（RTX 5090 server）

```bash
cd gpu && make && g++ -O3 -fopenmp -o bin/mtx2egr mtx2egr.cpp
for c in 4_352_b256 8_352_b256 16_352_b256 32_352_b256 64_352_b256 16_64_b256 16_128_b256 16_1024_b256 16_4096_b256 16_1000000000_b256 16_352_b128 16_352_b512 16_352_b1024 32_352_b512; do make bin/ecl_cc_t$c; done
cd ..
srun -p nvidia --gres=gpu:nvidia:1 gpu/run_all.sh     # baseline / sample / transfer / thresh（同一個 job）
srun -p nvidia --gres=gpu:nvidia:1 gpu/run_opt.sh     # 門檻 + 抽樣
srun -p nvidia --gres=gpu:nvidia:1 -c 2 gpu/run_half.sh   # 只傳一半的邊（此叢集每個 GPU job 最多 2 CPU）
gpu/prep_newg.sh && srun -p nvidia --gres=gpu:nvidia:1 -c 2 gpu/run_newg.sh   # 樣本外驗證（11 張新圖）
srun -p nvidia --gres=gpu:nvidia:1 -c 2 gpu/run_zc.sh orig && srun -p nvidia --gres=gpu:nvidia:1 -c 2 gpu/run_zc.sh newg   # zero-copy
python3 gpu/summarize_gpu.py results > results/gpu_summary.md
python3 gpu/plot_gpu.py results figures               # 需要 matplotlib、pandas、numpy
```

測試圖放在 `graphs/<name>.egr`（例：`curl -fsSL https://suitesparse-collection-website.herokuapp.com/MM/DIMACS10/road_usa.tar.gz | tar xzO road_usa/road_usa.mtx | gpu/bin/mtx2egr - graphs/USA-road-d.USA.egr`）。

## 實驗環境

CPU：

- nova 叢集運算節點：AMD Ryzen AI 7 350，4 × Zen5（CPU 0,2,4,6，最高 5.09 GHz）+ 4 × Zen5c（CPU 1,3,5,7，最高 3.51 GHz），16 MB L3，30 GB RAM
- g++ 13.3，`-O3 -march=native -fopenmp`
- 計時只含演算法本身（不含讀檔、驗證），1 次 warm-up + 5 次量測取 median
- 每個實驗固定在同一台節點、`--exclusive`

GPU：

| 項目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5090（GB202, sm_120），170 SMs，32 GB GDDR7 |
| 主機 | gpu4（2× AMD EPYC 9654），Slurm `srun -p nvidia --gres=gpu:nvidia:1` |
| 工具 | CUDA 13.4（`nvcc -O3 -arch=sm_120`），driver 595.112 |
