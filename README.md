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

# 專題內容（GPU 端）：ECL-CC 在 RTX 5090 上的抽樣、工作分配門檻與傳輸成本

> 這是 **`gpu-experiments`** 分支，只包含 GPU 端的程式與實驗。CPU 端（OpenMP、大小核）在 `cpu-experiments`，兩邊合併後的完整專題（含 CPU 與 GPU 對照）在 `main`。

**題目**：以 ECL-CC CUDA 版（Jaiganesh & Burtscher, HPDC'18，`ECL-CC_11.cu`）為 baseline，在 RTX 5090 上研究
(1) CPU 端的 Afforest 式抽樣（k = 2，有向／雙向）搬到 GPU 上效果如何；
(2) ECL-CC 依度數把點分給 thread／warp／block 的門檻（T_LOW = 16、T_HIGH = 352）與 block 大小在新 GPU 上是否仍合適；
(3) 加上主機與 GPU 之間的資料傳輸後，什麼樣的圖搬到 GPU 才划算。

## 分支

| 分支 | 內容 |
|---|---|
| `main` | `cpu-experiments` 與 `gpu-experiments` 合併的結果：完整程式、全部實驗數據、CPU＋GPU 完整報告與投影片 |
| `cpu-experiments` | 只有 CPU 端（nova 叢集，AMD Zen5 + Zen5c 大小核）：OpenMP 程式、CPU 實驗 CSV／log／圖表、CPU 報告與投影片 |
| `gpu-experiments` | 只有 GPU 端（RTX 5090）：CUDA 程式、GPU 實驗 CSV／log／圖表、GPU 報告與投影片 |

## 主要結果（12 張圖，所有版本、所有量測皆 verified=1；詳見 [docs/GPU_NOTES.md](docs/GPU_NOTES.md)、[results/gpu_summary.md](results/gpu_summary.md)）

| 項目 | 結果 |
|---|---|
| 原版 kernel 吞吐量 | 每秒 27 G 條邊（road）到 82 G 條邊（kron） |
| 抽樣（k = 2） | power-law／社群／web 圖 3.1–5.6×、delaunay／r4 約 2×、道路圖 1.0×（`figures/gpu_kernel.png`） |
| 抽樣方向 | 雙向在 uk-2002、cit-Patents 較好（cit-Patents 2.4×）；LiveJournal、rmat22、kron、2d 有向較好。CPU 端的方向規則（max/avg degree ≥ 16 → 雙向）套到 GPU 上會讓 LiveJournal／rmat22／kron 慢 24%／10%／6%：最佳門檻因硬體而異 |
| 工作分配門檻 | T_LOW 32–64 讓 power-law 圖快 12–22%；T_LOW 4 讓 delaunay／r4 慢 3.9–4.2×；拿掉 block 層讓 kron 慢 2.4×（`figures/gpu_thresholds.png`）；但和抽樣不疊加（±5%） |
| 傳輸成本 | pageable 傳輸佔 GPU 總時間 86–97%；pinned H2D 約 28 GB/s，比 pageable 快 3 倍；pinned H2D + 最佳 kernel + D2H 中傳輸仍佔 83–98%（`figures/gpu_time_breakdown.png`） |
| GPU vs CPU（Ryzen AI 7 350，8 threads，CPU 端最快的版本） | 只看 kernel：GPU 快 5–62 倍；端到端：GPU 勝 7 張（road-USA 4.11×、europe 3.15×、cit-Patents 2.84×…）、CPU 勝 5 張（kron 0.37×）。分界線：CPU 每秒處理不到約 7 G 條邊的圖才值得搬到 GPU |
| 只傳一半的邊（lower CSR） | H2D 降到 51–66%，kernel 不改、結果相同。若圖事先就以 half-CSR 存放，端到端 GPU 變成 **11 勝 1 敗**（uk-2002 0.90× → 1.51×、road-USA 4.11× → 5.50×，只剩 kron 0.66× 輸），分界線提高到約 13–14 G 條邊/秒；若每次執行才從完整 CSR 轉換，轉換時間（8.5–401 ms）遠大於省下的傳輸，GPU 全輸（0.09–0.35×）。half-CSR 下抽樣無法略過 giant 點，幾乎沒有效果 |
| 樣本外驗證：11 張新圖（事先寫下預測） | 預測命中：完整 CSR **9/11**、half-CSR 事先存好 **11/11**。沒中的 rajat31（0.87×）與 rgg_n_2_23_s0（1.00×，平手）：7 G 條邊/秒其實是上限，低度數的圖要多傳點陣列（nindex、label），kernel 也不可忽略；實測 GPU 端到端吞吐量 3.2–6.8 G 條邊/秒。修正後：CPU < 約 3.4 → GPU 一定贏、> 約 7 → CPU 一定贏（23 張圖全符合），中間看度數與 kernel 佔比。抽樣方向：CPU 規則在 8 張中選對 6 張，選錯的只差 6–9%（`figures/gpu_newg.png`） |
| Zero-copy（kernel 直接透過 PCIe 讀主機上的邊） | 不抽樣時 23 張圖全都比 pinned 慢（等效頻寬 2–18 GB/s，pinned 複製 28 GB/s）。**加上抽樣後，高度數、偏斜的圖大勝**：giant component 的邊根本不用過 PCIe，kron 端到端快 4.2×、hollywood 3.4×、com-Orkut 2.5×；kron／hollywood／com-Orkut 從 CPU 勝翻成 GPU 勝。只用完整 CSR、pinned 與 zero-copy 取較快者，GPU 17 勝 6 敗（23 張）；加上事先存好的 half CSR 是 22 勝 1 敗。道路、網格等低度數的圖仍應整塊複製（`figures/gpu_zc.png`） |

CPU 的數字取自 CPU 端最終版本（auto v2＋`--init-first`，`results/cpu_init1.csv`；r4-2e23／rmat22 的 ECL 版本沿用 auto v2 的數字），寫在 `gpu/summarize_gpu.py` 的 `CPU_MS`；CPU 的原始數據在 `cpu-experiments` 分支。

## 目錄

| 路徑 | 內容 |
|---|---|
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
| `third_party/ecl-cc/` | 原始 ECL-CC CUDA 程式 `ECL-CC_11.cu`、`ECLgraph.h` 與授權 `license.html`（未修改；OpenMP 版在 `cpu-experiments`） |
| `results/gpu_*.csv` | 原始實驗數據（每次量測一列，格式見 `docs/COLLAB_GPU.md`） |
| `results/gpu_summary.md` | 彙整表 |
| `results/gpu_graphs_manifest.csv` | 圖檔清單 |
| `results/logs/` | 每個實驗的 log、圖檔下載／轉檔紀錄 `graph_prep.log`、`graph_prep_newg.log` |
| `figures/` | `gpu_kernel.png`（原版 vs 抽樣）、`gpu_thresholds.png`（門檻掃描）、`gpu_time_breakdown.png`（傳輸 vs kernel）、`gpu_half.png`（只傳一半的邊）、`gpu_newg.png`（樣本外驗證：分界線 vs 實測）、`gpu_zc.png`（zero-copy vs pinned） |
| `docs/GPU_NOTES.md` | GPU 端報告：環境、方法、結果與討論、重現步驟 |
| `docs/COLLAB_GPU.md` | CPU／GPU 兩端共用的計時規則與 CSV 格式 |
| `docs/slides/` | 投影片原始檔（GPU 對照、只傳一半的邊、zero-copy 三頁，1920×1080 HTML，`<aside>` 是講稿） |

測試圖（.egr）太大不放 git（uk-2002 有 2.1 GB，超過 GitHub 單檔 100 MB 上限），以 `results/gpu_graphs_manifest.csv` 的 URL 與 md5 重建。

## 實驗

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

## 重現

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

| 項目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5090（GB202, sm_120），170 SMs，32 GB GDDR7 |
| 主機 | gpu4（2× AMD EPYC 9654），Slurm `srun -p nvidia --gres=gpu:nvidia:1` |
| 工具 | CUDA 13.4（`nvcc -O3 -arch=sm_120`），driver 595.112 |
