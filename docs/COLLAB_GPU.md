# CPU ↔ GPU 協作說明（Connected Components 期末專題）

這份文件讓 CPU 端（課程叢集 nova）和 GPU 端（另一台 server）的實驗數據可以放在同一張圖比較。
兩邊都照這裡的規則跑，結果 CSV 直接合併即可。

## 1. 分工

| 端 | 負責 | 主機 |
|---|---|---|
| CPU | ECL-CC OpenMP baseline、CPU 優化版本（排程、edge-balanced、Afforest-style sampling 等）、大小核（Zen5 / Zen5c）異質排程實驗、串列參考解 | nova 叢集（AMD Ryzen AI 7 350：4× Zen5 @5.1GHz + 4× Zen5c @3.5GHz，30 GB，無 NVIDIA GPU） |
| GPU | ECL-CC CUDA baseline（`ECL-CC_11.cu`）、GPU 端優化版本與分析 | GPU server |

## 2. 原始碼與資料

- ECL-CC：https://userweb.cs.txstate.edu/~burtscher/research/ECL-CC/
  - `ECL-CC_11.cu`（GPU）、`ECL-CC_11.cpp`（OpenMP）、`ECLgraph.h`
  - 授權：學術／研究用途可使用，須保留 copyright 註解（見 `license.html`）。
- 測試圖：https://userweb.cs.txstate.edu/~burtscher/research/ECLgraph/
  - 下載：`curl -fLO https://userweb.cs.txstate.edu/~burtscher/research/ECLgraph/<name>.egr`

### 共用測試圖清單

**主要比較集（兩邊都必跑）**：涵蓋格網、道路、網頁、社群、引用、隨機、Kronecker 等結構。

| graph | 類型 | nodes | edges | 特性 |
|---|---|---|---|---|
| 2d-2e20.sym | grid | 1.05M | 4.19M | 均勻低度數、大直徑 |
| USA-road-d.USA | road map | 23.9M | 57.7M | 極大直徑、低度數 |
| europe_osm | road map | 50.9M | 108.1M | 最大的圖（點數）、低度數 |
| delaunay_n24 | triangulation | 16.8M | 100.7M | 均勻度數 |
| r4-2e23.sym | random | 8.39M | 67.1M | 均勻隨機、局部性差 |
| rmat22.sym | RMAT | 4.19M | 65.7M | power-law |
| kron_g500-logn21 | Kronecker | 2.10M | 182.1M | 極度 skewed、超高 max degree |
| soc-LiveJournal1 | social | 4.85M | 85.7M | power-law、一個巨大元件 |
| in-2004 | web | 1.38M | 27.2M | web 圖、局部性佳 |
| uk-2002 | web | 18.5M | 523.6M | 最大的圖（邊數），2.1 GB |
| cit-Patents | citation | 3.77M | 33.0M | |
| as-skitter | internet | 1.70M | 22.2M | |

**小圖（只用於正確性檢查／快速測試）**：internet、rmat16.sym、USA-road-d.NY、citationCiteseer、amazon0601、coPapersDBLP。

> 若 GPU 記憶體不足以放 uk-2002（約 4.2 GB 含工作陣列），在 CSV 的 `note` 欄註明 `skipped:oom`。

### .egr 格式（binary CSR，little-endian int32）

```
int32 nodes
int32 edges            // 有向邊數（無向圖每條邊存兩次）
int32 nindex[nodes+1]  // CSR offsets
int32 nlist[edges]     // 鄰居 ID
int32 eweight[edges]   // 可選，CC 用不到
```
直接用 `ECLgraph.h` 的 `readECLgraph()` 讀即可。

## 3. 計時規則

- **計時範圍**：只算演算法本身（ECL-CC 的 init + compute + flatten）。
  - 不含：讀檔、驗證、記憶體配置。
  - GPU：**不含** H2D/D2H 傳輸（另外量，寫在 `transfer_s` 欄），用 `cudaEventRecord` 或 `cudaDeviceSynchronize` + wall clock；與原始 ECL-CC 的計時方式一致。
- **重複次數**：1 次 warm-up（不記錄）＋ 5 次正式量測，每次都重新初始化 label 陣列。CSV 每次量測寫一列，彙整時取 **median**。
- **正確性**：每個版本的結果都要通過檢查。兩種擇一：
  1. 原始 ECL-CC 的 `verify`（相鄰點同元件、元件 ID 唯一）；或
  2. 與參考解比對：把 label 正規化成「元件內最小 vertex ID」後逐點比對。ECL-CC 本身的輸出已經是這個形式。
- 每張圖的元件數（`ncc`）兩邊應一致，可作為交叉檢查。

## 4. 結果 CSV 格式

檔名：`results/<platform>_<experiment>.csv`，例如 `results/gpu_baseline.csv`、`results/cpu_sched.csv`。

```
platform,device,impl,variant,graph,nodes,edges,threads,run,time_s,transfer_s,ncc,verified,note
```

| 欄位 | 說明 | 範例 |
|---|---|---|
| platform | `cpu` 或 `gpu` | gpu |
| device | 硬體名稱 | `RTX 4090`、`Ryzen-AI-7-350-mixed` |
| impl | 演算法 | `ecl-cc`、`afforest`、`label-prop`、`sv`、`uf-serial` |
| variant | 版本／參數（自由字串，不要有逗號） | `baseline`、`guided`、`edgebal`、`sample2` |
| graph | 圖名（不含 `.egr`） | soc-LiveJournal1 |
| nodes, edges | 圖大小 | 4847571, 85702474 |
| threads | CPU 執行緒數；GPU 填 `threads per block`（或 0） | 8 |
| run | 第幾次正式量測（1..5） | 3 |
| time_s | 計算時間（秒） | 0.01234 |
| transfer_s | GPU 傳輸時間；CPU 填 0 | 0.0451 |
| ncc | 元件數 | 1 |
| verified | `1` 通過 / `0` 失敗 | 1 |
| note | 備註 | `skipped:oom` |

吞吐量統一算 **Medges/s = edges / time_s / 1e6**（畫圖時再算，不寫進 CSV）。

## 5. 建議的 GPU 端研究方向（供參考）

- baseline：原始 `ECL-CC_11.cu` 在上述 12 張圖的時間與吞吐量。
- 三層工作分配（thread / warp / block，門檻 16 與 352）的門檻敏感度，特別是 kron_g500（max degree 極大）。
- Afforest-style sampling（先處理每點前 k 條邊、找出巨大元件後略過）在 GPU 上的效果，CPU 端也會做同一個想法，可以直接對照。
- 傳輸成本：計算時間 vs. H2D 時間，說明「什麼規模下 GPU 才划算」。

## 6. 最後彙整

CPU 端會提供 `scripts/plot_*.py`，讀 `results/*.csv` 自動產生比較圖（CPU vs GPU、各版本 speedup、各圖結構的吞吐量）。GPU 端只要把 CSV 放進 `results/`（或貼回來）即可。
