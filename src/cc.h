// Shared declarations for the connected-components benchmark (CPU side).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

// CSR graph, same layout as ECLgraph (.egr): undirected, each edge stored twice.
struct Graph {
  int nodes = 0;
  int edges = 0;
  int* nindex = nullptr;  // size nodes+1
  int* nlist = nullptr;   // size edges
};

// Tunables shared by all algorithms. Not every algorithm uses every field.
struct Params {
  std::string sched = "guided";  // static | dynamic | guided | hetero  (ecl-opt)
  int chunk = 0;                 // OpenMP chunk size (0 = runtime default)
  bool edge_balance = false;     // ecl-opt: edge-balanced chunks + split heavy vertices
  int heavy_deg = 0;             // ecl-opt: heavy-vertex threshold (0 = auto)
  int sample = 0;                // ecl-opt: sampling rounds (Afforest-style), 0 = off
  bool skip_init_edge = true;     // ecl-opt: do not re-process ECL-CC's init edge
  bool auto_mode = false;         // ecl-opt: pick sampling/edge-balancing from the average degree
  bool init_first = false;       // ecl-opt: init looks only at the first neighbor (O(1) per vertex)
  bool compress_init = false;     // ecl-opt: compress the init forest before sampling
  bool sample_undirected = false; // ecl-opt: sample first k edges in both directions (Afforest-like)
  double auto_skew = 16.0;        // ecl-opt --auto: max/avg degree >= this -> undirected sampling (<= 0: off, v1 rule)
  int afforest_rounds = 2;       // afforest: neighbor rounds
  double big_ratio = 0.0;        // hetero: speed ratio big/little core (0 = from cpufreq)
  bool trace = false;            // record per-thread busy time of the main phase
  double time_limit = 0;         // label-prop / SV: give up after this many seconds (0 = none)
};

// Per-run statistics filled by an algorithm (optional).
struct Stats {
  int iterations = 0;              // label-prop / SV rounds
  double phase_s[4] = {0, 0, 0, 0};  // phase breakdown (algorithm-specific)
  std::vector<double> thread_busy;   // per-thread busy time of the main phase
  double skipped_frac = 0;           // ecl-opt sampling: fraction of vertices skipped
  bool timed_out = false;
};

using CCFunc = void (*)(const Graph&, int* label, const Params&, Stats&);

// Algorithms. All write label[v] = smallest vertex ID of v's component.
void cc_uf_serial(const Graph&, int*, const Params&, Stats&);
void cc_bfs_serial(const Graph&, int*, const Params&, Stats&);
void cc_ecl_baseline(const Graph&, int*, const Params&, Stats&);   // original ECL-CC OpenMP
void cc_ecl_opt(const Graph&, int*, const Params&, Stats&);        // our optimized ECL-CC
void cc_afforest(const Graph&, int*, const Params&, Stats&);       // Sutton et al. 2018
void cc_label_prop(const Graph&, int*, const Params&, Stats&);     // frontier min-label propagation
void cc_sv(const Graph&, int*, const Params&, Stats&);             // Shiloach-Vishkin (hook + shortcut)

// Thread -> relative speed weight (1.0 for the slowest core type); filled once before timing.
const std::vector<double>& thread_weights(double big_ratio);

// Large arrays (graph_io.cpp). With --hugepages, big_alloc returns 2 MB-aligned memory marked
// madvise(MADV_HUGEPAGE) so that transparent huge pages back it (the node's THP mode is "madvise").
// Memory from big_alloc is released with free().
extern bool g_hugepages;
void* big_alloc(size_t bytes);
long anon_huge_kb();  // AnonHugePages of this process (from /proc/self/smaps_rollup), -1 if unknown

// Graph utilities (graph_io.cpp)
Graph read_egr(const char* path);
void write_egr(const Graph& g, const char* path);
void free_graph(Graph& g);
Graph reorder_graph(const Graph& g, const std::string& how, unsigned seed);  // random|degree|bfs
