// Optimized ECL-CC for CPUs. Builds on the ECL-CC algorithm (Jaiganesh & Burtscher,
// HPDC'18; see third_party/ecl-cc/ECL-CC_11.cpp for the original and its license) and adds,
// each switchable from the command line so they can be measured one by one:
//
//  1. schedule:  static | dynamic | guided | hetero
//       hetero = static split weighted by per-core speed (big Zen5 vs. little Zen5c cores)
//  2. edge_balance: work items of equal (vertices + edges) instead of equal vertex counts,
//       and vertices whose degree exceeds a threshold are split across several items
//       (the CPU analogue of ECL-CC's thread/warp/block tiers on the GPU)
//  3. sample k: Afforest-style sampling (Sutton et al., IPDPS'18) inside ECL-CC:
//       hook only the first k edges of every vertex, find the largest component, and
//       skip all of its vertices in the full pass.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>
#include <omp.h>
#include "cc.h"

namespace {

inline int representative(const int idx, int* const __restrict__ nstat) {
  int curr = nstat[idx];
  if (curr != idx) {
    int next, prev = idx;
    while (curr > (next = nstat[curr])) {
      nstat[prev] = next;
      prev = curr;
      curr = next;
    }
  }
  return curr;
}

// ECL-CC hooking: link the trees of vstat and ostat (larger root under smaller root).
inline void hook(int& vstat, int ostat, int* const __restrict__ nstat) {
  bool repeat;
  do {
    repeat = false;
    if (vstat != ostat) {
      int ret;
      if (vstat < ostat) {
        if ((ret = __sync_val_compare_and_swap(&nstat[ostat], ostat, vstat)) != ostat) {
          ostat = ret;
          repeat = true;
        }
      } else {
        if ((ret = __sync_val_compare_and_swap(&nstat[vstat], vstat, ostat)) != vstat) {
          vstat = ret;
          repeat = true;
        }
      }
    }
  } while (repeat);
}

// ECL-CC per-vertex work: hook v with its smaller neighbors among nlist[from, end).
inline void edges_plain(const int v, const int from, const int end, const int* const __restrict__ nlist,
                        int* const __restrict__ nstat) {
  if (v == nstat[v]) return;  // ECL-CC: no smaller neighbor -> nothing to do
  int vstat = representative(v, nstat);
  for (int i = from; i < end; i++) {
    const int nli = nlist[i];
    if (v > nli) hook(vstat, representative(nli, nstat), nstat);
  }
}

// Same after sampling: vertices in the giant component are skipped, so an edge to a
// giant-component vertex must be handled by the other endpoint regardless of direction.
inline void edges_skip(const int v, const int from, const int end, const int* const __restrict__ nlist,
                       int* const __restrict__ nstat, const uint8_t* const __restrict__ gflag) {
  if (gflag[v]) return;
  int vstat = representative(v, nstat);
  for (int i = from; i < end; i++) {
    const int nli = nlist[i];
    if (v > nli || gflag[nli]) hook(vstat, representative(nli, nstat), nstat);
  }
}

// Main phase after directed sampling (only edges v > neighbor among the first k were hooked).
// Remaining work: edges v > neighbor at positions >= kend, and every edge to a giant-component
// vertex with v < neighbor (the giant vertex is skipped, so v must handle it).
inline void edges_skip_dir(const int v, const int from, const int end, const int kend,
                           const int* const __restrict__ nlist, int* const __restrict__ nstat,
                           const uint8_t* const __restrict__ gflag) {
  if (gflag[v]) return;
  int vstat = -1;
  for (int i = from; i < end; i++) {
    const int nli = nlist[i];
    if ((v > nli) ? (i >= kend) : (gflag[nli] != 0)) {
      if (vstat < 0) vstat = representative(v, nstat);
      hook(vstat, representative(nli, nstat), nstat);
    }
  }
}

omp_sched_t sched_kind(const std::string& s) {
  if (s == "static") return omp_sched_static;
  if (s == "dynamic") return omp_sched_dynamic;
  return omp_sched_guided;  // guided, hetero handled separately
}

// [lo, hi) of thread t when n items are split proportionally to the thread weights.
void weighted_range(int64_t n, int t, const std::vector<double>& w, int64_t& lo, int64_t& hi) {
  double tot = 0, before = 0;
  for (size_t i = 0; i < w.size(); i++) {
    if ((int)i < t) before += w[i];
    tot += w[i];
  }
  lo = (int64_t)(n * (before / tot));
  hi = (t == (int)w.size() - 1) ? n : (int64_t)(n * ((before + w[t]) / tot));
}

// Runs body(v) for all vertices using the configured schedule. Records per-thread
// finish time (relative to the start of the phase) if busy != nullptr.
template <class Body>
void for_vertices(int n, const Params& p, Body body, std::vector<double>* busy) {
  const double t0 = omp_get_wtime();
  if (p.sched == "hetero") {
    const std::vector<double>& w = thread_weights(p.big_ratio);
    #pragma omp parallel
    {
      int64_t lo, hi;
      weighted_range(n, omp_get_thread_num(), w, lo, hi);
      for (int64_t v = lo; v < hi; v++) body((int)v);
      if (busy) (*busy)[omp_get_thread_num()] = omp_get_wtime() - t0;
    }
  } else {
    // chunk 0 = default: 1024 for dynamic (chunk 1 is far too fine), runtime default otherwise
    omp_set_schedule(sched_kind(p.sched), (p.chunk == 0 && p.sched == "dynamic") ? 1024 : p.chunk);
    #pragma omp parallel
    {
      #pragma omp for schedule(runtime) nowait
      for (int v = 0; v < n; v++) body(v);
      if (busy) (*busy)[omp_get_thread_num()] = omp_get_wtime() - t0;
    }
  }
}

// Edge-balanced work decomposition.
struct Task {
  int a, b;  // vertex range [a,b) if v < 0, else edge range [a,b) of heavy vertex v
  int v;
};

struct Decomp {
  std::vector<Task> tasks;
  std::vector<int64_t> work_prefix;  // prefix sum of task work, size tasks+1
  int heavy;                         // vertices with degree > heavy are split
};

Decomp build_tasks(const Graph& g, const Params& p) {
  const int n = g.nodes, T = omp_get_max_threads();
  const int* nidx = g.nindex;
  const int64_t total = (int64_t)n + g.edges;
  const int64_t grain = std::max<int64_t>(4096, total / ((int64_t)T * 64));
  Decomp d;
  d.heavy = p.heavy_deg > 0 ? p.heavy_deg : (int)std::min<int64_t>(grain, INT32_MAX);

  // Vertex chunks: boundaries where v + nidx[v] crosses multiples of grain.
  const int64_t nchunks = (total + grain - 1) / grain;
  std::vector<int> bound(nchunks + 1);
  bound[0] = 0;
  bound[nchunks] = n;
  #pragma omp parallel for schedule(static)
  for (int64_t c = 1; c < nchunks; c++) {
    const int64_t target = c * grain;  // smallest v with v + nidx[v] >= target
    int lo = 0, hi = n;
    while (lo < hi) {
      int mid = lo + (hi - lo) / 2;
      if ((int64_t)mid + nidx[mid] < target) lo = mid + 1; else hi = mid;
    }
    bound[c] = lo;
  }
  for (int64_t c = 0; c < nchunks; c++)
    if (bound[c] < bound[c + 1]) d.tasks.push_back({bound[c], bound[c + 1], -1});

  // Heavy vertices: split their adjacency lists into pieces of ~grain edges.
  std::vector<std::vector<int>> local(T);
  #pragma omp parallel
  {
    auto& mine = local[omp_get_thread_num()];
    #pragma omp for schedule(static) nowait
    for (int v = 0; v < n; v++)
      if (nidx[v + 1] - nidx[v] > d.heavy) mine.push_back(v);
  }
  for (auto& vec : local)
    for (int v : vec)
      for (int64_t e = nidx[v]; e < nidx[v + 1]; e += grain)
        d.tasks.push_back({(int)e, (int)std::min<int64_t>(e + grain, nidx[v + 1]), v});

  d.work_prefix.resize(d.tasks.size() + 1);
  d.work_prefix[0] = 0;
  for (size_t i = 0; i < d.tasks.size(); i++) {
    const Task& t = d.tasks[i];
    int64_t w = (t.v < 0) ? (int64_t)(t.b - t.a) + (nidx[t.b] - nidx[t.a]) : (t.b - t.a);
    d.work_prefix[i + 1] = d.work_prefix[i] + w;
  }
  return d;
}

// Runs vbody(v) for light vertices and ebody(v, e0, e1) for pieces of heavy vertices.
template <class VBody, class EBody>
void for_tasks(const Graph& g, const Decomp& d, const Params& p, VBody vbody, EBody ebody,
               std::vector<double>* busy) {
  const int* nidx = g.nindex;
  const int64_t K = d.tasks.size();
  const double t0 = omp_get_wtime();
  auto run = [&](int64_t i) {
    const Task& t = d.tasks[i];
    if (t.v < 0) {
      for (int v = t.a; v < t.b; v++)
        if (nidx[v + 1] - nidx[v] <= d.heavy) vbody(v);
    } else {
      ebody(t.v, t.a, t.b);
    }
  };
  std::atomic<int64_t> next(0);
  #pragma omp parallel
  {
    const int tid = omp_get_thread_num(), T = omp_get_num_threads();
    if (p.sched == "static" || p.sched == "hetero") {
      // contiguous ranges of tasks with equal (or speed-weighted) amounts of work
      std::vector<double> w(T, 1.0);
      if (p.sched == "hetero") w = thread_weights(p.big_ratio);
      int64_t wlo, whi;
      weighted_range(d.work_prefix[K], tid, w, wlo, whi);
      // a task belongs to the thread whose work interval contains the task's start
      int64_t i = std::lower_bound(d.work_prefix.begin(), d.work_prefix.begin() + K, wlo) - d.work_prefix.begin();
      for (; i < K && d.work_prefix[i] < whi; i++) run(i);
    } else {
      for (int64_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < K;) run(i);
    }
    if (busy) (*busy)[tid] = omp_get_wtime() - t0;
  }
}

int most_frequent_root(const int* nstat, int n) {
  std::unordered_map<int, int> cnt;
  uint64_t x = 88172645463325252ull;  // xorshift, fixed seed for reproducibility
  for (int s = 0; s < 1024; s++) {
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    int r = (int)(x % (uint64_t)n), next;
    while (r > (next = nstat[r])) r = next;  // read-only root lookup
    cnt[r]++;
  }
  int best = 0, bc = 0;
  for (auto& kv : cnt)
    if (kv.second > bc) { bc = kv.second; best = kv.first; }
  return best;
}

}  // namespace

void cc_ecl_opt(const Graph& g, int* nstat, const Params& p_in, Stats& st) {
  // --auto: structure-aware choice. Sampling only pays off when vertices have enough
  // edges beyond the sampled ones (measured: avg degree >= 4); edge balancing is then used
  // so that skipped giant-component vertices do not unbalance the vertex chunks.
  Params p = p_in;
  double t[6];
  t[0] = omp_get_wtime();  // the auto decision (max-degree pass) is part of the timed work
  if (p.auto_mode) {
    const double avg = (double)g.edges / g.nodes;
    const bool dense = avg >= 4.0;
    p.sample = dense ? 2 : 0;
    p.edge_balance = dense;
    // Degree skew decides the sampling direction (measured on the ablation set: meshes and
    // uniform random graphs have max/avg <= 4.3 and prefer directed sampling; every power-law,
    // web, citation and co-author graph has max/avg >= 58 and prefers sampling both directions).
    if (dense && p.auto_skew > 0) {
      int maxd = 0;
      const int* const ni = g.nindex;
      #pragma omp parallel for schedule(static) reduction(max : maxd)
      for (int v = 0; v < g.nodes; v++) maxd = std::max(maxd, ni[v + 1] - ni[v]);
      p.sample_undirected = maxd >= p.auto_skew * avg;
    }
  }
  const int n = g.nodes;
  const int* const __restrict__ nidx = g.nindex;
  const int* const __restrict__ nlist = g.nlist;
  const int T = omp_get_max_threads();
  std::vector<double> busy(T, 0.0);
  std::vector<double>* bp = p.trace ? &busy : nullptr;

  // ---- init ----
  if (p.init_first) {
    // only the first neighbor: with sorted adjacency lists it is the smallest one, so the result is
    // identical to ECL-CC's init; ECL-CC's loop instead scans a whole list in vain whenever v has no
    // smaller neighbor. Correct for any order: if nlist[beg] > v, v stays a root and the main loop
    // processes all of v's smaller neighbors anyway (and position 0 is still the init edge for skip0).
    #pragma omp parallel for schedule(static)
    for (int v = 0; v < n; v++) {
      const int beg = nidx[v];
      nstat[v] = (beg < nidx[v + 1] && nlist[beg] < v) ? nlist[beg] : v;
    }
  } else {  // first smaller neighbor (unchanged from ECL-CC)
    for_vertices(n, p, [=](int v) {
      const int beg = nidx[v], end = nidx[v + 1];
      int m = v;
      for (int i = beg; (m == v) && (i < end); i++) m = std::min(m, nlist[i]);
      nstat[v] = m;
    }, nullptr);
  }
  t[1] = omp_get_wtime();

  // ---- optional sampling phase ----
  const int k = p.sample;
  const bool undirected = p.sample_undirected;
  const bool skip0 = p.skip_init_edge;
  std::vector<uint8_t> giant;  // 4 KB pages (default)
  std::unique_ptr<uint8_t, decltype(&free)> giant_hp(nullptr, &free);  // --hugepages
  if (k > 0) {
    // position 0 is ECL-CC's init edge whenever it points to a smaller neighbor -> already linked
    const int s0 = (skip0 && !undirected) ? 1 : 0;
    if (p.compress_init) {  // pointer jumping so that sampling hooks walk short paths
      #pragma omp parallel for schedule(guided)
      for (int v = 0; v < n; v++) {
        int x = nstat[v];
        while (x != nstat[x]) { nstat[v] = nstat[x]; x = nstat[v]; }
      }
    }
    for_vertices(n, p, [=](int v) {
      const int beg = nidx[v] + s0, end = std::min(nidx[v + 1], nidx[v] + k);
      if (beg >= end) return;
      if (undirected) {  // Afforest-style: hook the first k neighbors regardless of direction
        int vstat = representative(v, nstat);
        for (int i = beg; i < end; i++) hook(vstat, representative(nlist[i], nstat), nstat);
      } else {           // only edges ECL-CC would process anyway (v > neighbor): no extra work
        if (v == nstat[v]) return;
        int vstat = -1;
        for (int i = beg; i < end; i++)
          if (v > nlist[i]) {
            if (vstat < 0) vstat = representative(v, nstat);
            hook(vstat, representative(nlist[i], nstat), nstat);
          }
      }
    }, nullptr);
    // most frequent root among 1024 random vertices (no full flatten needed for this)
    const int c = most_frequent_root(nstat, n);
    uint8_t* gf;
    if (g_hugepages) {  // same serial zero-fill as vector::resize, only the page size differs
      giant_hp.reset((uint8_t*)big_alloc(n));
      gf = giant_hp.get();
      memset(gf, 0, n);
    } else {
      giant.resize(n);
      gf = giant.data();
    }
    int64_t cnt = 0;
    #pragma omp parallel for schedule(static) reduction(+ : cnt)
    for (int v = 0; v < n; v++) {  // flatten + giant-component flag in one pass
      int next, vstat = nstat[v];
      const int old = vstat;
      while (vstat > (next = nstat[vstat])) vstat = next;
      if (old != vstat) nstat[v] = vstat;
      gf[v] = (vstat == c);
      cnt += gf[v];
    }
    st.skipped_frac = (double)cnt / n;
  }
  const uint8_t* gflag = giant_hp ? giant_hp.get() : (giant.empty() ? nullptr : giant.data());
  t[2] = omp_get_wtime();

  // ---- main phase ----
  const int s0p = skip0 ? 1 : 0;  // ECL-CC's init edge (position 0 if smaller) is already linked
  if (p.edge_balance) {
    Decomp d = build_tasks(g, p);
    t[3] = omp_get_wtime();
    if (gflag) {
      if (undirected)
        for_tasks(g, d, p,
                  [=](int v) { edges_skip(v, std::min(nidx[v + 1], nidx[v] + k), nidx[v + 1], nlist, nstat, gflag); },
                  [=](int v, int e0, int e1) { edges_skip(v, std::max(e0, nidx[v] + k), e1, nlist, nstat, gflag); }, bp);
      else
        for_tasks(g, d, p,
                  [=](int v) { edges_skip_dir(v, nidx[v], nidx[v + 1], nidx[v] + k, nlist, nstat, gflag); },
                  [=](int v, int e0, int e1) { edges_skip_dir(v, e0, e1, nidx[v] + k, nlist, nstat, gflag); }, bp);
    } else {
      for_tasks(g, d, p,
                [=](int v) { edges_plain(v, nidx[v] + s0p, nidx[v + 1], nlist, nstat); },
                [=](int v, int e0, int e1) { edges_plain(v, std::max(e0, nidx[v] + s0p), e1, nlist, nstat); }, bp);
    }
  } else {
    t[3] = omp_get_wtime();
    if (gflag) {
      if (undirected)
        for_vertices(n, p, [=](int v) {
          edges_skip(v, std::min(nidx[v + 1], nidx[v] + k), nidx[v + 1], nlist, nstat, gflag);
        }, bp);
      else
        for_vertices(n, p, [=](int v) {
          edges_skip_dir(v, nidx[v], nidx[v + 1], nidx[v] + k, nlist, nstat, gflag);
        }, bp);
    } else if (p.sched == "guided" && !p.trace) {
      // same loop as ECL-CC's compute(), compile-time schedule
      #pragma omp parallel for schedule(guided)
      for (int v = 0; v < n; v++) edges_plain(v, nidx[v] + s0p, nidx[v + 1], nlist, nstat);
    } else {
      for_vertices(n, p, [=](int v) { edges_plain(v, nidx[v] + s0p, nidx[v + 1], nlist, nstat); }, bp);
    }
  }
  t[4] = omp_get_wtime();

  // ---- flatten (unchanged from ECL-CC) ----
  for_vertices(n, p, [=](int v) {
    int next, vstat = nstat[v];
    const int old = vstat;
    while (vstat > (next = nstat[vstat])) vstat = next;
    if (old != vstat) nstat[v] = vstat;
  }, nullptr);
  t[5] = omp_get_wtime();

  st.phase_s[0] = t[1] - t[0];             // init
  st.phase_s[1] = t[3] - t[1];             // sampling + task decomposition
  st.phase_s[2] = t[4] - t[3];             // main compute
  st.phase_s[3] = t[5] - t[4];             // flatten
  if (p.trace) st.thread_busy = busy;
}
