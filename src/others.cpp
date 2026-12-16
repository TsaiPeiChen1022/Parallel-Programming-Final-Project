// Reference and comparison algorithms. All produce label[v] = min vertex ID in v's component.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <sched.h>
#include <unordered_map>
#include <vector>
#include <omp.h>
#include "cc.h"

// ----------------------------------------------------------------------------
// Serial union-find (path halving, smaller root wins). Also used as the reference.
// ----------------------------------------------------------------------------
static inline int uf_find(int* p, int x) {
  while (p[x] != x) {
    p[x] = p[p[x]];
    x = p[x];
  }
  return x;
}

void cc_uf_serial(const Graph& g, int* p, const Params&, Stats&) {
  const int n = g.nodes;
  for (int v = 0; v < n; v++) p[v] = v;
  for (int v = 0; v < n; v++)
    for (int i = g.nindex[v]; i < g.nindex[v + 1]; i++) {
      const int u = g.nlist[i];
      if (u >= v) continue;  // each undirected edge once
      int a = uf_find(p, v), b = uf_find(p, u);
      if (a == b) continue;
      if (a < b) p[b] = a; else p[a] = b;
    }
  for (int v = 0; v < n; v++) p[v] = uf_find(p, v);
}

// ----------------------------------------------------------------------------
// Serial BFS. Sweeping v in increasing order means each BFS starts at the
// smallest vertex of its component.
// ----------------------------------------------------------------------------
void cc_bfs_serial(const Graph& g, int* label, const Params&, Stats&) {
  const int n = g.nodes;
  std::vector<int> q(n);
  for (int v = 0; v < n; v++) label[v] = -1;
  for (int s = 0; s < n; s++) {
    if (label[s] >= 0) continue;
    int head = 0, tail = 0;
    q[tail++] = s;
    label[s] = s;
    while (head < tail) {
      const int u = q[head++];
      for (int i = g.nindex[u]; i < g.nindex[u + 1]; i++) {
        const int w = g.nlist[i];
        if (label[w] < 0) { label[w] = s; q[tail++] = w; }
      }
    }
  }
}

// ----------------------------------------------------------------------------
// Afforest (Sutton, Ben-Nun, Barak, IPDPS'18), following the GAP benchmark
// suite implementation for undirected graphs.
// ----------------------------------------------------------------------------
static inline void aff_link(int u, int v, int* comp) {
  int p1 = comp[u], p2 = comp[v];
  while (p1 != p2) {
    const int high = std::max(p1, p2), low = std::min(p1, p2);
    const int p_high = comp[high];
    if (p_high == low) break;
    if (p_high == high && __sync_bool_compare_and_swap(&comp[high], high, low)) break;
    p1 = comp[comp[high]];
    p2 = comp[low];
  }
}

static void aff_compress(int n, int* comp) {
  #pragma omp parallel for schedule(dynamic, 16384)
  for (int v = 0; v < n; v++)
    while (comp[v] != comp[comp[v]]) comp[v] = comp[comp[v]];
}

static int aff_sample(const int* comp, int n) {
  std::unordered_map<int, int> cnt;
  uint64_t x = 88172645463325252ull;
  for (int s = 0; s < 1024; s++) {
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    cnt[comp[x % (uint64_t)n]]++;
  }
  int best = comp[0], bc = 0;
  for (auto& kv : cnt) if (kv.second > bc) { bc = kv.second; best = kv.first; }
  return best;
}

void cc_afforest(const Graph& g, int* comp, const Params& p, Stats& st) {
  const int n = g.nodes, R = p.afforest_rounds;
  const int* nidx = g.nindex;
  const int* nlist = g.nlist;
  double t0 = omp_get_wtime();
  #pragma omp parallel for schedule(static)
  for (int v = 0; v < n; v++) comp[v] = v;
  for (int r = 0; r < R; r++) {
    #pragma omp parallel for schedule(dynamic, 16384)
    for (int u = 0; u < n; u++)
      if (r < nidx[u + 1] - nidx[u]) aff_link(u, nlist[nidx[u] + r], comp);
    aff_compress(n, comp);
  }
  const int c = aff_sample(comp, n);
  double t1 = omp_get_wtime();
  int64_t skipped = 0;
  #pragma omp parallel for schedule(dynamic, 16384) reduction(+ : skipped)
  for (int u = 0; u < n; u++) {
    if (comp[u] == c) { skipped++; continue; }
    for (int i = nidx[u] + R; i < nidx[u + 1]; i++) aff_link(u, nlist[i], comp);
  }
  double t2 = omp_get_wtime();
  aff_compress(n, comp);
  double t3 = omp_get_wtime();
  st.skipped_frac = (double)skipped / n;
  st.phase_s[0] = t1 - t0;
  st.phase_s[1] = t2 - t1;
  st.phase_s[2] = t3 - t2;
}

// ----------------------------------------------------------------------------
// Label propagation (push-based, frontier-driven, asynchronous atomic-min).
// Rounds grow with the graph diameter -> intentionally included as the
// "naive" parallel baseline.
// ----------------------------------------------------------------------------
void cc_label_prop(const Graph& g, int* label, const Params& p, Stats& st) {
  const int n = g.nodes;
  const int* nidx = g.nindex;
  const int* nlist = g.nlist;
  std::vector<uint8_t> cur(n, 1), nxt(n, 0);
  #pragma omp parallel for schedule(static)
  for (int v = 0; v < n; v++) label[v] = v;
  const double t0 = omp_get_wtime();
  int rounds = 0;
  bool changed = true;
  while (changed) {
    changed = false;
    rounds++;
    #pragma omp parallel for schedule(dynamic, 1024) reduction(|| : changed)
    for (int v = 0; v < n; v++) {
      if (!cur[v]) continue;
      cur[v] = 0;
      const int l = label[v];
      for (int i = nidx[v]; i < nidx[v + 1]; i++) {
        const int u = nlist[i];
        int old = label[u];
        while (l < old) {
          if (__sync_bool_compare_and_swap(&label[u], old, l)) {
            nxt[u] = 1;
            changed = true;
            break;
          }
          old = label[u];
        }
      }
    }
    std::swap(cur, nxt);
    if (p.time_limit > 0 && omp_get_wtime() - t0 > p.time_limit) {
      st.timed_out = true;
      break;
    }
  }
  st.iterations = rounds;
}

// ----------------------------------------------------------------------------
// Shiloach-Vishkin style hook + shortcut (as in the GAP benchmark suite).
// ----------------------------------------------------------------------------
void cc_sv(const Graph& g, int* comp, const Params& p, Stats& st) {
  const int n = g.nodes;
  const int* nidx = g.nindex;
  const int* nlist = g.nlist;
  #pragma omp parallel for schedule(static)
  for (int v = 0; v < n; v++) comp[v] = v;
  const double t0 = omp_get_wtime();
  bool change = true;
  int rounds = 0;
  while (change) {
    change = false;
    rounds++;
    #pragma omp parallel for schedule(dynamic, 16384) reduction(|| : change)
    for (int u = 0; u < n; u++) {
      for (int i = nidx[u]; i < nidx[u + 1]; i++) {
        const int v = nlist[i];
        const int cu = comp[u], cv = comp[v];
        if (cu == cv) continue;
        const int hi = std::max(cu, cv), lo = std::min(cu, cv);
        if (hi == comp[hi]) {
          change = true;
          comp[hi] = lo;
        }
      }
    }
    #pragma omp parallel for schedule(dynamic, 16384)
    for (int v = 0; v < n; v++)
      while (comp[v] != comp[comp[v]]) comp[v] = comp[comp[v]];
    if (p.time_limit > 0 && omp_get_wtime() - t0 > p.time_limit) {
      st.timed_out = true;
      break;
    }
  }
  st.iterations = rounds;
}

// ----------------------------------------------------------------------------
// Per-thread speed weights for the "hetero" schedule. Each OpenMP thread looks
// up the max frequency of the core it runs on (threads must be pinned, e.g.
// OMP_PROC_BIND=close OMP_PLACES=cores). With big_ratio > 0, cores faster than
// the slowest one get weight big_ratio instead of the frequency ratio.
// ----------------------------------------------------------------------------
static long core_max_khz(int cpu) {
  char path[128];
  snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
  FILE* f = fopen(path, "r");
  long khz = 0;
  if (f) {
    if (fscanf(f, "%ld", &khz) != 1) khz = 0;
    fclose(f);
  }
  return khz > 0 ? khz : 1;
}

const std::vector<double>& thread_weights(double big_ratio) {
  static std::vector<double> w;
  static double cached_ratio = -1;
  const int T = omp_get_max_threads();
  if ((int)w.size() == T && cached_ratio == big_ratio) return w;
  std::vector<long> khz(T);
  #pragma omp parallel
  khz[omp_get_thread_num()] = core_max_khz(sched_getcpu());
  const long mn = *std::min_element(khz.begin(), khz.end());
  w.assign(T, 1.0);
  for (int t = 0; t < T; t++) {
    if (big_ratio > 0) w[t] = (khz[t] > mn * 1.1) ? big_ratio : 1.0;
    else w[t] = (double)khz[t] / mn;
  }
  cached_ratio = big_ratio;
  return w;
}
