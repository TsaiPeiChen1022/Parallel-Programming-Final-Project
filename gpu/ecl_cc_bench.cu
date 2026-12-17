/*
GPU benchmark driver for ECL-CC (Connected Components), following COLLAB_GPU.md.

The kernels below (init, representative, compute1, compute2, compute3, flatten)
are taken unchanged from ECL-CC_11.cu, except that ThreadsPerBlock and the
thread/warp/block degree thresholds (16 / 352) are compile-time macros so the
same file can be used for the threshold-sensitivity study.

Original copyright notice of ECL-CC_11.cu:

Copyright (c) 2017-2020, Texas State University. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

   * Redistributions of source code must retain the above copyright
     notice, this list of conditions and the following disclaimer.
   * Redistributions in binary form must reproduce the above copyright
     notice, this list of conditions and the following disclaimer in the
     documentation and/or other materials provided with the distribution.
   * Neither the name of Texas State University nor the names of its
     contributors may be used to endorse or promote products derived from
     this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL TEXAS STATE UNIVERSITY BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

Authors: Jayadharini Jaiganesh and Martin Burtscher
URL: https://userweb.cs.txstate.edu/~burtscher/research/ECL-CC/
Publication: Jayadharini Jaiganesh and Martin Burtscher. A High-Performance
Connected Components Implementation for GPUs. HPDC 2018, pp. 92-104.
*/

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <omp.h>
#include <cuda_runtime.h>
#include "ECLgraph.h"

#ifndef TPB
#define TPB 256
#endif
#ifndef T_LOW
#define T_LOW 16      // deg <= T_LOW: thread granularity
#endif
#ifndef T_HIGH
#define T_HIGH 352    // T_LOW < deg <= T_HIGH: warp; above: block
#endif

static const int ThreadsPerBlock = TPB;
static const int warpsize = 32;

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)

static __device__ int topL, posL, topH, posH;

/* initialize with first smaller neighbor ID */
static __global__ __launch_bounds__(ThreadsPerBlock, 2048 / ThreadsPerBlock)
void init(const int nodes, const int* const __restrict__ nidx, const int* const __restrict__ nlist, int* const __restrict__ nstat)
{
  const int from = threadIdx.x + blockIdx.x * ThreadsPerBlock;
  const int incr = gridDim.x * ThreadsPerBlock;
  for (int v = from; v < nodes; v += incr) {
    const int beg = nidx[v];
    const int end = nidx[v + 1];
    int m = v;
    int i = beg;
    while ((m == v) && (i < end)) {
      m = min(m, nlist[i]);
      i++;
    }
    nstat[v] = m;
  }
  if (from == 0) {topL = 0; posL = 0; topH = nodes - 1; posH = nodes - 1;}
}

/* intermediate pointer jumping */
static inline __device__ int representative(const int idx, int* const __restrict__ nstat)
{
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

/* hook two trees (shared by all three granularities) */
static inline __device__ void hook(int vstat, int ostat, int* const __restrict__ nstat)
{
  bool repeat;
  do {
    repeat = false;
    if (vstat != ostat) {
      int ret;
      if (vstat < ostat) {
        if ((ret = atomicCAS(&nstat[ostat], ostat, vstat)) != ostat) {
          ostat = ret;
          repeat = true;
        }
      } else {
        if ((ret = atomicCAS(&nstat[vstat], vstat, ostat)) != vstat) {
          vstat = ret;
          repeat = true;
        }
      }
    }
  } while (repeat);
}

/* Which edges (v, nlist[i]) the main phase must process.
   Plain ECL-CC: only u < v (each undirected edge once).
   Sampled (Afforest-style, same rule as the CPU side): positions [0,k) were already
   handled by init/sampling, vertices in the giant component are skipped, and an edge
   to a giant-component vertex must be handled by the non-giant endpoint.
   HALF (lower-triangle CSR, only u < v is stored, every edge exactly once): a giant vertex
   can no longer be skipped, because its edges to non-giant vertices exist only in its own
   list. Rule: giant v -> process u iff u is not giant; other v -> pos >= k or u is giant. */
template <bool SAMPLE, bool HALF>
static __device__ __forceinline__ bool take_edge(const int v, const int u, const int pos, const int k, const unsigned char* const __restrict__ gflag, const bool gv)
{
  if (SAMPLE && HALF) return gv ? !gflag[u] : ((pos >= k) || gflag[u]);
  if (SAMPLE) return ((u < v) && (pos >= k)) || gflag[u];
  return v > u;
}

/* process low-degree vertices at thread granularity and fill worklists */
template <bool SAMPLE, bool HALF>
static __global__ __launch_bounds__(ThreadsPerBlock, 2048 / ThreadsPerBlock)
void compute1(const int nodes, const int* const __restrict__ nidx, const int* const __restrict__ nlist, int* const __restrict__ nstat, int* const __restrict__ wl,
              const int k, const unsigned char* const __restrict__ gflag)
{
  const int from = threadIdx.x + blockIdx.x * ThreadsPerBlock;
  const int incr = gridDim.x * ThreadsPerBlock;
  for (int v = from; v < nodes; v += incr) {
    // plain: a vertex whose init label is itself has no smaller neighbour -> nothing to do
    // sampled: skip giant-component vertices; others must be visited (edges to giant)
    // half + sampled: every vertex with a non-empty lower list must be visited
    if (SAMPLE ? (HALF || !gflag[v]) : (v != nstat[v])) {
      const bool gv = (SAMPLE && HALF) ? (bool)gflag[v] : false;
      const int beg = nidx[v];
      const int end = nidx[v + 1];
      int deg = end - beg;
      if (deg > T_LOW) {
        int idx;
        if (deg <= T_HIGH) {
          idx = atomicAdd(&topL, 1);
        } else {
          idx = atomicAdd(&topH, -1);
        }
        wl[idx] = v;
      } else {
        int vstat = representative(v, nstat);
        for (int i = beg; i < end; i++) {
          const int nli = nlist[i];
          if (take_edge<SAMPLE, HALF>(v, nli, i - beg, k, gflag, gv)) {
            int ostat = representative(nli, nstat);
            hook(vstat, ostat, nstat);
          }
        }
      }
    }
  }
}

/* process medium-degree vertices at warp granularity */
template <bool SAMPLE, bool HALF>
static __global__ __launch_bounds__(ThreadsPerBlock, 2048 / ThreadsPerBlock)
void compute2(const int nodes, const int* const __restrict__ nidx, const int* const __restrict__ nlist, int* const __restrict__ nstat, const int* const __restrict__ wl,
              const int k, const unsigned char* const __restrict__ gflag)
{
  const int lane = threadIdx.x % warpsize;
  int idx;
  if (lane == 0) idx = atomicAdd(&posL, 1);
  idx = __shfl_sync(0xffffffff, idx, 0);
  while (idx < topL) {
    const int v = wl[idx];
    int vstat = representative(v, nstat);
    const int beg = nidx[v];
    const bool gv = (SAMPLE && HALF) ? (bool)gflag[v] : false;
    for (int i = beg + lane; i < nidx[v + 1]; i += warpsize) {
      const int nli = nlist[i];
      if (take_edge<SAMPLE, HALF>(v, nli, i - beg, k, gflag, gv)) {
        int ostat = representative(nli, nstat);
        hook(vstat, ostat, nstat);
      }
    }
    if (lane == 0) idx = atomicAdd(&posL, 1);
    idx = __shfl_sync(0xffffffff, idx, 0);
  }
}

/* process high-degree vertices at block granularity */
template <bool SAMPLE, bool HALF>
static __global__ __launch_bounds__(ThreadsPerBlock, 2048 / ThreadsPerBlock)
void compute3(const int nodes, const int* const __restrict__ nidx, const int* const __restrict__ nlist, int* const __restrict__ nstat, const int* const __restrict__ wl,
              const int k, const unsigned char* const __restrict__ gflag)
{
  __shared__ int vB;
  if (threadIdx.x == 0) {
    const int idx = atomicAdd(&posH, -1);
    vB = (idx > topH) ? wl[idx] : -1;
  }
  __syncthreads();
  while (vB >= 0) {
    const int v = vB;
    __syncthreads();
    int vstat = representative(v, nstat);
    const int beg = nidx[v];
    const bool gv = (SAMPLE && HALF) ? (bool)gflag[v] : false;
    for (int i = beg + threadIdx.x; i < nidx[v + 1]; i += ThreadsPerBlock) {
      const int nli = nlist[i];
      if (take_edge<SAMPLE, HALF>(v, nli, i - beg, k, gflag, gv)) {
        int ostat = representative(nli, nstat);
        hook(vstat, ostat, nstat);
      }
    }
    if (threadIdx.x == 0) {
      const int idx = atomicAdd(&posH, -1);
      vB = (idx > topH) ? wl[idx] : -1;
    }
    __syncthreads();
  }
}

/* link all vertices to sink */
static __global__ __launch_bounds__(ThreadsPerBlock, 2048 / ThreadsPerBlock)
void flatten(const int nodes, const int* const __restrict__ nidx, const int* const __restrict__ nlist, int* const __restrict__ nstat)
{
  const int from = threadIdx.x + blockIdx.x * ThreadsPerBlock;
  const int incr = gridDim.x * ThreadsPerBlock;
  for (int v = from; v < nodes; v += incr) {
    int next, vstat = nstat[v];
    const int old = vstat;
    while (vstat > (next = nstat[vstat])) {
      vstat = next;
    }
    if (old != vstat) nstat[v] = vstat;
  }
}

/* ---------------- Afforest-style sampling (aligned with CPU side) ---------------- */

/* hook a few leading edges of every vertex.
   directed (both=0): positions [1,k) with u < v (position 0 is covered by init)
   both     (both=1): positions [0,k), any direction */
static __global__ __launch_bounds__(ThreadsPerBlock, 2048 / ThreadsPerBlock)
void sample_edges(const int nodes, const int* const __restrict__ nidx, const int* const __restrict__ nlist, int* const __restrict__ nstat, const int k, const int both)
{
  const int from = threadIdx.x + blockIdx.x * ThreadsPerBlock;
  const int incr = gridDim.x * ThreadsPerBlock;
  for (int v = from; v < nodes; v += incr) {
    const int beg = nidx[v];
    const int end = min(nidx[v + 1], beg + k);
    for (int i = beg + (both ? 0 : 1); i < end; i++) {
      const int u = nlist[i];
      if (both ? (u != v) : (u < v)) {
        hook(representative(v, nstat), representative(u, nstat), nstat);
      }
    }
  }
}

static __device__ int gC;

/* most frequent root among the 1024 sampled vertices (labels are flat after flatten) */
static __global__ void find_giant(const int* const __restrict__ nstat, const int* const __restrict__ samples)
{
  __shared__ int val[1024];
  __shared__ int bestc[1024], bestv[1024];
  const int t = threadIdx.x;
  val[t] = nstat[samples[t]];
  __syncthreads();
  const int my = val[t];
  int c = 0;
  for (int j = 0; j < 1024; j++) c += (val[j] == my);
  bestc[t] = c; bestv[t] = my;
  __syncthreads();
  for (int s = 512; s > 0; s >>= 1) {
    if (t < s) {
      if (bestc[t + s] > bestc[t] || (bestc[t + s] == bestc[t] && bestv[t + s] < bestv[t])) { bestc[t] = bestc[t + s]; bestv[t] = bestv[t + s]; }
    }
    __syncthreads();
  }
  if (t == 0) gC = bestv[0];
}

/* byte snapshot: is v in the (sampled) giant component? */
static __global__ __launch_bounds__(ThreadsPerBlock, 2048 / ThreadsPerBlock)
void mark_giant(const int nodes, const int* const __restrict__ nstat, unsigned char* const __restrict__ gflag)
{
  const int from = threadIdx.x + blockIdx.x * ThreadsPerBlock;
  const int incr = gridDim.x * ThreadsPerBlock;
  const int c = gC;
  for (int v = from; v < nodes; v += incr) gflag[v] = (nstat[v] == c);
}

/* same xorshift64 sequence as the CPU code (seed 88172645463325252) */
static void make_samples(const int n, std::vector<int>& s)
{
  uint64_t x = 88172645463325252ULL;
  s.resize(1024);
  for (int i = 0; i < 1024; i++) {
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    s[i] = (int)(x % (uint64_t)n);
  }
}

/* ---------------- lower-triangle (half) CSR ---------------- */

/* Adjacency lists are sorted ascending (checked at load), so the neighbours u < v of each
   vertex are a prefix of its list: count it with a binary search, prefix-sum, then copy
   the prefixes. Returns the number of lower edges. Runs with omp_get_max_threads(). */
static long long build_lower(const ECLgraph& g, int* const lo_idx, int* const lo_list)
{
  const int n = g.nodes;
  const int T = omp_get_max_threads();
  std::vector<long long> part(T + 1, 0);
  #pragma omp parallel num_threads(T)
  {
    const int t = omp_get_thread_num();
    const int a = (int)((long long)n * t / T), b = (int)((long long)n * (t + 1) / T);
    long long sum = 0;
    for (int v = a; v < b; v++) {
      const int* beg = g.nlist + g.nindex[v];
      const int* end = g.nlist + g.nindex[v + 1];
      const int d = (int)(std::lower_bound(beg, end, v) - beg);
      lo_idx[v + 1] = d;
      sum += d;
    }
    part[t + 1] = sum;
    #pragma omp barrier
    #pragma omp single
    { for (int i = 0; i < T; i++) part[i + 1] += part[i]; lo_idx[0] = 0; }
    long long run = part[t];
    for (int v = a; v < b; v++) { run += lo_idx[v + 1]; lo_idx[v + 1] = (int)run; }
    #pragma omp barrier
    for (int v = a; v < b; v++) {
      const int d = lo_idx[v + 1] - lo_idx[v];
      if (d) memcpy(lo_list + lo_idx[v], g.nlist + g.nindex[v], (size_t)d * sizeof(int));
    }
  }
  return part[T];
}

static bool lists_sorted(const ECLgraph& g)
{
  for (int v = 0; v < g.nodes; v++)
    for (int i = g.nindex[v] + 1; i < g.nindex[v + 1]; i++)
      if (g.nlist[i] < g.nlist[i - 1]) return false;
  return true;
}

/* ---------------- reference: serial union-find, labels = min vertex ID ---------------- */

static int uf_find(std::vector<int>& p, int x)
{
  while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; }
  return x;
}

static void reference_cc(const ECLgraph& g, std::vector<int>& lab)
{
  std::vector<int> p(g.nodes);
  for (int v = 0; v < g.nodes; v++) p[v] = v;
  for (int v = 0; v < g.nodes; v++) {
    for (int i = g.nindex[v]; i < g.nindex[v + 1]; i++) {
      int a = uf_find(p, v), b = uf_find(p, g.nlist[i]);
      if (a != b) { if (a < b) p[b] = a; else p[a] = b; }  // smaller root wins => root = min ID
    }
  }
  lab.resize(g.nodes);
  for (int v = 0; v < g.nodes; v++) lab[v] = uf_find(p, v);
}

static void load_ref(const ECLgraph& g, const char* cache, std::vector<int>& lab)
{
  if (cache) {
    FILE* f = fopen(cache, "rb");
    if (f) {
      lab.resize(g.nodes);
      size_t n = fread(lab.data(), sizeof(int), g.nodes, f);
      fclose(f);
      if ((int)n == g.nodes) return;
    }
  }
  reference_cc(g, lab);
  if (cache) {
    FILE* f = fopen(cache, "wb");
    if (f) { fwrite(lab.data(), sizeof(int), g.nodes, f); fclose(f); }
  }
}

static int count_cc(const std::vector<int>& lab)
{
  int c = 0;
  for (size_t v = 0; v < lab.size(); v++) if (lab[v] == (int)v) c++;
  return c;
}

/* ---------------- driver ---------------- */

struct GPUTimer {
  cudaEvent_t beg, end;
  GPUTimer() { CK(cudaEventCreate(&beg)); CK(cudaEventCreate(&end)); }
  ~GPUTimer() { cudaEventDestroy(beg); cudaEventDestroy(end); }
  void start() { CK(cudaEventRecord(beg, 0)); }
  double stop() { CK(cudaEventRecord(end, 0)); CK(cudaEventSynchronize(end)); float ms; CK(cudaEventElapsedTime(&ms, beg, end)); return 0.001 * ms; }
};

static void usage(const char* p)
{
  fprintf(stderr,
    "USAGE: %s graph.egr [-n name] [-o out.csv] [-v variant] [-r runs] [-w warmups]\n"
    "          [-d device_label] [-c ref_cache.bin] [-p (pinned host graph)]\n"
    "          [-k K (Afforest-style sampling of K edges/vertex, 0=off)] [-m dir|both]\n"
    "          [-H (transfer only the lower-triangle CSR; implies -p)] [-T build_threads (default 8; this cluster allows only 2 CPUs per GPU job)]\n"
    "          [-Z (zero-copy: nlist in mapped host memory, read by the kernel over PCIe; implies -p)]\n"
    "          [-Zi (zero-copy for nlist and nindex)]\n", p);
  exit(1);
}

int main(int argc, char* argv[])
{
  if (argc < 2) usage(argv[0]);
  const char* path = argv[1];
  std::string name, out, variant = "baseline", devlabel;
  const char* cache = NULL;
  int runs = 5, warm = 1;
  bool pinned = false;
  int K = 0, both = 0;
  bool half = false;
  int zc = 0;  // 1: nlist zero-copy, 2: nlist + nindex zero-copy
  int bthreads = 8;
  for (int i = 2; i < argc; i++) {
    if (!strcmp(argv[i], "-n") && i + 1 < argc) name = argv[++i];
    else if (!strcmp(argv[i], "-o") && i + 1 < argc) out = argv[++i];
    else if (!strcmp(argv[i], "-v") && i + 1 < argc) variant = argv[++i];
    else if (!strcmp(argv[i], "-r") && i + 1 < argc) runs = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-w") && i + 1 < argc) warm = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-d") && i + 1 < argc) devlabel = argv[++i];
    else if (!strcmp(argv[i], "-c") && i + 1 < argc) cache = argv[++i];
    else if (!strcmp(argv[i], "-p")) pinned = true;
    else if (!strcmp(argv[i], "-H")) { half = true; pinned = true; }
    else if (!strcmp(argv[i], "-Z")) { zc = std::max(zc, 1); pinned = true; }
    else if (!strcmp(argv[i], "-Zi")) { zc = 2; pinned = true; }
    else if (!strcmp(argv[i], "-T") && i + 1 < argc) bthreads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-k") && i + 1 < argc) K = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-m") && i + 1 < argc) { ++i; both = !strcmp(argv[i], "both"); }
    else usage(argv[0]);
  }
  if (name.empty()) {
    std::string s = path;
    size_t sl = s.find_last_of('/');
    if (sl != std::string::npos) s = s.substr(sl + 1);
    if (s.size() > 4 && s.substr(s.size() - 4) == ".egr") s = s.substr(0, s.size() - 4);
    name = s;
  }

  ECLgraph g = readECLgraph(path);
  int maxdeg = 0;
  for (int v = 0; v < g.nodes; v++) maxdeg = std::max(maxdeg, g.nindex[v + 1] - g.nindex[v]);

  if (half && both) { fprintf(stderr, "-H supports only -m dir sampling (the lower CSR has no upward edges)\n"); exit(1); }
  if (half && !lists_sorted(g)) { fprintf(stderr, "-H needs sorted adjacency lists\n"); exit(1); }
  int* h_nidx = g.nindex;
  int* h_nlist = g.nlist;
  // pinned host buffers; with -Z / -Zi the zero-copy arrays are mapped into the device address space
  auto host_alloc = [](int** p, size_t bytes, bool mapped) {
    if (mapped) CK(cudaHostAlloc((void**)p, bytes, cudaHostAllocMapped));
    else CK(cudaMallocHost((void**)p, bytes));
  };
  long long lo_edges = g.edges;
  double lo_build_1t = 0.0;
  if (half) {
    // pinned destination buffers (allocation not timed); the build itself is timed every run
    host_alloc(&h_nidx, (size_t)(g.nodes + 1) * sizeof(int), zc >= 2);
    host_alloc(&h_nlist, (size_t)g.edges * sizeof(int), zc >= 1);
    omp_set_num_threads(1);
    auto t0 = std::chrono::steady_clock::now();
    lo_edges = build_lower(g, h_nidx, h_nlist);
    lo_build_1t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    omp_set_num_threads(bthreads);
    printf("half CSR: %lld of %d edges (%.1f%%), single-thread build %.4f s\n", lo_edges, g.edges, 100.0 * lo_edges / g.edges, lo_build_1t);
  } else if (pinned) {
    host_alloc(&h_nidx, (size_t)(g.nodes + 1) * sizeof(int), zc >= 2);
    host_alloc(&h_nlist, (size_t)g.edges * sizeof(int), zc >= 1);
    memcpy(h_nidx, g.nindex, (size_t)(g.nodes + 1) * sizeof(int));
    memcpy(h_nlist, g.nlist, (size_t)g.edges * sizeof(int));
  }
  int* h_nstat = NULL;
  CK(cudaMallocHost(&h_nstat, (size_t)g.nodes * sizeof(int)));

  int dev = 0;
  CK(cudaGetDevice(&dev));
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, dev));
  if (devlabel.empty()) {
    devlabel = prop.name;
    if (devlabel.rfind("NVIDIA ", 0) == 0) devlabel = devlabel.substr(7);
    if (devlabel.rfind("GeForce ", 0) == 0) devlabel = devlabel.substr(8);
  }
  for (char& ch : devlabel) if (ch == ',') ch = ' ';
  const int SMs = prop.multiProcessorCount;
  const int mTSM = prop.maxThreadsPerMultiProcessor;
  const int blocks = SMs * mTSM / ThreadsPerBlock;

  printf("graph %s: %d nodes, %d edges, avg deg %.2f, max deg %d\n", name.c_str(), g.nodes, g.edges, 1.0 * g.edges / g.nodes, maxdeg);
  if (K > 0) printf("sampling: k=%d mode=%s\n", K, both ? "both" : "dir");
  printf("gpu %s: %d SMs, %d threads/SM, blocks=%d x %d, T_LOW=%d T_HIGH=%d, host graph %s%s\n",
         prop.name, SMs, mTSM, blocks, ThreadsPerBlock, T_LOW, T_HIGH, pinned ? "pinned" : "pageable",
         zc == 2 ? ", zero-copy nlist+nindex" : zc == 1 ? ", zero-copy nlist" : "");

  int *nidx_d, *nlist_d, *nstat_d, *wl_d;
  size_t freeB, totB;
  CK(cudaMemGetInfo(&freeB, &totB));
  size_t need = ((size_t)(g.nodes + 1) + (size_t)g.edges + 2 * (size_t)g.nodes) * sizeof(int);
  FILE* fo = NULL;
  if (!out.empty()) {
    bool exists = false;
    { FILE* t = fopen(out.c_str(), "r"); if (t) { exists = (fgetc(t) != EOF); fclose(t); } }
    fo = fopen(out.c_str(), "a");
    if (!fo) { fprintf(stderr, "cannot open %s\n", out.c_str()); exit(1); }
    if (!exists) fprintf(fo, "platform,device,impl,variant,graph,nodes,edges,threads,run,time_s,transfer_s,ncc,verified,note\n");
  }
  if (need > freeB) {
    printf("skipped: needs %.2f GB, %.2f GB free\n", need / 1e9, freeB / 1e9);
    if (fo) {
      fprintf(fo, "gpu,%s,ecl-cc,%s,%s,%d,%d,%d,0,,,,0,skipped:oom\n", devlabel.c_str(), variant.c_str(), name.c_str(), g.nodes, g.edges, ThreadsPerBlock);
      fclose(fo);
    }
    return 0;
  }
  if (zc >= 2) CK(cudaHostGetDevicePointer((void**)&nidx_d, h_nidx, 0));
  else CK(cudaMalloc(&nidx_d, (size_t)(g.nodes + 1) * sizeof(int)));
  if (zc >= 1) CK(cudaHostGetDevicePointer((void**)&nlist_d, h_nlist, 0));
  else CK(cudaMalloc(&nlist_d, (size_t)g.edges * sizeof(int)));
  // zero-copy: flush the GPU L2 before every timed run (the 96 MB L2 could otherwise keep a small
  // graph's edges between runs, and the timed runs would no longer read them over PCIe)
  char* l2flush_d = NULL;
  const size_t l2flush_bytes = 4 * (size_t)prop.l2CacheSize;
  if (zc) CK(cudaMalloc(&l2flush_d, l2flush_bytes));
  CK(cudaMalloc(&nstat_d, (size_t)g.nodes * sizeof(int)));
  CK(cudaMalloc(&wl_d, (size_t)g.nodes * sizeof(int)));
  unsigned char* gflag_d = NULL;
  int* samples_d = NULL;
  if (K > 0) {
    std::vector<int> smp;
    make_samples(g.nodes, smp);
    CK(cudaMalloc(&gflag_d, (size_t)g.nodes));
    CK(cudaMalloc(&samples_d, 1024 * sizeof(int)));
    CK(cudaMemcpy(samples_d, smp.data(), 1024 * sizeof(int), cudaMemcpyHostToDevice));  // constant table, not timed
  }

  CK(cudaFuncSetCacheConfig(init, cudaFuncCachePreferL1));
  CK(cudaFuncSetCacheConfig(compute1<false, false>, cudaFuncCachePreferL1));
  CK(cudaFuncSetCacheConfig(compute2<false, false>, cudaFuncCachePreferL1));
  CK(cudaFuncSetCacheConfig(compute3<false, false>, cudaFuncCachePreferL1));
  CK(cudaFuncSetCacheConfig(compute1<true, false>, cudaFuncCachePreferL1));
  CK(cudaFuncSetCacheConfig(compute2<true, false>, cudaFuncCachePreferL1));
  CK(cudaFuncSetCacheConfig(compute3<true, false>, cudaFuncCachePreferL1));
  CK(cudaFuncSetCacheConfig(compute1<true, true>, cudaFuncCachePreferL1));
  CK(cudaFuncSetCacheConfig(compute2<true, true>, cudaFuncCachePreferL1));
  CK(cudaFuncSetCacheConfig(compute3<true, true>, cudaFuncCachePreferL1));
  CK(cudaFuncSetCacheConfig(flatten, cudaFuncCachePreferL1));

  std::vector<int> ref;
  load_ref(g, cache, ref);
  const int ref_ncc = count_cc(ref);

  GPUTimer timer;
  std::vector<double> times;
  bool all_ok = true;
  for (int r = -warm; r < runs; r++) {
    // half: rebuild the lower CSR on the host every run (timed separately, bthreads threads)
    double lo_build = 0.0;
    if (half) {
      auto t0 = std::chrono::steady_clock::now();
      build_lower(g, h_nidx, h_nlist);
      lo_build = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    // H2D graph transfer (re-done every run so transfer_s is per run)
    // zero-copy arrays are not copied: the kernels read them from host memory (inside the kernel time)
    timer.start();
    if (zc < 2) CK(cudaMemcpy(nidx_d, h_nidx, (size_t)(g.nodes + 1) * sizeof(int), cudaMemcpyHostToDevice));
    if (zc < 1) CK(cudaMemcpy(nlist_d, h_nlist, (size_t)lo_edges * sizeof(int), cudaMemcpyHostToDevice));
    const double h2d = timer.stop();
    if (zc) CK(cudaMemset(l2flush_d, r & 0xff, l2flush_bytes));
    // poison labels so a run cannot reuse the previous result
    CK(cudaMemset(nstat_d, 0xff, (size_t)g.nodes * sizeof(int)));
    CK(cudaDeviceSynchronize());

    timer.start();
    init<<<blocks, ThreadsPerBlock>>>(g.nodes, nidx_d, nlist_d, nstat_d);
    if (K > 0) {
      sample_edges<<<blocks, ThreadsPerBlock>>>(g.nodes, nidx_d, nlist_d, nstat_d, K, both);
      flatten<<<blocks, ThreadsPerBlock>>>(g.nodes, nidx_d, nlist_d, nstat_d);
      find_giant<<<1, 1024>>>(nstat_d, samples_d);
      mark_giant<<<blocks, ThreadsPerBlock>>>(g.nodes, nstat_d, gflag_d);
      if (half) {
        compute1<true, true><<<blocks, ThreadsPerBlock>>>(g.nodes, nidx_d, nlist_d, nstat_d, wl_d, K, gflag_d);
        compute2<true, true><<<blocks, ThreadsPerBlock>>>(g.nodes, nidx_d, nlist_d, nstat_d, wl_d, K, gflag_d);
        compute3<true, true><<<blocks, ThreadsPerBlock>>>(g.nodes, nidx_d, nlist_d, nstat_d, wl_d, K, gflag_d);
      } else {
        compute1<true, false><<<blocks, ThreadsPerBlock>>>(g.nodes, nidx_d, nlist_d, nstat_d, wl_d, K, gflag_d);
        compute2<true, false><<<blocks, ThreadsPerBlock>>>(g.nodes, nidx_d, nlist_d, nstat_d, wl_d, K, gflag_d);
        compute3<true, false><<<blocks, ThreadsPerBlock>>>(g.nodes, nidx_d, nlist_d, nstat_d, wl_d, K, gflag_d);
      }
    } else {
      // also used unchanged for the half CSR (every stored edge has u < v)
      compute1<false, false><<<blocks, ThreadsPerBlock>>>(g.nodes, nidx_d, nlist_d, nstat_d, wl_d, 0, NULL);
      compute2<false, false><<<blocks, ThreadsPerBlock>>>(g.nodes, nidx_d, nlist_d, nstat_d, wl_d, 0, NULL);
      compute3<false, false><<<blocks, ThreadsPerBlock>>>(g.nodes, nidx_d, nlist_d, nstat_d, wl_d, 0, NULL);
    }
    flatten<<<blocks, ThreadsPerBlock>>>(g.nodes, nidx_d, nlist_d, nstat_d);
    const double t = timer.stop();
    CK(cudaGetLastError());

    timer.start();
    CK(cudaMemcpy(h_nstat, nstat_d, (size_t)g.nodes * sizeof(int), cudaMemcpyDeviceToHost));
    const double d2h = timer.stop();

    // verify against reference (labels normalised to min vertex ID in component)
    int bad = 0, ncc = 0;
    for (int v = 0; v < g.nodes; v++) {
      if (h_nstat[v] != ref[v]) bad++;
      if (h_nstat[v] == v) ncc++;
    }
    const int ok = (bad == 0 && ncc == ref_ncc);
    if (!ok) all_ok = false;

    if (r < 0) {
      printf("warmup: %.6f s  (h2d %.4f s, d2h %.4f s, lo_build %.4f s)  ncc=%d %s\n", t, h2d, d2h, lo_build, ncc, ok ? "ok" : "MISMATCH");
      continue;
    }
    times.push_back(t);
    printf("run %d: %.6f s  %.1f Medges/s  (h2d %.4f s, d2h %.4f s, lo_build %.4f s)  ncc=%d %s\n",
           r + 1, t, g.edges / t / 1e6, h2d, d2h, lo_build, ncc, ok ? "ok" : "MISMATCH");
    if (fo) {
      char halfnote[200] = "";
      if (half) snprintf(halfnote, sizeof(halfnote), ";half;lo_edges=%lld;lo_build=%.6f;lo_build_threads=%d;lo_build_1t=%.6f", lo_edges, lo_build, bthreads, lo_build_1t);
      if (zc) snprintf(halfnote + strlen(halfnote), sizeof(halfnote) - strlen(halfnote), ";zerocopy=%s", zc == 2 ? "nlist+nindex" : "nlist");
      fprintf(fo, "gpu,%s,ecl-cc,%s,%s,%d,%d,%d,%d,%.6f,%.6f,%d,%d,h2d=%.6f;d2h=%.6f;tlow=%d;thigh=%d;maxdeg=%d;k=%d%s%s%s%s\n",
              devlabel.c_str(), variant.c_str(), name.c_str(), g.nodes, g.edges, ThreadsPerBlock, r + 1,
              t, h2d + d2h, ncc, ok, h2d, d2h, T_LOW, T_HIGH, maxdeg, K, (K > 0) ? (both ? ";both" : ";dir") : "", pinned ? ";pinned" : "", halfnote, ok ? "" : ";bad_labels");
    }
  }
  std::vector<double> s = times;
  std::sort(s.begin(), s.end());
  if (!s.empty()) {
    const double med = s[s.size() / 2];
    printf("median: %.6f s  %.1f Medges/s  ncc=%d  %s\n", med, g.edges / med / 1e6, ref_ncc, all_ok ? "all verified" : "VERIFICATION FAILED");
  }
  if (fo) fclose(fo);

  if (gflag_d) cudaFree(gflag_d);
  if (samples_d) cudaFree(samples_d);
  cudaFree(wl_d); cudaFree(nstat_d);
  if (zc < 1) cudaFree(nlist_d);
  if (zc < 2) cudaFree(nidx_d);
  if (l2flush_d) cudaFree(l2flush_d);
  cudaFreeHost(h_nstat);
  if (pinned) { cudaFreeHost(h_nidx); cudaFreeHost(h_nlist); }
  freeECLgraph(g);
  return all_ok ? 0 : 3;
}
