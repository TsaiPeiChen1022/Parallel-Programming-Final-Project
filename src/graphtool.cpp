// graphtool: build .egr graphs (undirected CSR, no self loops, no duplicate edges).
//   graphtool mm   IN|- OUT.egr            MatrixMarket (SuiteSparse) -> egr
//   graphtool el   IN|- OUT.egr            whitespace edge list (SNAP, '#' comments) -> egr
//   graphtool grid W H OUT.egr             2D 4-neighbour grid
//   graphtool er   N AVGDEG OUT.egr        uniform random graph
//   graphtool rmat SCALE EDGEFACTOR OUT    R-MAT / Graph500 (a=.57 b=.19 c=.19)
//   graphtool path N OUT.egr               a single path with randomly permuted IDs
//   graphtool info IN.egr
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <parallel/algorithm>
#include <random>
#include <string>
#include <vector>
#include <omp.h>
#include "cc.h"

using u64 = uint64_t;

static Graph build_csr(int64_t n, std::vector<u64>& e) {
  // e holds directed pairs (u<<32|v); make symmetric, drop self loops and duplicates
  const size_t m0 = e.size();
  e.resize(2 * m0);
  #pragma omp parallel for schedule(static)
  for (size_t i = 0; i < m0; i++) e[m0 + i] = (e[i] << 32) | (e[i] >> 32);
  __gnu_parallel::sort(e.begin(), e.end());
  e.erase(std::unique(e.begin(), e.end()), e.end());
  e.erase(std::remove_if(e.begin(), e.end(), [](u64 x) { return (x >> 32) == (x & 0xffffffffu); }), e.end());
  if (n > INT32_MAX || e.size() > (size_t)INT32_MAX) { fprintf(stderr, "graph too large for int32 CSR\n"); exit(1); }
  Graph g;
  g.nodes = (int)n;
  g.edges = (int)e.size();
  g.nindex = (int*)calloc(n + 1, sizeof(int));
  g.nlist = (int*)malloc(sizeof(int) * std::max<size_t>(1, e.size()));
  for (size_t i = 0; i < e.size(); i++) g.nindex[(e[i] >> 32) + 1]++;
  for (int64_t v = 0; v < n; v++) g.nindex[v + 1] += g.nindex[v];
  #pragma omp parallel for schedule(static)
  for (size_t i = 0; i < e.size(); i++) g.nlist[i] = (int)(e[i] & 0xffffffffu);
  std::vector<u64>().swap(e);
  return g;
}

// Fast streaming tokenizer over a FILE*.
struct Reader {
  FILE* f;
  std::vector<char> buf = std::vector<char>(1 << 24);
  size_t pos = 0, len = 0;
  bool eof = false;
  explicit Reader(FILE* fp) : f(fp) {}
  int peek() {
    if (pos == len) {
      if (eof) return -1;
      len = fread(buf.data(), 1, buf.size(), f);
      pos = 0;
      if (len == 0) { eof = true; return -1; }
    }
    return (unsigned char)buf[pos];
  }
  int get() { int c = peek(); if (c >= 0) pos++; return c; }
  void skip_line() { int c; while ((c = get()) >= 0 && c != '\n') {} }
  // reads next unsigned integer on the current line; returns false at end of line/file
  bool next_uint(int64_t& x) {
    int c;
    while ((c = peek()) == ' ' || c == '\t' || c == '\r') get();
    if (c < '0' || c > '9') return false;
    x = 0;
    while ((c = peek()) >= '0' && c <= '9') { x = x * 10 + (c - '0'); get(); }
    return true;
  }
};

static Graph read_text(const char* in, bool mm) {
  FILE* f = strcmp(in, "-") ? fopen(in, "r") : stdin;
  if (!f) { perror(in); exit(1); }
  Reader r(f);
  std::vector<u64> e;
  int64_t n = 0, rows = 0, cols = 0, nnz = 0;
  bool header_done = !mm;
  while (r.peek() >= 0) {
    int c = r.peek();
    if (c == '%' || c == '#' || c == '\n') { r.skip_line(); continue; }
    int64_t a, b;
    if (!header_done) {
      if (!r.next_uint(rows) || !r.next_uint(cols) || !r.next_uint(nnz)) { r.skip_line(); continue; }
      r.skip_line();
      n = std::max(rows, cols);
      e.reserve(nnz);
      header_done = true;
      continue;
    }
    if (!r.next_uint(a) || !r.next_uint(b)) { r.skip_line(); continue; }
    r.skip_line();
    if (mm) { a--; b--; }
    if (!mm) n = std::max(n, std::max(a, b) + 1);
    e.push_back(((u64)a << 32) | (u64)b);
  }
  if (f != stdin) fclose(f);
  fprintf(stderr, "read %zu entries, n=%ld\n", e.size(), (long)n);
  return build_csr(n, e);
}

static Graph gen_grid(int64_t W, int64_t H) {
  std::vector<u64> e;
  e.reserve(2 * W * H);
  for (int64_t y = 0; y < H; y++)
    for (int64_t x = 0; x < W; x++) {
      u64 v = y * W + x;
      if (x + 1 < W) e.push_back((v << 32) | (v + 1));
      if (y + 1 < H) e.push_back((v << 32) | (v + W));
    }
  return build_csr(W * H, e);
}

static Graph gen_er(int64_t n, double deg) {
  const int64_t m = (int64_t)(n * deg / 2);
  std::vector<u64> e(m);
  #pragma omp parallel
  {
    std::mt19937_64 rng(1234 + omp_get_thread_num());
    #pragma omp for schedule(static)
    for (int64_t i = 0; i < m; i++) e[i] = ((rng() % n) << 32) | (rng() % n);
  }
  return build_csr(n, e);
}

static Graph gen_rmat(int scale, int ef) {
  const int64_t n = 1ll << scale, m = n * ef;
  std::vector<u64> e(m);
  // random relabeling so that IDs carry no locality (as in Graph500)
  std::vector<u64> perm(n);
  std::iota(perm.begin(), perm.end(), 0);
  std::shuffle(perm.begin(), perm.end(), std::mt19937_64(99));
  #pragma omp parallel
  {
    std::mt19937_64 rng(777 + omp_get_thread_num());
    std::uniform_real_distribution<double> U(0, 1);
    #pragma omp for schedule(static)
    for (int64_t i = 0; i < m; i++) {
      u64 u = 0, v = 0;
      for (int b = 0; b < scale; b++) {
        double r = U(rng);
        int qu = 0, qv = 0;
        if (r < 0.57) {} else if (r < 0.76) qv = 1; else if (r < 0.95) qu = 1; else { qu = 1; qv = 1; }
        u = (u << 1) | qu;
        v = (v << 1) | qv;
      }
      e[i] = (perm[u] << 32) | perm[v];
    }
  }
  return build_csr(n, e);
}

static Graph gen_path(int64_t n) {
  std::vector<u64> perm(n);
  std::iota(perm.begin(), perm.end(), 0);
  std::shuffle(perm.begin(), perm.end(), std::mt19937_64(5));
  std::vector<u64> e(n - 1);
  for (int64_t i = 0; i + 1 < n; i++) e[i] = (perm[i] << 32) | perm[i + 1];
  return build_csr(n, e);
}

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "see header of graphtool.cpp for usage\n");
    return 1;
  }
  std::string cmd = argv[1];
  Graph g;
  const char* out = argv[argc - 1];
  double t0 = omp_get_wtime();
  if (cmd == "mm" && argc == 4) g = read_text(argv[2], true);
  else if (cmd == "el" && argc == 4) g = read_text(argv[2], false);
  else if (cmd == "grid" && argc == 5) g = gen_grid(atoll(argv[2]), atoll(argv[3]));
  else if (cmd == "er" && argc == 5) g = gen_er(atoll(argv[2]), atof(argv[3]));
  else if (cmd == "rmat" && argc == 5) g = gen_rmat(atoi(argv[2]), atoi(argv[3]));
  else if (cmd == "path" && argc == 4) g = gen_path(atoll(argv[2]));
  else if (cmd == "info" && argc == 3) {
    g = read_egr(argv[2]);
    printf("%s: %d nodes, %d edges\n", argv[2], g.nodes, g.edges);
    return 0;
  } else {
    fprintf(stderr, "bad arguments\n");
    return 1;
  }
  write_egr(g, out);
  fprintf(stderr, "%s: %d nodes, %d edges (%.1fs)\n", out, g.nodes, g.edges, omp_get_wtime() - t0);
  return 0;
}
