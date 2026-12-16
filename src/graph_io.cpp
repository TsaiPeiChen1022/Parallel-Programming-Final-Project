// Reading/writing .egr (ECL binary CSR) and vertex reordering.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <cstring>
#include <sys/mman.h>
#include <omp.h>
#include "cc.h"

static void die(const char* msg, const char* arg) {
  fprintf(stderr, "ERROR: %s %s\n", msg, arg ? arg : "");
  exit(1);
}

bool g_hugepages = false;

void* big_alloc(size_t bytes) {
  bytes = std::max<size_t>(bytes, 1);
  if (!g_hugepages) return malloc(bytes);
  const size_t huge = 2u << 20;
  void* p = nullptr;
  if (posix_memalign(&p, huge, (bytes + huge - 1) / huge * huge)) return nullptr;
  madvise(p, (bytes + huge - 1) / huge * huge, MADV_HUGEPAGE);  // before the first touch
  return p;
}

long anon_huge_kb() {
  FILE* f = fopen("/proc/self/smaps_rollup", "r");
  if (!f) return -1;
  char line[256];
  long kb = -1;
  while (fgets(line, sizeof line, f))
    if (!strncmp(line, "AnonHugePages:", 14)) kb = atol(line + 14);
  fclose(f);
  return kb;
}

Graph read_egr(const char* path) {
  Graph g;
  FILE* f = fopen(path, "rb");
  if (!f) die("cannot open", path);
  if (fread(&g.nodes, 4, 1, f) != 1 || fread(&g.edges, 4, 1, f) != 1) die("bad header", path);
  if (g.nodes < 1 || g.edges < 0) die("bad sizes", path);
  g.nindex = (int*)big_alloc(sizeof(int) * ((size_t)g.nodes + 1));
  g.nlist = (int*)big_alloc(sizeof(int) * std::max<size_t>(1, (size_t)g.edges));
  if (!g.nindex || !g.nlist) die("out of memory", path);
  if (fread(g.nindex, 4, (size_t)g.nodes + 1, f) != (size_t)g.nodes + 1) die("short nindex", path);
  if (fread(g.nlist, 4, (size_t)g.edges, f) != (size_t)g.edges) die("short nlist", path);
  fclose(f);  // edge weights (if any) are ignored
  return g;
}

void write_egr(const Graph& g, const char* path) {
  FILE* f = fopen(path, "wb");
  if (!f) die("cannot write", path);
  fwrite(&g.nodes, 4, 1, f);
  fwrite(&g.edges, 4, 1, f);
  fwrite(g.nindex, 4, (size_t)g.nodes + 1, f);
  fwrite(g.nlist, 4, (size_t)g.edges, f);
  fclose(f);
}

void free_graph(Graph& g) {
  free(g.nindex);
  free(g.nlist);
  g.nindex = g.nlist = nullptr;
}

// Returns a relabeled copy: new_id = perm[old_id]. Adjacency lists are kept sorted.
Graph reorder_graph(const Graph& g, const std::string& how, unsigned seed) {
  const int n = g.nodes;
  std::vector<int> order(n);  // order[new] = old
  std::iota(order.begin(), order.end(), 0);
  if (how == "random") {
    std::mt19937 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
  } else if (how == "degree") {
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      return (g.nindex[a + 1] - g.nindex[a]) > (g.nindex[b + 1] - g.nindex[b]);
    });
  } else if (how == "bfs") {
    std::vector<char> seen(n, 0);
    int head = 0, tail = 0;
    // start from the max-degree vertex, then sweep remaining vertices
    int start = 0;
    for (int v = 1; v < n; v++)
      if (g.nindex[v + 1] - g.nindex[v] > g.nindex[start + 1] - g.nindex[start]) start = v;
    auto bfs = [&](int s) {
      seen[s] = 1;
      order[tail++] = s;
      while (head < tail) {
        int u = order[head++];
        for (int i = g.nindex[u]; i < g.nindex[u + 1]; i++) {
          int w = g.nlist[i];
          if (!seen[w]) { seen[w] = 1; order[tail++] = w; }
        }
      }
    };
    bfs(start);
    for (int v = 0; v < n; v++) if (!seen[v]) bfs(v);
  } else if (how != "none") {
    die("unknown reorder", how.c_str());
  }
  std::vector<int> perm(n);
  for (int i = 0; i < n; i++) perm[order[i]] = i;

  Graph r;
  r.nodes = n;
  r.edges = g.edges;
  r.nindex = (int*)big_alloc(sizeof(int) * ((size_t)n + 1));
  r.nlist = (int*)big_alloc(sizeof(int) * std::max<size_t>(1, (size_t)g.edges));
  r.nindex[0] = 0;
  for (int v = 0; v < n; v++) {
    int old = order[v];
    r.nindex[v + 1] = r.nindex[v] + (g.nindex[old + 1] - g.nindex[old]);
  }
  #pragma omp parallel for schedule(dynamic, 1024)
  for (int v = 0; v < n; v++) {
    int old = order[v];
    int* out = r.nlist + r.nindex[v];
    int k = 0;
    for (int i = g.nindex[old]; i < g.nindex[old + 1]; i++) out[k++] = perm[g.nlist[i]];
    std::sort(out, out + k);
  }
  return r;
}
