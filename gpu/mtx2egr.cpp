// Convert a MatrixMarket coordinate file (read from stdin or a path) into ECL .egr
// (binary CSR, int32): symmetrize, drop self-loops, sort and dedupe neighbours.
// No edge weights are written.
// Build: g++ -O3 -fopenmp -o mtx2egr mtx2egr.cpp
// Usage: tar xzOf X.tar.gz X/X.mtx | ./mtx2egr - X.egr
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <parallel/algorithm>

static FILE* in;
static char buf[1 << 24];
static size_t blen = 0, bpos = 0;

static inline int getc_fast()
{
  if (bpos == blen) { blen = fread(buf, 1, sizeof(buf), in); bpos = 0; if (blen == 0) return EOF; }
  return (unsigned char)buf[bpos++];
}

static bool read_line(std::vector<char>& line)
{
  line.clear();
  int c;
  while ((c = getc_fast()) != EOF && c != '\n') line.push_back((char)c);
  if (c == EOF && line.empty()) return false;
  line.push_back(0);
  return true;
}

// read next unsigned integer, skipping whitespace; returns false at EOF
static inline bool read_uint(long long& x)
{
  int c = getc_fast();
  while (c == ' ' || c == '\t' || c == '\n' || c == '\r') c = getc_fast();
  if (c == EOF) return false;
  x = 0;
  while (c >= '0' && c <= '9') { x = x * 10 + (c - '0'); c = getc_fast(); }
  // skip rest of the line (values)
  if (c != '\n' && c != ' ' && c != '\t' && c != '\r' && c != EOF) {}
  if (c == '\n') bpos--;  // let caller see newline as whitespace
  return true;
}

static inline void skip_to_eol()
{
  int c;
  while ((c = getc_fast()) != EOF && c != '\n') {}
}

int main(int argc, char** argv)
{
  if (argc != 3) { fprintf(stderr, "usage: %s in.mtx|- out.egr\n", argv[0]); return 1; }
  in = strcmp(argv[1], "-") ? fopen(argv[1], "rb") : stdin;
  if (!in) { perror("open"); return 1; }

  std::vector<char> line;
  if (!read_line(line) || strncmp(line.data(), "%%MatrixMarket", 14)) { fprintf(stderr, "not a MatrixMarket file\n"); return 1; }
  bool pattern = strstr(line.data(), "pattern") != NULL;
  if (!strstr(line.data(), "coordinate")) { fprintf(stderr, "only coordinate format supported\n"); return 1; }
  (void)pattern;
  do { if (!read_line(line)) { fprintf(stderr, "no size line\n"); return 1; } } while (line[0] == '%');
  long long rows, cols, nnz;
  if (sscanf(line.data(), "%lld %lld %lld", &rows, &cols, &nnz) != 3) { fprintf(stderr, "bad size line\n"); return 1; }
  const long long n = std::max(rows, cols);
  fprintf(stderr, "header: %lld x %lld, %lld entries\n", rows, cols, nnz);

  std::vector<uint64_t> e;
  e.reserve(2 * (size_t)nnz);
  for (long long k = 0; k < nnz; k++) {
    long long a, b;
    if (!read_uint(a) || !read_uint(b)) { fprintf(stderr, "unexpected EOF at entry %lld\n", k); return 1; }
    skip_to_eol();
    a--; b--;
    if (a == b) continue;
    e.push_back(((uint64_t)a << 32) | (uint64_t)b);
    e.push_back(((uint64_t)b << 32) | (uint64_t)a);
  }
  if (in != stdin) fclose(in);
  fprintf(stderr, "read %zu directed edges, sorting\n", e.size());
  __gnu_parallel::sort(e.begin(), e.end());
  e.erase(std::unique(e.begin(), e.end()), e.end());
  if (e.size() > 2147483647ULL || n > 2147483646LL) { fprintf(stderr, "too large for int32 egr\n"); return 1; }

  const int nodes = (int)n, edges = (int)e.size();
  std::vector<int> nidx(nodes + 1, 0), nlist(edges);
  for (size_t i = 0; i < e.size(); i++) { nidx[(e[i] >> 32) + 1]++; nlist[i] = (int)(e[i] & 0xffffffffu); }
  for (int v = 0; v < nodes; v++) nidx[v + 1] += nidx[v];

  FILE* f = fopen(argv[2], "wb");
  if (!f) { perror("out"); return 1; }
  fwrite(&nodes, 4, 1, f);
  fwrite(&edges, 4, 1, f);
  fwrite(nidx.data(), 4, nodes + 1, f);
  fwrite(nlist.data(), 4, edges, f);
  fclose(f);
  fprintf(stderr, "wrote %s: %d nodes, %d edges\n", argv[2], nodes, edges);
  printf("%d %d\n", nodes, edges);
  return 0;
}
