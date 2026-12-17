// ccbench: connected-components benchmark driver.
// Prints one CSV row per timed run (format: docs/COLLAB_GPU.md).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <omp.h>
#include "cc.h"

static const std::map<std::string, std::pair<CCFunc, bool>> kAlgos = {
    // name -> (function, is_parallel)
    {"uf", {cc_uf_serial, false}},        {"bfs", {cc_bfs_serial, false}},
    {"ecl-base", {cc_ecl_baseline, true}}, {"ecl-opt", {cc_ecl_opt, true}},
    {"afforest", {cc_afforest, true}},     {"lp", {cc_label_prop, true}},
    {"sv", {cc_sv, true}},
};

static void usage() {
  fprintf(stderr,
          "usage: ccbench [options] graph.egr\n"
          "  -a ALGO        uf | bfs | ecl-base | ecl-opt | afforest | lp | sv | stats\n"
          "  -r N           timed runs (default 5)      -w N  warm-up runs (default 1)\n"
          "  --sched S      static|dynamic|guided|hetero (ecl-opt, default guided)\n"
          "  --chunk N      OpenMP chunk size           --eb   edge-balanced tasks (ecl-opt)\n"
          "  --heavy N      heavy-vertex degree threshold for --eb (default auto)\n"
          "  --sample K     sampling rounds (ecl-opt)   --rounds K  afforest rounds (default 2)\n"
          "  --init-first   ecl-opt: init reads only the first neighbor (O(1) per vertex, static schedule)\n"
          "  --auto         ecl-opt: choose sampling from the graph (avg degree >= 4: sample 2 + eb;\n"
          "                 max/avg degree >= --auto-skew X (default 16): sample both directions;\n"
          "                 --auto-skew 0 = previous rule without the direction choice)\n"
          "  --ratio X      hetero: big/little speed ratio (default: cpufreq ratio)\n"
          "  --reorder R    none|random|degree|bfs (applied before timing)\n"
          "  --hugepages    back the graph and label arrays with 2 MB transparent huge pages\n"
          "                 (madvise; variant gets +hp; note gets thp_kb=AnonHugePages)\n"
          "  env CC_PERF_CTL/CC_PERF_ACK: fifos of `perf stat --control fifo:CTL,ACK -D -1`;\n"
          "                 counting is enabled only around the timed (non-warm-up) runs\n"
          "  --trace        per-thread busy time of the main phase (in note column)\n"
          "  --time-limit S give up lp/sv after S seconds\n"
          "  -t N           threads for this configuration\n"
          "  --cfg \"OPTS\"   run several configurations on one loaded graph (repeatable)\n"
          "  --name G --variant V --device D --header --no-verify\n");
  exit(1);
}

static std::string basename_noext(const std::string& p) {
  std::string b = p.substr(p.find_last_of('/') + 1);
  if (b.size() > 4 && b.compare(b.size() - 4, 4, ".egr") == 0) b.resize(b.size() - 4);
  return b;
}

// Graph statistics for the report: degrees, components, largest component, approx. diameter.
static void print_stats(const Graph& g, const std::string& name) {
  const int n = g.nodes;
  std::vector<int> lab(n);
  Params p;
  Stats s;
  cc_uf_serial(g, lab.data(), p, s);
  std::vector<int> sz(n, 0);
  for (int v = 0; v < n; v++) sz[lab[v]]++;
  int ncc = 0, big = 0, root = 0, isolated = 0;
  for (int v = 0; v < n; v++) {
    if (lab[v] == v) { ncc++; if (sz[v] > big) { big = sz[v]; root = v; } }
    if (g.nindex[v + 1] == g.nindex[v]) isolated++;
  }
  int maxdeg = 0;
  for (int v = 0; v < n; v++) maxdeg = std::max(maxdeg, g.nindex[v + 1] - g.nindex[v]);
  // double-sweep BFS lower bound on the diameter of the largest component
  std::vector<int> dist(n), q(n);
  auto bfs = [&](int s0, int& far) {
    std::fill(dist.begin(), dist.end(), -1);
    int h = 0, t = 0;
    q[t++] = s0; dist[s0] = 0; far = s0;
    while (h < t) {
      int u = q[h++];
      if (dist[u] > dist[far]) far = u;
      for (int i = g.nindex[u]; i < g.nindex[u + 1]; i++)
        if (dist[g.nlist[i]] < 0) { dist[g.nlist[i]] = dist[u] + 1; q[t++] = g.nlist[i]; }
    }
    return dist[far];
  };
  int far, far2;
  bfs(root, far);
  int diam = bfs(far, far2);
  printf("graph,nodes,edges,avg_deg,max_deg,isolated,ncc,largest_cc_frac,diam_lb\n");
  printf("%s,%d,%d,%.2f,%d,%d,%d,%.4f,%d\n", name.c_str(), n, g.edges, (double)g.edges / n, maxdeg,
         isolated, ncc, (double)big / n, diam);
}

struct Config {
  std::string algo = "ecl-base", variant;
  Params p;
  int threads = 0;  // 0 = OMP_NUM_THREADS
};

// Parses one algorithm option at args[i]; returns false if it is not one.
static bool parse_cfg_opt(const std::vector<std::string>& args, size_t& i, Config& c) {
  const std::string& a = args[i];
  auto next = [&]() -> std::string { if (i + 1 >= args.size()) usage(); return args[++i]; };
  if (a == "-a") c.algo = next();
  else if (a == "-t") c.threads = atoi(next().c_str());
  else if (a == "--sched") c.p.sched = next();
  else if (a == "--chunk") c.p.chunk = atoi(next().c_str());
  else if (a == "--eb") c.p.edge_balance = true;
  else if (a == "--heavy") c.p.heavy_deg = atoi(next().c_str());
  else if (a == "--sample") c.p.sample = atoi(next().c_str());
  else if (a == "--no-skip0") c.p.skip_init_edge = false;
  else if (a == "--auto") c.p.auto_mode = true;
  else if (a == "--auto-skew") c.p.auto_skew = atof(next().c_str());
  else if (a == "--compress-init") c.p.compress_init = true;
  else if (a == "--init-first") c.p.init_first = true;
  else if (a == "--sample-undirected") c.p.sample_undirected = true;
  else if (a == "--rounds") c.p.afforest_rounds = atoi(next().c_str());
  else if (a == "--ratio") c.p.big_ratio = atof(next().c_str());
  else if (a == "--trace") c.p.trace = true;
  else if (a == "--time-limit") c.p.time_limit = atof(next().c_str());
  else if (a == "--variant") c.variant = next();
  else return false;
  return true;
}

static std::string auto_variant(const Config& c, const std::string& reorder) {
  const Params& p = c.p;
  std::string v;
  if (c.algo == "ecl-opt") {
    v = p.sched;
    if (p.auto_mode) {
      if (p.auto_skew <= 0) v += "+auto";  // v1 rule: average degree only
      else {
        v += "+auto2";
        if (p.auto_skew != 16.0) { char b[32]; snprintf(b, sizeof b, "-sk%g", p.auto_skew); v += b; }
      }
    }
    if (!p.skip_init_edge) v += "-noskip0";
    if (p.init_first) v += "+i1";
    if (p.chunk) v += "-c" + std::to_string(p.chunk);
    if (p.edge_balance) v += "+eb";
    if (p.heavy_deg) v += "-h" + std::to_string(p.heavy_deg);
    if (p.sample) v += "+s" + std::to_string(p.sample) + (p.sample_undirected ? "u" : "") + (p.compress_init ? "c" : "");
    if (p.sched == "hetero" && p.big_ratio > 0) {
      char b[32]; snprintf(b, sizeof b, "-r%.2f", p.big_ratio); v += b;
    }
  } else if (c.algo == "afforest") {
    v = "r" + std::to_string(p.afforest_rounds);
  } else {
    v = "default";
  }
  if (reorder != "none") v += "+ro-" + reorder;
  return v;
}

int main(int argc, char** argv) {
  std::string name, device, reorder = "none", file;
  int runs = 5, warm = 1;
  bool header = false, verify = true;
  const char* env_dev = getenv("CC_DEVICE");
  device = env_dev ? env_dev : "cpu";
  std::vector<std::string> args(argv + 1, argv + argc);
  Config base;
  std::vector<std::string> cfg_strings;
  for (size_t i = 0; i < args.size(); i++) {
    const std::string& a = args[i];
    auto next = [&]() -> std::string { if (i + 1 >= args.size()) usage(); return args[++i]; };
    if (parse_cfg_opt(args, i, base)) continue;
    if (a == "-r") runs = atoi(next().c_str());
    else if (a == "-w") warm = atoi(next().c_str());
    else if (a == "--cfg") cfg_strings.push_back(next());
    else if (a == "--reorder") reorder = next();
    else if (a == "--hugepages") g_hugepages = true;
    else if (a == "--name") name = next();
    else if (a == "--device") device = next();
    else if (a == "--header") header = true;
    else if (a == "--no-verify") verify = false;
    else if (a[0] == '-') usage();
    else file = a;
  }
  if (file.empty()) usage();
  if (name.empty()) name = basename_noext(file);

  // configurations: each --cfg "opts" starts from the options given outside --cfg
  std::vector<Config> cfgs;
  for (const std::string& cs : cfg_strings) {
    std::vector<std::string> tok;
    size_t pos = 0;
    while (pos < cs.size()) {
      size_t e = cs.find(' ', pos);
      if (e == std::string::npos) e = cs.size();
      if (e > pos) tok.push_back(cs.substr(pos, e - pos));
      pos = e + 1;
    }
    Config c = base;
    for (size_t i = 0; i < tok.size(); i++)
      if (!parse_cfg_opt(tok, i, c)) { fprintf(stderr, "bad --cfg option: %s\n", tok[i].c_str()); usage(); }
    cfgs.push_back(c);
  }
  if (cfgs.empty()) cfgs.push_back(base);

  double t0 = omp_get_wtime();
  Graph g = read_egr(file.c_str());
  fprintf(stderr, "# %s: %d nodes, %d edges, read %.2fs\n", name.c_str(), g.nodes, g.edges, omp_get_wtime() - t0);
  if (reorder != "none") {
    t0 = omp_get_wtime();
    Graph r = reorder_graph(g, reorder, 12345);
    free_graph(g);
    g = r;
    fprintf(stderr, "# reorder %s: %.2fs\n", reorder.c_str(), omp_get_wtime() - t0);
  }
  if (cfgs[0].algo == "stats") { print_stats(g, name); return 0; }

  std::vector<int> ref, canon(g.nodes);
  int* const label = (int*)big_alloc(sizeof(int) * (size_t)g.nodes);  // nstat / parent array
  memset(label, 0, sizeof(int) * (size_t)g.nodes);
  const long thp_kb = anon_huge_kb();
  fprintf(stderr, "# hugepages=%d AnonHugePages=%ld kB\n", (int)g_hugepages, thp_kb);

  // optional perf stat control: count only inside the timed runs
  int perf_ctl = -1, perf_ack = -1;
  if (const char* pc = getenv("CC_PERF_CTL")) {
    perf_ctl = open(pc, O_WRONLY);
    if (const char* pa = getenv("CC_PERF_ACK")) perf_ack = open(pa, O_RDONLY);
    if (perf_ctl < 0) { fprintf(stderr, "ERROR: cannot open CC_PERF_CTL %s\n", pc); return 1; }
  }
  auto perf_cmd = [&](const char* cmd) {
    if (perf_ctl < 0) return;
    if (write(perf_ctl, cmd, strlen(cmd)) < 0) perror("perf ctl");
    if (perf_ack >= 0) { char b[16]; if (read(perf_ack, b, sizeof b) < 0) perror("perf ack"); }
  };
  int ncc = -1;
  if (verify) {
    ref.resize(g.nodes);
    Params rp; Stats rs;
    cc_uf_serial(g, ref.data(), rp, rs);
    ncc = 0;
    for (int v = 0; v < g.nodes; v++) ncc += (ref[v] == v);
  }
  if (header) printf("platform,device,impl,variant,graph,nodes,edges,threads,run,time_s,transfer_s,ncc,verified,note\n");

  const int default_threads = omp_get_max_threads();
  int failures = 0;
  for (Config& c : cfgs) {
    auto it = kAlgos.find(c.algo);
    if (it == kAlgos.end()) usage();
    const CCFunc fn = it->second.first;
    omp_set_num_threads(c.threads > 0 ? c.threads : default_threads);
    const int threads = it->second.second ? omp_get_max_threads() : 1;
    const Params& p = c.p;
    const std::string variant = (c.variant.empty() ? auto_variant(c, reorder) : c.variant) + (g_hugepages ? "+hp" : "");
    if (p.sched == "hetero") {  // resolve weights before timing
      const auto& w = thread_weights(p.big_ratio);
      fprintf(stderr, "# hetero weights:");
      for (double x : w) fprintf(stderr, " %.2f", x);
      fprintf(stderr, "\n");
    }
    for (int r = -warm; r < runs; r++) {
      Stats st;
      if (p.trace) st.thread_busy.assign(threads, 0.0);
      if (r >= 0) perf_cmd("enable\n");
      const double s = omp_get_wtime();
      fn(g, label, p, st);
      const double el = omp_get_wtime() - s;
      if (r >= 0) perf_cmd("disable\n");
      if (r < 0) continue;

      int ok = -1;
      if (verify) {  // canonicalize to min vertex ID per label, then compare to reference
        ok = 1;
        std::fill(canon.begin(), canon.end(), -1);
        for (int v = 0; v < g.nodes && ok; v++) {
          const int l = label[v];
          if (l < 0 || l >= g.nodes) { ok = 0; break; }
          if (canon[l] < 0) canon[l] = v;
        }
        for (int v = 0; v < g.nodes && ok; v++)
          if (canon[label[v]] != ref[v]) ok = 0;
      }
      std::string note;
      char buf[256];
      snprintf(buf, sizeof buf, "phases=%.5f/%.5f/%.5f/%.5f", st.phase_s[0], st.phase_s[1], st.phase_s[2], st.phase_s[3]);
      note = buf;
      if (st.iterations) note += ";iters=" + std::to_string(st.iterations);
      if (st.skipped_frac > 0) { snprintf(buf, sizeof buf, ";skip=%.4f", st.skipped_frac); note += buf; }
      if (st.timed_out) note += ";timeout";
      if (g_hugepages) note += ";thp_kb=" + std::to_string(thp_kb);
      if (!st.thread_busy.empty()) {
        note += ";busy=";
        for (size_t t = 0; t < st.thread_busy.size(); t++) {
          snprintf(buf, sizeof buf, "%s%.5f", t ? "/" : "", st.thread_busy[t]);
          note += buf;
        }
      }
      printf("cpu,%s,%s,%s,%s,%d,%d,%d,%d,%.6f,0,%d,%d,%s\n", device.c_str(), c.algo.c_str(), variant.c_str(),
             name.c_str(), g.nodes, g.edges, threads, r + 1, el, ncc, ok, note.c_str());
      fflush(stdout);
      if (ok == 0 && !st.timed_out) {
        failures++;
        fprintf(stderr, "ERROR: %s %s on %s produced a wrong labeling\n", c.algo.c_str(), variant.c_str(), name.c_str());
      }
      if (st.timed_out) break;  // no point repeating a run that hit the time limit
    }
  }
  free(label);
  free_graph(g);
  return failures ? 2 : 0;
}
