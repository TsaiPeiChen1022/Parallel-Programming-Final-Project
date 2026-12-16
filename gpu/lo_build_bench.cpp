// Single-thread micro-benchmark of two host-side lower-CSR builds (not part of the timed GPU runs).
// A = binary search + per-vertex memcpy (what ecl_cc_bench -H uses); B = single linear pass.
// Build: g++ -O3 -march=native -o bin/lo_build_bench lo_build_bench.cpp ; run: taskset -c 0 bin/lo_build_bench graphs/X.egr
#include "ECLgraph.h"
#include <vector>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <cstdio>
using C=std::chrono::steady_clock;
int main(int c,char**a){ECLgraph g=readECLgraph(a[1]);int n=g.nodes;
 std::vector<int> idx(n+1),lst(g.edges);
 for(int rep=0;rep<3;rep++){
 auto t0=C::now();
 // A: current (lower_bound + memcpy)
 idx[0]=0; for(int v=0;v<n;v++){const int*b=g.nlist+g.nindex[v],*e=g.nlist+g.nindex[v+1]; idx[v+1]=idx[v]+(int)(std::lower_bound(b,e,v)-b);}
 for(int v=0;v<n;v++){int d=idx[v+1]-idx[v]; if(d) memcpy(&lst[idx[v]],g.nlist+g.nindex[v],d*4);}
 auto t1=C::now();
 // B: single pass, linear scan + copy (sorted lists: stop at first >= v)
 int o=0; idx[0]=0; for(int v=0;v<n;v++){const int b=g.nindex[v],e=g.nindex[v+1]; int i=b; while(i<e){int u=g.nlist[i]; if(u>=v)break; lst[o++]=u; i++;} idx[v+1]=o;}
 auto t2=C::now();
 printf("%s A=%.1f ms B=%.1f ms\n",a[1],std::chrono::duration<double>(t1-t0).count()*1e3,std::chrono::duration<double>(t2-t1).count()*1e3);}
}
