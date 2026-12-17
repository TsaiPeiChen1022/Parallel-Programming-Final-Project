NVCC ?= /usr/local/cuda/bin/nvcc
ARCH ?= -arch=sm_120
FLAGS = -O3 $(ARCH) -std=c++17 -Xcompiler -O3 -Xcompiler -fopenmp -lgomp

# threshold / block-size variants: make bin/ecl_cc_t16_352_b256 etc.
bin/ecl_cc_bench: ecl_cc_bench.cu ECLgraph.h
	@mkdir -p bin
	$(NVCC) $(FLAGS) -o $@ $<

bin/ecl_cc_t%: ecl_cc_bench.cu ECLgraph.h
	@mkdir -p bin
	$(NVCC) $(FLAGS) $(shell echo $* | awk -F'[_b]' '{printf "-DT_LOW=%s -DT_HIGH=%s -DTPB=%s", $$1, $$2, $$4}') -o $@ $<

clean:
	rm -rf bin
