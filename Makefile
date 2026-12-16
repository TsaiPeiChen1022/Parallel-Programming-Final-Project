CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -fopenmp -std=c++17 -Wall -Wno-unused-result
BIN      := bin

all: $(BIN)/ccbench $(BIN)/graphtool

$(BIN)/ccbench: src/main.cpp src/ecl_baseline.cpp src/ecl_opt.cpp src/others.cpp src/graph_io.cpp src/cc.h
	@mkdir -p $(BIN)
	$(CXX) $(CXXFLAGS) -o $@ src/main.cpp src/ecl_baseline.cpp src/ecl_opt.cpp src/others.cpp src/graph_io.cpp

$(BIN)/graphtool: src/graphtool.cpp src/graph_io.cpp src/cc.h
	@mkdir -p $(BIN)
	$(CXX) $(CXXFLAGS) -o $@ src/graphtool.cpp src/graph_io.cpp

# original ECL-CC OpenMP program, unmodified, for cross-checking our baseline numbers
$(BIN)/ecl-cc-orig: third_party/ecl-cc/ECL-CC_11.cpp third_party/ecl-cc/ECLgraph.h
	@mkdir -p $(BIN)
	$(CXX) -O3 -march=native -fopenmp -o $@ third_party/ecl-cc/ECL-CC_11.cpp

clean:
	rm -rf $(BIN)

.PHONY: all clean
