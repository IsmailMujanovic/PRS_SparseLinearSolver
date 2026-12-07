CXX ?= g++
BASE := -std=c++17 -fopenmp -Iinclude -Wall -Wextra -Wno-unused-parameter
COMMON_SRC := src/matrix.cpp src/amd.cpp src/md.cpp src/permute.cpp src/symbolic.cpp src/numeric.cpp
PROGRAM_SRC := src/main.cpp src/validate.cpp $(COMMON_SRC)
BENCH_SRC := benchmark/bench_simd.cpp $(COMMON_SRC)
HEADERS := $(wildcard include/*.hpp)

SCALAR_FLAGS := -O2 -fno-tree-vectorize -fno-tree-slp-vectorize
ISA_FLAGS := -O3 -march=native -fno-tree-vectorize -fno-tree-slp-vectorize
AUTO_FLAGS := -O3 -march=native -ftree-vectorize -fno-math-errno
AVX2_FLAGS := $(AUTO_FLAGS) -mavx2 -mfma

VEC_A1 := -fopt-info-vec-all=build/vec-a1.txt
VEC_P1 := -fopt-info-vec-all=build/vec-p1.txt
VEC_V1 := -fopt-info-vec-all=build/vec-v1.txt

VARIANTS := s0 a0 a1 p1 v1 v2

.PHONY: all variants program test micro clean dirs

all: program

program: build/program

variants: $(addprefix build/bench-simd-,$(VARIANTS))

build:
	mkdir -p build

build/program: $(PROGRAM_SRC) $(HEADERS) | build
	$(CXX) $(BASE) -O3 -march=native -DPRS_SIMD_MODE=0 $(PROGRAM_SRC) -o $@

# ---------------------------------------------------------------------------
# Variant benchmark binaries
# ---------------------------------------------------------------------------

build/bench-simd-s0: $(BENCH_SRC) $(HEADERS) | build
	$(CXX) $(BASE) $(SCALAR_FLAGS) -DPRS_SIMD_MODE=0 $(BENCH_SRC) -o $@

build/bench-simd-a0: $(BENCH_SRC) $(HEADERS) | build
	$(CXX) $(BASE) $(ISA_FLAGS) -DPRS_SIMD_MODE=0 $(BENCH_SRC) -o $@

build/bench-simd-a1: $(BENCH_SRC) $(HEADERS) | build
	$(CXX) $(BASE) $(AUTO_FLAGS) $(VEC_A1) -DPRS_SIMD_MODE=0 $(BENCH_SRC) -o $@

build/bench-simd-p1: $(BENCH_SRC) $(HEADERS) | build
	$(CXX) $(BASE) $(AUTO_FLAGS) $(VEC_P1) -DPRS_SIMD_MODE=1 $(BENCH_SRC) -o $@

build/bench-simd-v1: $(BENCH_SRC) $(HEADERS) | build
	$(CXX) $(BASE) $(AVX2_FLAGS) $(VEC_V1) -DPRS_SIMD_MODE=2 $(BENCH_SRC) -o $@

build/bench-simd-v2: $(BENCH_SRC) $(HEADERS) | build
	$(CXX) $(BASE) $(AVX2_FLAGS) -DPRS_SIMD_MODE=3 $(BENCH_SRC) -o $@

# ---------------------------------------------------------------------------
# Kernel tests
# ---------------------------------------------------------------------------

build/test-kernels-s0: tests/test_simd_kernels.cpp include/simd_kernels.hpp | build
	$(CXX) $(BASE) $(SCALAR_FLAGS) -DPRS_SIMD_MODE=0 $< -o $@

build/test-kernels-p1: tests/test_simd_kernels.cpp include/simd_kernels.hpp | build
	$(CXX) $(BASE) $(AUTO_FLAGS) -DPRS_SIMD_MODE=1 $< -o $@

build/test-kernels-v1: tests/test_simd_kernels.cpp include/simd_kernels.hpp | build
	$(CXX) $(BASE) $(AVX2_FLAGS) -DPRS_SIMD_MODE=2 $< -o $@

build/test-kernels-v2: tests/test_simd_kernels.cpp include/simd_kernels.hpp | build
	$(CXX) $(BASE) $(AVX2_FLAGS) -DPRS_SIMD_MODE=3 $< -o $@

test: build/test-kernels-s0 build/test-kernels-p1 build/test-kernels-v1 build/test-kernels-v2
	./build/test-kernels-s0
	./build/test-kernels-p1
	./build/test-kernels-v1
	./build/test-kernels-v2

micro: variants
	@mkdir -p results/raw
	@for v in $(VARIANTS); do \
		echo "== micro $$v =="; \
		./build/bench-simd-$$v --variant $$v --micro --csv results/raw/micro-$$v.csv; \
	done

clean:
	rm -rf build results/raw
