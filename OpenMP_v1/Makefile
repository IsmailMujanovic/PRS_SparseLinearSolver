CXX ?= c++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -fopenmp -Iinclude

PREFETCH ?= 0
PREFETCH_DISTANCE ?= 8
PREFETCH_SITES ?= 1
PREFETCH_WRITE_HINT ?= 1
PREFETCH_FLAGS := -DPRS_ENABLE_PREFETCH=$(PREFETCH) \
                  -DPRS_PREFETCH_DISTANCE=$(PREFETCH_DISTANCE) \
                  -DPRS_PREFETCH_SITES=$(PREFETCH_SITES) \
                  -DPRS_PREFETCH_WRITE_HINT=$(PREFETCH_WRITE_HINT)

SUPERLU_PREFIX := $(shell brew --prefix superlu 2>/dev/null)
OPENBLAS_PREFIX := $(shell brew --prefix openblas 2>/dev/null)

ifneq ($(strip $(SUPERLU_PREFIX)),)
    ifeq ($(wildcard $(SUPERLU_PREFIX)/include/slu_zdefs.h),)
        SUPERLU_PREFIX :=
    endif
endif

ifneq ($(strip $(OPENBLAS_PREFIX)),)
    ifeq ($(wildcard $(OPENBLAS_PREFIX)/lib/libopenblas.*),)
        OPENBLAS_PREFIX :=
    endif
endif

SUPERLU_CFLAGS ?=
SUPERLU_LIBS ?=
BLAS_LIBS ?= -lopenblas

ifeq ($(strip $(SUPERLU_CFLAGS)),)
    SUPERLU_CFLAGS := $(shell pkg-config --cflags superlu 2>/dev/null)
endif

ifeq ($(strip $(SUPERLU_LIBS)),)
    SUPERLU_LIBS := $(shell pkg-config --libs superlu 2>/dev/null)
endif

ifeq ($(strip $(SUPERLU_CFLAGS)),)
    ifneq ($(strip $(SUPERLU_PREFIX)),)
        ifneq ($(wildcard $(SUPERLU_PREFIX)/include/slu_zdefs.h),)
            SUPERLU_CFLAGS := -I$(SUPERLU_PREFIX)/include
        endif
    endif
endif

ifeq ($(strip $(SUPERLU_CFLAGS)),)
    ifneq ($(wildcard /usr/include/superlu/slu_zdefs.h),)
        SUPERLU_CFLAGS := -I/usr/include/superlu
    else ifneq ($(wildcard /usr/local/include/superlu/slu_zdefs.h),)
        SUPERLU_CFLAGS := -I/usr/local/include/superlu
    else ifneq ($(wildcard /usr/include/slu_zdefs.h),)
        SUPERLU_CFLAGS := -I/usr/include
    else ifneq ($(wildcard /usr/local/include/slu_zdefs.h),)
        SUPERLU_CFLAGS := -I/usr/local/include
    endif
endif

ifeq ($(strip $(SUPERLU_LIBS)),)
    ifneq ($(strip $(SUPERLU_PREFIX)),)
        SUPERLU_LIBS := -L$(SUPERLU_PREFIX)/lib -lsuperlu
    else
        SUPERLU_LIBS := -lsuperlu
    endif
endif

ifeq ($(strip $(OPENBLAS_PREFIX)),)
    OPENBLAS_PREFIX := /usr
endif

BENCH_CPPFLAGS := $(SUPERLU_CFLAGS)
BENCH_LDFLAGS := $(SUPERLU_LIBS) -L$(OPENBLAS_PREFIX)/lib
BENCH_LDLIBS := $(BLAS_LIBS)

BENCH_RPATH :=
ifneq ($(strip $(SUPERLU_PREFIX)),)
    ifneq ($(SUPERLU_PREFIX),/usr)
        BENCH_RPATH += -Wl,-rpath,$(SUPERLU_PREFIX)/lib
    endif
endif
ifneq ($(OPENBLAS_PREFIX),/usr)
    BENCH_RPATH += -Wl,-rpath,$(OPENBLAS_PREFIX)/lib
endif

SRC := src/matrix.cpp src/amd.cpp src/md.cpp src/permute.cpp src/symbolic.cpp src/numeric.cpp
PROGRAM_SRC := src/main.cpp src/validate.cpp $(SRC)
PEGASE_2_SRC := src/main.cpp src/validate.cpp matrices/pegase_2_complex_csc.cpp $(SRC)
PEGASE_6_SRC := src/main.cpp src/validate.cpp matrices/pegase_6_complex_csc.cpp $(SRC)
PEGASE_8_SRC := src/main.cpp src/validate.cpp matrices/pegase_8_complex_csc.cpp $(SRC)
BENCH_SRC := benchmark/bench_superlu.cpp benchmark/superlu_adapter.cpp $(SRC)
PHASE_BENCH_SRC := benchmark/bench_phases.cpp $(SRC)
BENCH_EIGEN_SRC := ../benchmark/bench_eigen.cpp ../benchmark/eigen_adapter.cpp $(SRC)
HEADERS := $(wildcard include/*.hpp) benchmark/superlu_adapter.hpp ../benchmark/eigen_adapter.hpp

EIGEN_INCLUDE ?= ../third_party/eigen
EIGEN_CFLAGS ?= -I$(EIGEN_INCLUDE)

MKL_INCLUDE ?= /usr/include/mkl
MKL_LIBS ?= -lmkl_intel_lp64 -lmkl_gnu_thread -lmkl_core -lpthread -lm -ldl
MKL_CFLAGS :=
MKL_LINK_LIBS :=
ifneq ($(wildcard $(MKL_INCLUDE)/mkl_pardiso.h),)
    MKL_CFLAGS += -I$(MKL_INCLUDE) -DPRS_HAVE_MKL=1
    MKL_LINK_LIBS := $(MKL_LIBS)
endif

.PHONY: all program program_pegase_2 program_pegase_6 program_pegase_8 convert_matrices bench bench_phases bench-eigen run clean

all: program

program: build/program

program_pegase_2: build/program_pegase_2

program_pegase_6: build/program_pegase_6

program_pegase_8: build/program_pegase_8

convert_matrices: build/convert_matrices

bench: build/bench

bench_phases: build/bench_phases

build/convert_matrices: tools/convert_matrices.cpp src/matrix.cpp include/matrix.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) tools/convert_matrices.cpp src/matrix.cpp -o $@

build/program: $(PROGRAM_SRC) $(HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(PREFETCH_FLAGS) $(PROGRAM_SRC) -o $@

build/program_pegase_2: $(PEGASE_2_SRC) $(HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(PREFETCH_FLAGS) -DPRS_ENABLE_PROFILE=1 -DPRS_WITH_PEGASE_MATRICES=1 -DPRS_PEGASE_MATRIX=2 $(PEGASE_2_SRC) -o $@

build/program_pegase_6: $(PEGASE_6_SRC) $(HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(PREFETCH_FLAGS) -DPRS_ENABLE_PROFILE=1 -DPRS_WITH_PEGASE_MATRICES=1 -DPRS_PEGASE_MATRIX=6 $(PEGASE_6_SRC) -o $@

build/program_pegase_8: $(PEGASE_8_SRC) $(HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(PREFETCH_FLAGS) -DPRS_ENABLE_PROFILE=1 -DPRS_WITH_PEGASE_MATRICES=1 -DPRS_PEGASE_MATRIX=8 $(PEGASE_8_SRC) -o $@

build/bench: $(BENCH_SRC) $(HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(PREFETCH_FLAGS) $(BENCH_CPPFLAGS) $(BENCH_SRC) $(BENCH_LDFLAGS) $(BENCH_RPATH) $(BENCH_LDLIBS) -o $@

build/bench_phases: $(PHASE_BENCH_SRC) $(HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(PREFETCH_FLAGS) $(PHASE_BENCH_SRC) -o $@

build/bench-eigen: $(BENCH_EIGEN_SRC) $(HEADERS)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -DNDEBUG -I../benchmark $(EIGEN_CFLAGS) $(MKL_CFLAGS) $(PREFETCH_FLAGS) $(BENCH_EIGEN_SRC) $(MKL_LINK_LIBS) -o $@

bench-eigen: build/bench-eigen

run: build/bench
	./benchmark/run.sh

clean:
	rm -rf build
