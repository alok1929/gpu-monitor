CUDA_HOME ?= /usr/local/cuda
NVCC      := $(CUDA_HOME)/bin/nvcc

NVCC_FLAGS := -O2 -std=c++17

.PHONY: all clean run

all: matmul

matmul: matmul.cu
	$(NVCC) $(NVCC_FLAGS) -o $@ $<

run: matmul
	./matmul

clean:
	rm -f matmul