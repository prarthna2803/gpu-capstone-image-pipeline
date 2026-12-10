PYTHON ?= python3
CXX = nvcc
CXXFLAGS = --std=c++17 -O3 -Wno-deprecated-gpu-targets -I/usr/local/cuda/include
OPENCV_FLAGS = $(shell pkg-config --cflags --libs opencv4 2>/dev/null || pkg-config --cflags --libs opencv)

TARGET = bin/capstone_pipeline.exe
SRC = src/main.cu

.PHONY: all apple cuda run clean dirs

all: apple

dirs:
	mkdir -p data output bin

apple: dirs
	$(PYTHON) src/run_apple_gpu.py $(ARGS)

cuda: dirs $(SRC) src/kernels.cuh
	$(CXX) $(SRC) $(CXXFLAGS) $(OPENCV_FLAGS) -lcuda -o $(TARGET)

run: apple

clean:
	rm -f $(TARGET)
