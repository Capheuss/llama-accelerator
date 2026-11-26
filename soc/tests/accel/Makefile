# Standalone accelerator test (#18).
#   make check [VECTORS=<dir>] [GEMV=<kernel dir>]   host: accel_test against the HLS kernel in C simulation
#                                (accel_dev_stub.cpp); GEMV defaults to soc/hls/gemv (v1). Each kernel
#                                builds in its own bin/host/<kernel dir name>/
#   make check CORE=<core> [GEMV=...]   accel_test --core <core> (accel_core.h: v2, A16Q8, A16Q4). For a
#                                v3 core GEMV defaults to model: the golden model as the device
#                                (accel_dev_model.c), in bin/host/model-<core>/, until its kernel exists
#   make ARM=1                    board binary bin/arm/accel_test (driver backend, accel_dev_board.c); one
#                                binary for every core (--core on the board)
ACCEL_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
SOC_DIR   := $(abspath $(ACCEL_DIR)/../..)
GOLDEN    := $(SOC_DIR)/golden
# The kernel the host stub runs: v1 by default; GEMV=$(SOC_DIR)/hls/gemv_v2 for v2 (#75). The board
# binary is the same for both.
CORE      ?= v2
ifeq ($(CORE),v2)
GEMV      ?= $(SOC_DIR)/hls/gemv
else
GEMV      ?= model
endif
DRIVER    := $(SOC_DIR)/driver
XILINX    ?= /usr/local/packages/Xilinx_2022.2
HLS_INC   ?= $(XILINX)/Vitis_HLS/2022.2/include
XILINX_GNU ?= $(XILINX)/Vitis/2022.2/gnu/aarch64/lin/aarch64-linux
VECTORS   ?=

ifeq ($(ARM),1)
CC      := $(XILINX_GNU)/bin/aarch64-linux-gnu-gcc
SYSROOT := --sysroot=$(XILINX_GNU)/aarch64-xilinx-linux
BIN     ?= $(ACCEL_DIR)/bin/arm
else
# One directory per kernel, so switching GEMV can never link the other kernel's objects (#78).
ifeq ($(GEMV),model)
BIN     ?= $(ACCEL_DIR)/bin/host/model-$(CORE)
else
BIN     ?= $(ACCEL_DIR)/bin/host/$(notdir $(abspath $(GEMV)))
endif
endif

CFLAGS     ?= -std=c11 -O2 -Wall -Wextra -Werror
CXXFLAGS   ?= -std=c++14 -O2 -Wall
# Kept apart so a command-line CFLAGS cannot drop them: unfused FP for the golden model, the sysroot.
REQ_CFLAGS := -ffp-contract=off $(SYSROOT) -I$(ACCEL_DIR) -I$(GOLDEN)

.PHONY: all check clean
all: $(BIN)/accel_test

$(BIN):
	mkdir -p $@

$(BIN)/gemv_q8_0.o: $(GOLDEN)/gemv_q8_0.c $(GOLDEN)/gemv_q8_0.h $(GOLDEN)/soc_accel_regs.h | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) -c $< -o $@

$(BIN)/gemv_exact.o: $(GOLDEN)/gemv_exact.c $(GOLDEN)/gemv_exact.h $(GOLDEN)/gemv_q8_0.h $(GOLDEN)/soc_accel_regs.h | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) -c $< -o $@

# The engine's golden model and the GGUF loader, for --engine (every build, the board's included).
$(BIN)/engine.o: $(GOLDEN)/engine.c $(GOLDEN)/engine.h $(GOLDEN)/soc_accel_v3.h | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) -c $< -o $@

$(BIN)/model_gguf.o: $(GOLDEN)/model_gguf.c $(GOLDEN)/model_gguf.h $(GOLDEN)/engine.h | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) -c $< -o $@

GOLDEN_OBJS := $(BIN)/gemv_q8_0.o $(BIN)/gemv_exact.o $(BIN)/engine.o $(BIN)/model_gguf.o

$(BIN)/accel_test.o: $(ACCEL_DIR)/accel_test.c $(ACCEL_DIR)/accel_dev.h $(ACCEL_DIR)/accel_core.h $(GOLDEN)/gemv_q8_0.h $(GOLDEN)/gemv_exact.h | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) -c $< -o $@

ifeq ($(ARM),1)
$(BIN)/accel_dev.o: $(ACCEL_DIR)/accel_dev_board.c $(ACCEL_DIR)/accel_dev.h $(DRIVER)/soc_accel_uapi.h | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) -I$(DRIVER) -c $< -o $@

$(BIN)/accel_test: $(BIN)/accel_test.o $(BIN)/accel_dev.o $(GOLDEN_OBJS)
	$(CC) $(SYSROOT) $^ -lm -o $@
else ifeq ($(GEMV),model)
$(BIN)/accel_dev.o: $(ACCEL_DIR)/accel_dev_model.c $(ACCEL_DIR)/accel_dev.h $(ACCEL_DIR)/accel_core.h $(GOLDEN)/gemv_exact.h | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) -DACCEL_MODEL_CORE='"$(CORE)"' -c $< -o $@

$(BIN)/accel_test: $(BIN)/accel_test.o $(BIN)/accel_dev.o $(GOLDEN_OBJS)
	$(CC) $^ -lm -o $@

check: $(BIN)/accel_test
	$(BIN)/accel_test --core $(CORE) --quick $(if $(VECTORS),--vectors $(VECTORS))
else
$(BIN)/accel_dev.o: $(ACCEL_DIR)/accel_dev_stub.cpp $(ACCEL_DIR)/accel_dev.h $(ACCEL_DIR)/accel_core.h $(GEMV)/soc_gemv.h | $(BIN)
	$(CXX) $(CXXFLAGS) -ffp-contract=off -I$(ACCEL_DIR) -I$(GEMV) -I$(GOLDEN) -I$(HLS_INC) -DACCEL_STUB_CORE='"$(CORE)"' -c $< -o $@

# A v3 kernel brings the shared engine (soc/hls/gemv_v3/engine/) and its generated ROM tables.
ENGINE_SRC := $(wildcard $(GEMV)/../engine/engine.cpp)
ENGINE_OBJ := $(if $(ENGINE_SRC),$(BIN)/engine_hls.o)

$(BIN)/engine_tables.h: $(GEMV)/../engine/gen_tables.c $(BIN)/engine.o $(BIN)/gemv_exact.o $(BIN)/gemv_q8_0.o
	$(CC) $(CFLAGS) $(REQ_CFLAGS) $< $(BIN)/engine.o $(BIN)/gemv_exact.o $(BIN)/gemv_q8_0.o -lm -o $(BIN)/gen_tables
	$(BIN)/gen_tables $@

$(BIN)/engine_hls.o: $(GEMV)/../engine/engine.cpp $(BIN)/engine_tables.h | $(BIN)
	$(CXX) -std=c++14 -O2 -ffp-contract=off -I$(GEMV) -I$(GEMV)/../engine -I$(BIN) -I$(GOLDEN) -I$(HLS_INC) -c $< -o $@

$(BIN)/soc_gemv.o: $(GEMV)/soc_gemv.cpp $(GEMV)/soc_gemv.h | $(BIN)
	$(CXX) -std=c++14 -O2 -ffp-contract=off -I$(GEMV) $(if $(ENGINE_SRC),-I$(GEMV)/../engine) -I$(GOLDEN) -I$(HLS_INC) -c $< -o $@

$(BIN)/accel_test: $(BIN)/accel_test.o $(BIN)/accel_dev.o $(BIN)/soc_gemv.o $(ENGINE_OBJ) $(GOLDEN_OBJS)
	$(CXX) $^ -lm -o $@

check: $(BIN)/accel_test
	$(BIN)/accel_test --core $(CORE) --quick $(if $(VECTORS),--vectors $(VECTORS))
endif

clean:
	rm -rf $(ACCEL_DIR)/bin
