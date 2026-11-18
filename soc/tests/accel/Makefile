# Standalone accelerator test (#18).
#   make check [VECTORS=<dir>] [GEMV=<kernel dir>]   host: accel_test against the HLS kernel in C simulation
#                                (accel_dev_stub.cpp); GEMV defaults to soc/hls/gemv (v1). Each kernel
#                                builds in its own bin/host/<kernel dir name>/
#   make ARM=1                    board binary bin/arm/accel_test (driver backend, accel_dev_board.c)
ACCEL_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
SOC_DIR   := $(abspath $(ACCEL_DIR)/../..)
GOLDEN    := $(SOC_DIR)/golden
# The kernel the host stub runs: v1 by default; GEMV=$(SOC_DIR)/hls/gemv_v2 for v2 (#75). The board
# binary is the same for both.
GEMV      ?= $(SOC_DIR)/hls/gemv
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
BIN     ?= $(ACCEL_DIR)/bin/host/$(notdir $(abspath $(GEMV)))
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

$(BIN)/accel_test.o: $(ACCEL_DIR)/accel_test.c $(ACCEL_DIR)/accel_dev.h $(GOLDEN)/gemv_q8_0.h $(GOLDEN)/gemv_exact.h | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) -c $< -o $@

ifeq ($(ARM),1)
$(BIN)/accel_dev.o: $(ACCEL_DIR)/accel_dev_board.c $(ACCEL_DIR)/accel_dev.h $(DRIVER)/soc_accel_uapi.h | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) -I$(DRIVER) -c $< -o $@

$(BIN)/accel_test: $(BIN)/accel_test.o $(BIN)/accel_dev.o $(BIN)/gemv_q8_0.o
	$(CC) $(SYSROOT) $^ -lm -o $@
else
$(BIN)/accel_dev.o: $(ACCEL_DIR)/accel_dev_stub.cpp $(ACCEL_DIR)/accel_dev.h $(GEMV)/soc_gemv.h | $(BIN)
	$(CXX) $(CXXFLAGS) -ffp-contract=off -I$(ACCEL_DIR) -I$(GEMV) -I$(GOLDEN) -I$(HLS_INC) -c $< -o $@

$(BIN)/soc_gemv.o: $(GEMV)/soc_gemv.cpp $(GEMV)/soc_gemv.h | $(BIN)
	$(CXX) -std=c++14 -O2 -ffp-contract=off -I$(GEMV) -I$(GOLDEN) -I$(HLS_INC) -c $< -o $@

$(BIN)/accel_test: $(BIN)/accel_test.o $(BIN)/accel_dev.o $(BIN)/soc_gemv.o $(BIN)/gemv_q8_0.o
	$(CXX) $^ -lm -o $@

check: $(BIN)/accel_test
	$(BIN)/accel_test --quick $(if $(VECTORS),--vectors $(VECTORS))
endif

clean:
	rm -rf $(ACCEL_DIR)/bin
