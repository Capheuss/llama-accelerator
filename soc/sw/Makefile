# Pinned memory helper and its test (issue #11).
#   make check            host build, run with ordinary memory (no root needed)
#   make ARM=1            cross-build with the Xilinx 2022.2 AArch64 toolchain (run on the board)
SW_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))

XILINX_GNU ?= /usr/local/packages/Xilinx_2022.2/Vitis/2022.2/gnu/aarch64/lin/aarch64-linux
ifeq ($(ARM),1)
CC       := $(XILINX_GNU)/bin/aarch64-linux-gnu-gcc
SYSROOT  := --sysroot=$(XILINX_GNU)/aarch64-xilinx-linux
BIN      ?= $(SW_DIR)/bin/arm
else
BIN      ?= $(SW_DIR)/bin/host
endif

# CFLAGS may be overridden on the command line (make ARM=1 CFLAGS=-O0); the flags the build
# needs are kept apart so an override cannot drop them.
CFLAGS     ?= -std=c11 -O2 -Wall -Wextra -Werror -pedantic
ALL_CFLAGS  = $(CFLAGS) $(SYSROOT) -I$(SW_DIR)

.PHONY: all check clean
all: $(BIN)/test_pinned_mem

$(BIN):
	mkdir -p $@

$(BIN)/%.o: $(SW_DIR)/%.c $(SW_DIR)/pinned_mem.h | $(BIN)
	$(CC) $(ALL_CFLAGS) -c $< -o $@

$(BIN)/test_pinned_mem: $(BIN)/pinned_mem.o $(BIN)/test_pinned_mem.o
	$(CC) $(SYSROOT) $^ -o $@

# Host: no root, so huge pages and physical addresses are not expected; the fallback must work.
$(BIN)/test_cma_exclusion: $(SW_DIR)/test_cma_exclusion.c $(SW_DIR)/pinned_mem.c $(SW_DIR)/pinned_mem.h | $(BIN)
	$(CC) $(ALL_CFLAGS) $< -o $@

check: $(BIN)/test_pinned_mem $(BIN)/test_cma_exclusion
	$(BIN)/test_pinned_mem --mb 64 --fallback
	$(BIN)/test_cma_exclusion

clean:
	rm -rf $(SW_DIR)/bin
