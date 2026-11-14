# GEMV golden model and its test.
#   make check                         host build, golden model only
#   make check GGML_BUILD=<dir>        also compare against ggml (static ggml-cpu and ggml-base from <dir>)
#   make check LAB2_PART3=<dir>        also compare against the Lab 2 part 3 scalar kernel
#   make ARM=1 ...                     cross-build with the Xilinx 2022.2 AArch64 toolchain (run on the board)
#   make vectors MODEL=<gguf> VECTORS=<dir>   write test vectors (outside the repository)
GOLDEN_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
REPO_DIR   := $(abspath $(GOLDEN_DIR)/../..)

XILINX_GNU ?= /usr/local/packages/Xilinx_2022.2/Vitis/2022.2/gnu/aarch64/lin/aarch64-linux
ifeq ($(ARM),1)
CC       := $(XILINX_GNU)/bin/aarch64-linux-gnu-gcc
CXX      := $(XILINX_GNU)/bin/aarch64-linux-gnu-g++
SYSROOT  := --sysroot=$(XILINX_GNU)/aarch64-xilinx-linux
BIN      ?= $(GOLDEN_DIR)/bin/arm
else
BIN      ?= $(GOLDEN_DIR)/bin/host
endif

CFLAGS   ?= -std=c11 -O2 -Wall -Wextra -Werror -pedantic
# Required whatever CFLAGS says (a command-line CFLAGS overrides += too): unfused FP, sysroot, include path.
# Placed after CFLAGS in every recipe so a -ffp-contract=fast in CFLAGS cannot win.
REQ_CFLAGS := -ffp-contract=off $(SYSROOT) -I$(GOLDEN_DIR)
LDLIBS   := -lm

LAB2_PART3 ?= $(REPO_DIR)/../Lab2/part3
GGML_BUILD ?=
PYTHON     ?= python3
VECTORS    ?=
MODEL      ?=

OBJS := $(BIN)/gemv_q8_0.o $(BIN)/test_gemv_q8_0.o
LINK := $(CC) $(SYSROOT)
ifneq ($(wildcard $(LAB2_PART3)/quants_modified.c),)
OBJS   += $(BIN)/lab2_quants.o
TFLAGS += -DSOC_GOLDEN_WITH_LAB2
endif
ifneq ($(GGML_BUILD),)
TFLAGS += -DSOC_GOLDEN_WITH_GGML
LDLIBS := $(GGML_BUILD)/ggml/src/libggml-cpu.a $(GGML_BUILD)/ggml/src/libggml-base.a -lpthread -lm
LINK   := $(CXX) $(SYSROOT)
endif

.PHONY: all check vectors clean FORCE
all: $(BIN)/test_gemv_q8_0

$(BIN):
	mkdir -p $@

# The build configuration. Every object and the link depend on this stamp, which is rewritten only
# when the configuration changes, so switching GGML_BUILD, LAB2_PART3, CFLAGS or the compiler rebuilds
# everything instead of reusing objects built without the reference.
CONFIG := $(CC) | $(CFLAGS) $(REQ_CFLAGS) | $(TFLAGS) | $(LINK) | $(LDLIBS) | $(LAB2_PART3)
$(BIN)/config.stamp: FORCE | $(BIN)
	@echo '$(CONFIG)' | cmp -s - $@ || echo '$(CONFIG)' > $@

$(BIN)/gemv_q8_0.o: $(GOLDEN_DIR)/gemv_q8_0.c $(GOLDEN_DIR)/gemv_q8_0.h $(GOLDEN_DIR)/soc_accel_regs.h $(BIN)/config.stamp | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) -c $< -o $@

$(BIN)/test_gemv_q8_0.o: $(GOLDEN_DIR)/test_gemv_q8_0.c $(GOLDEN_DIR)/gemv_q8_0.h $(GOLDEN_DIR)/soc_accel_regs.h $(BIN)/config.stamp | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) $(TFLAGS) -c $< -o $@

# Lab 2 kernel keeps its own ggml-style name; rename it so it can link next to ggml
$(BIN)/lab2_quants.o: $(LAB2_PART3)/quants_modified.c $(BIN)/config.stamp | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) -Wno-error -Dggml_vec_dot_q8_0_q8_0=lab2_vec_dot_q8_0_q8_0 -c $< -o $@

$(BIN)/test_gemv_q8_0: $(OBJS) $(BIN)/config.stamp
	$(LINK) $(OBJS) $(LDLIBS) -o $@

check: $(BIN)/test_gemv_q8_0
	$(BIN)/test_gemv_q8_0 $(if $(VECTORS),$(wildcard $(VECTORS)/*.bin))

vectors:
	@test -n "$(MODEL)" -a -n "$(VECTORS)" || { echo "set MODEL=<gguf> and VECTORS=<dir>"; exit 2; }
	$(PYTHON) $(GOLDEN_DIR)/dump_vectors.py $(MODEL) --out $(VECTORS)

clean:
	rm -rf $(GOLDEN_DIR)/bin
