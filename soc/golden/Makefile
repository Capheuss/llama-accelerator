# GEMV golden model and its test.
#   make check                         host build, golden model only
#   make check GGML_BUILD=<dir>        also compare against ggml (static ggml-cpu and ggml-base from <dir>)
#   make check LAB2_PART3=<dir>        also compare against the Lab 2 part 3 scalar kernel
#   make ARM=1 ...                     cross-build with the Xilinx 2022.2 AArch64 toolchain (run on the board)
#   make vectors MODEL=<gguf> VECTORS=<dir>   write test vectors (outside the repository)
#   make check-exact [GGML_BUILD=<dir>]         exact fixed-point golden model (#104): its test, then the
#                                               arbitrary-precision check (check_exact.py)
#   make golden-vectors LLAMA_BUILD=<dir> MODELS="<gguf> ..." HARNESS=<dir> [GOLDEN_OUT=<dir>]
#                                               #104's vectors and reference tensors from real model runs,
#                                               checked, plus vectors-manifest.json
#   make check-engine [GOLDEN_OUT=<#104's vectors>] MODEL_DIR=<gguf dir>   #81 Part B: the engine golden model's
#                                               stages against #104's whole-model reference tensors
#   make check-model-gguf                       #119: the norm rescale in soc_eng_model_from_gguf, on
#                                               synthetic models (no files needed)
#   make a16-vectors [GOLDEN_OUT=<dir>] [A16_OUT=<dir>]   #81: A16-activation copies of those vectors (inputs
#                                               from the F32 reference tensors), re-checked; A16_OUT
#                                               defaults to soc/golden/vectors-a16 (git-ignored)
#   GOLDEN_OUT defaults to soc/golden/vectors (git-ignored), where #104's vectors are downloaded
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
# Lab 2 part 5's quants_hls_fixed (HLS C simulation), compared bit for bit by check-exact when present.
LAB2_PART5 ?= $(REPO_DIR)/../Lab2/part5
HLS_INC    ?= /usr/local/packages/Xilinx_2022.2/Vitis_HLS/2022.2/include
GGML_BUILD ?=
PYTHON     ?= python3
VECTORS    ?=
MODEL      ?=

LLAMA_BUILD ?=
MODELS      ?=
HARNESS     ?=
# #104's vectors: downloaded or generated into soc/golden/vectors/ (git-ignored), as soc/golden/README.md says.
GOLDEN_OUT  ?= $(GOLDEN_DIR)/vectors
# A16 vectors go next to the golden model by default; *.bin is git-ignored, so they are never committed.
A16_OUT     ?= $(GOLDEN_DIR)/vectors-a16
MODEL_DIR   ?=
CAPTURE_PROMPTS := hellaswag arc_easy ifeval

OBJS := $(BIN)/gemv_q8_0.o $(BIN)/test_gemv_q8_0.o
EXACT_OBJS := $(BIN)/gemv_exact.o $(BIN)/gemv_q8_0.o $(BIN)/test_gemv_exact.o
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

.PHONY: all check check-exact check-engine check-model-gguf vectors golden-vectors a16-vectors clean FORCE
all: $(BIN)/test_gemv_q8_0 $(BIN)/test_gemv_exact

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

$(BIN)/gemv_exact.o: $(GOLDEN_DIR)/gemv_exact.c $(GOLDEN_DIR)/gemv_exact.h $(GOLDEN_DIR)/gemv_q8_0.h $(GOLDEN_DIR)/soc_accel_regs.h $(BIN)/config.stamp | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) -c $< -o $@

$(BIN)/test_gemv_exact.o: $(GOLDEN_DIR)/test_gemv_exact.c $(GOLDEN_DIR)/gemv_exact.h $(GOLDEN_DIR)/gemv_q8_0.h $(GOLDEN_DIR)/soc_accel_regs.h $(BIN)/config.stamp | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) $(TFLAGS) -c $< -o $@

$(BIN)/test_gemv_exact: $(EXACT_OBJS) $(BIN)/config.stamp
	$(LINK) $(EXACT_OBJS) $(LDLIBS) -o $@

# Lab 2 kernel keeps its own ggml-style name; rename it so it can link next to ggml
$(BIN)/lab2_quants.o: $(LAB2_PART3)/quants_modified.c $(BIN)/config.stamp | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) -Wno-error -Dggml_vec_dot_q8_0_q8_0=lab2_vec_dot_q8_0_q8_0 -c $< -o $@

$(BIN)/test_gemv_q8_0: $(OBJS) $(BIN)/config.stamp
	$(LINK) $(OBJS) $(LDLIBS) -o $@

check: $(BIN)/test_gemv_q8_0
	$(BIN)/test_gemv_q8_0 $(if $(VECTORS),$(wildcard $(VECTORS)/*.bin))

check-exact: $(BIN)/test_gemv_exact
	$(BIN)/test_gemv_exact --cases $(BIN)/exact_cases.bin
	$(PYTHON) $(GOLDEN_DIR)/check_exact.py $(BIN)/exact_cases.bin
ifneq ($(and $(wildcard $(LAB2_PART5)/quants_hls_fixed.cpp),$(wildcard $(HLS_INC)/ap_fixed.h)),)
	$(CXX) -std=c++14 -O2 -Wall -Wextra -Wno-unknown-pragmas -ffp-contract=off -I$(LAB2_PART5) -isystem $(HLS_INC) \
		$(LAB2_PART5)/quants_hls_fixed.cpp $(GOLDEN_DIR)/test_lab2_fixed.cpp -o $(BIN)/test_lab2_fixed
	$(BIN)/test_lab2_fixed $(BIN)/exact_cases.bin
else
	@echo "check-exact: Lab 2 part 5 comparison skipped (set LAB2_PART5=<lab repo>/Lab2/part5 and HLS_INC)"
endif

# capture_vectors links a static CMake build of this repo (libllama and ggml), without the accelerator HAL:
#   cmake -S . -B <dir> -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DGGML_SOC_ACCEL=OFF -DLLAMA_CURL=OFF \
#         -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF \
#         -DCMAKE_BUILD_TYPE=Release && cmake --build <dir> --target llama ggml ggml-cpu ggml-base
LLAMA_LIBS = $(LLAMA_BUILD)/src/libllama.a $(LLAMA_BUILD)/ggml/src/libggml.a $(LLAMA_BUILD)/ggml/src/libggml-cpu.a \
	$(LLAMA_BUILD)/ggml/src/libggml-base.a
$(BIN)/capture_vectors: $(GOLDEN_DIR)/capture_vectors.cpp $(BIN)/gemv_exact.o $(BIN)/gemv_q8_0.o $(LLAMA_LIBS) | $(BIN)
	$(CXX) -std=c++17 -O2 -Wall -Wextra -I$(GOLDEN_DIR) -I$(REPO_DIR)/include -I$(REPO_DIR)/ggml/include $< \
		$(BIN)/gemv_exact.o $(BIN)/gemv_q8_0.o $(LLAMA_LIBS) -lstdc++fs -lpthread -ldl -lm -o $@

golden-vectors: $(BIN)/capture_vectors $(BIN)/test_gemv_exact
	@test -n "$(LLAMA_BUILD)" -a -n "$(MODELS)" -a -n "$(HARNESS)" -a -n "$(GOLDEN_OUT)" || \
		{ echo "set LLAMA_BUILD, MODELS, HARNESS and GOLDEN_OUT"; exit 2; }
	$(PYTHON) $(GOLDEN_DIR)/make_prompts.py $(HARNESS) $(GOLDEN_OUT)/prompts
	set -e; for m in $(MODELS); do for p in $(CAPTURE_PROMPTS); do \
		$(BIN)/capture_vectors $$m $(GOLDEN_OUT)/prompts/$$p.txt $(GOLDEN_OUT)/$$(basename $$m .gguf)/$$p \
			2> $(GOLDEN_OUT)/capture-$$(basename $$m .gguf)-$$p.log; done; done
	$(BIN)/test_gemv_exact $$(find $(GOLDEN_OUT) -name '*.bin' | sort)
	$(PYTHON) $(GOLDEN_DIR)/make_manifest.py $(GOLDEN_OUT) $(GOLDEN_DIR)/vectors-manifest.json

$(BIN)/engine.o: $(GOLDEN_DIR)/engine.c $(GOLDEN_DIR)/engine.h $(GOLDEN_DIR)/gemv_exact.h $(GOLDEN_DIR)/soc_accel_regs.h $(BIN)/config.stamp | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) -c $< -o $@

$(BIN)/model_gguf.o: $(GOLDEN_DIR)/model_gguf.c $(GOLDEN_DIR)/model_gguf.h $(GOLDEN_DIR)/engine.h $(BIN)/config.stamp | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) -c $< -o $@

$(BIN)/test_engine: $(GOLDEN_DIR)/test_engine.c $(GOLDEN_DIR)/engine.h $(GOLDEN_DIR)/model_gguf.h $(BIN)/engine.o $(BIN)/model_gguf.o $(BIN)/gemv_exact.o $(BIN)/gemv_q8_0.o $(BIN)/config.stamp | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) $< $(BIN)/engine.o $(BIN)/model_gguf.o $(BIN)/gemv_exact.o $(BIN)/gemv_q8_0.o -lm -o $@

$(BIN)/test_model_gguf: $(GOLDEN_DIR)/test_model_gguf.c $(GOLDEN_DIR)/engine.h $(GOLDEN_DIR)/model_gguf.h $(BIN)/engine.o $(BIN)/model_gguf.o $(BIN)/gemv_exact.o $(BIN)/gemv_q8_0.o $(BIN)/config.stamp | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) $< $(BIN)/engine.o $(BIN)/model_gguf.o $(BIN)/gemv_exact.o $(BIN)/gemv_q8_0.o -lm -o $@

check-model-gguf: $(BIN)/test_model_gguf
	$(BIN)/test_model_gguf

check-engine: $(BIN)/test_engine
	@test -n "$(GOLDEN_OUT)" -a -n "$(MODEL_DIR)" || { echo "set GOLDEN_OUT=<#104's vectors> and MODEL_DIR=<gguf dir>"; exit 2; }
	$(BIN)/test_engine $(GOLDEN_OUT) $(MODEL_DIR)

$(BIN)/make_a16_vectors: $(GOLDEN_DIR)/make_a16_vectors.c $(BIN)/gemv_exact.o $(BIN)/gemv_q8_0.o $(BIN)/config.stamp | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) $< $(BIN)/gemv_exact.o $(BIN)/gemv_q8_0.o -lm -o $@

a16-vectors: $(BIN)/make_a16_vectors $(BIN)/test_gemv_exact
	@test -n "$(GOLDEN_OUT)" -a -n "$(A16_OUT)" || { echo "set GOLDEN_OUT=<#104's vectors> and A16_OUT=<dir>"; exit 2; }
	set -e; for d in $$(cd $(GOLDEN_OUT) && find . -mindepth 3 -maxdepth 3 -type d \( -name pp -o -name dec0 \) | sort); do \
		mkdir -p $(A16_OUT)/$$d; $(BIN)/make_a16_vectors $(GOLDEN_OUT)/$$d $(A16_OUT)/$$d; done
	$(BIN)/test_gemv_exact $$(find $(A16_OUT) -name '*.bin' | sort)

vectors:
	@test -n "$(MODEL)" -a -n "$(VECTORS)" || { echo "set MODEL=<gguf> and VECTORS=<dir>"; exit 2; }
	$(PYTHON) $(GOLDEN_DIR)/dump_vectors.py $(MODEL) --out $(VECTORS)

clean:
	rm -rf $(GOLDEN_DIR)/bin
