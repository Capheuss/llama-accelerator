# The whole-model engine, v4 (#125; v3: #81 Part B), with the A16Q4 core.
#   make csim [DESIGN=A16Q4] MODEL=<gguf> RUN=<#104 run dir> [N=8]   C simulation: the engine with the
#            design's core against soc_eng_forward, bit exact, N tokens of the run's prompt
#            [HLS_CFLAGS=-DSOC_GEMV_KV8=1 BIN=bin/A16Q4-kv8]   the A8 KV build (#125)
#   make tables                                                    the generated ROM header only
ENGINE_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
GOLDEN     := $(abspath $(ENGINE_DIR)/../../../golden)
DESIGN     ?= A16Q4
CORE_DIR   := $(abspath $(ENGINE_DIR)/../$(DESIGN))
XILINX     ?= /usr/local/packages/Xilinx_2022.2
HLS_INC    ?= $(XILINX)/Vitis_HLS/2022.2/include
BIN        ?= $(ENGINE_DIR)/bin/$(DESIGN)
MODEL      ?=
RUN        ?=
N          ?= 8
HLS_CFLAGS ?=

CFLAGS   := -std=c11 -O2 -ffp-contract=off -I$(GOLDEN)
CXXFLAGS := -std=c++14 -O2 -ffp-contract=off -I$(ENGINE_DIR) -I$(BIN) -I$(CORE_DIR) -I$(GOLDEN) -I$(HLS_INC) $(HLS_CFLAGS)
GOLDEN_OBJS := $(BIN)/gemv_q8_0.o $(BIN)/gemv_exact.o $(BIN)/engine.o $(BIN)/model_gguf.o

.PHONY: csim tables clean
.DEFAULT_GOAL := csim

$(BIN):
	mkdir -p $@

$(BIN)/%.o: $(GOLDEN)/%.c $(wildcard $(GOLDEN)/*.h) | $(BIN)
	$(CC) $(CFLAGS) -c $< -o $@

$(BIN)/gen_tables: $(ENGINE_DIR)/gen_tables.c $(BIN)/engine.o $(BIN)/gemv_exact.o $(BIN)/gemv_q8_0.o
	$(CC) $(CFLAGS) $< $(BIN)/engine.o $(BIN)/gemv_exact.o $(BIN)/gemv_q8_0.o -lm -o $@

$(BIN)/engine_tables.h: $(BIN)/gen_tables
	$(BIN)/gen_tables $@

tables: $(BIN)/engine_tables.h

$(BIN)/tb_engine: $(ENGINE_DIR)/tb_engine.cpp $(ENGINE_DIR)/engine.cpp $(ENGINE_DIR)/engine_core.h $(CORE_DIR)/soc_gemv.cpp \
	$(CORE_DIR)/soc_gemv.h $(BIN)/engine_tables.h $(GOLDEN_OBJS)
	$(CXX) $(CXXFLAGS) $(ENGINE_DIR)/tb_engine.cpp $(ENGINE_DIR)/engine.cpp $(CORE_DIR)/soc_gemv.cpp $(GOLDEN_OBJS) -lm -o $@

csim: $(BIN)/tb_engine
	@test -n "$(MODEL)" -a -n "$(RUN)" || { echo "set MODEL=<gguf> and RUN=<#104 run dir>"; exit 2; }
	$(BIN)/tb_engine $(MODEL) $(RUN) $(N)

clean:
	rm -rf $(ENGINE_DIR)/bin
