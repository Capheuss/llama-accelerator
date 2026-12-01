# GEMV accelerator v4, A16Q4 design (#125; v3, #81, with the v4 engine): Q4_0 x A16, exact fixed point.
#   make csim [VECTORS=<dir>]   fast C simulation with g++ and the Vitis HLS headers (full set); VECTORS is
#                               searched for Q4_0 x A16 files (default soc/golden/vectors-a16/accel-lm-5M-QAT-Q4_0)
#   make quick                  the co-simulation set, in C
#   make hls                    Vitis HLS: csim, synthesis, co-simulation, IP export (run_hls.tcl)
GEMV_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
GOLDEN   := $(abspath $(GEMV_DIR)/../../../golden)
ENGINE   := $(abspath $(GEMV_DIR)/../engine)
XILINX   ?= /usr/local/packages/Xilinx_2022.2
HLS_INC  ?= $(XILINX)/Vitis_HLS/2022.2/include
VITIS_HLS ?= $(XILINX)/Vitis_HLS/2022.2/bin/vitis_hls
BIN      ?= $(GEMV_DIR)/bin
VECTORS  ?= $(GOLDEN)/vectors-a16/accel-lm-5M-QAT-Q4_0

CXXFLAGS := -std=c++14 -O2 -ffp-contract=off -I$(GEMV_DIR) -I$(ENGINE) -I$(BIN) -I$(GOLDEN) -I$(HLS_INC)
CFLAGS   := -std=c11 -O2 -ffp-contract=off -I$(GOLDEN)
GOLDEN_OBJS := $(BIN)/gemv_q8_0.o $(BIN)/gemv_exact.o $(BIN)/engine.o

.PHONY: csim quick hls clean
.DEFAULT_GOAL := csim

$(BIN):
	mkdir -p $@

$(BIN)/%.o: $(GOLDEN)/%.c $(GOLDEN)/gemv_q8_0.h $(GOLDEN)/gemv_exact.h $(GOLDEN)/engine.h $(GOLDEN)/soc_accel_v3.h $(GOLDEN)/soc_accel_regs.h | $(BIN)
	$(CC) $(CFLAGS) -c $< -o $@

# The engine's ROM tables, generated from the golden model (soc/hls/gemv_v4/engine/gen_tables.c).
$(BIN)/engine_tables.h: $(ENGINE)/gen_tables.c $(BIN)/engine.o $(BIN)/gemv_exact.o $(BIN)/gemv_q8_0.o
	$(CC) $(CFLAGS) $< $(BIN)/engine.o $(BIN)/gemv_exact.o $(BIN)/gemv_q8_0.o -lm -o $(BIN)/gen_tables
	$(BIN)/gen_tables $@

$(BIN)/tb_soc_gemv: $(GEMV_DIR)/soc_gemv.cpp $(GEMV_DIR)/tb_soc_gemv.cpp $(GEMV_DIR)/soc_gemv.h $(GOLDEN)/soc_accel_regs.h \
	$(GOLDEN)/soc_accel_v3.h $(GOLDEN)/gemv_exact.h $(ENGINE)/engine.cpp $(ENGINE)/engine_core.h $(BIN)/engine_tables.h $(GOLDEN_OBJS)
	$(CXX) $(CXXFLAGS) $(GEMV_DIR)/soc_gemv.cpp $(ENGINE)/engine.cpp $(GEMV_DIR)/tb_soc_gemv.cpp $(GOLDEN_OBJS) -o $@

csim: $(BIN)/tb_soc_gemv
	$(BIN)/tb_soc_gemv $(if $(wildcard $(VECTORS)),$(shell find $(VECTORS) -name '*.bin' | sort))

quick: $(BIN)/tb_soc_gemv
	$(BIN)/tb_soc_gemv quick

hls:
	$(VITIS_HLS) -f $(GEMV_DIR)/run_hls.tcl

clean:
	rm -rf $(BIN)
