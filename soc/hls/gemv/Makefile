# GEMV accelerator v1 (issue #12).
#   make csim [VECTORS=<dir>]   fast C simulation with g++ and the Vitis HLS headers (full set)
#   make quick                  the co-simulation set, in C
#   make hls                    Vitis HLS: csim, synthesis, co-simulation, IP export (run_hls.tcl)
GEMV_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
GOLDEN   := $(abspath $(GEMV_DIR)/../../golden)
XILINX   ?= /usr/local/packages/Xilinx_2022.2
HLS_INC  ?= $(XILINX)/Vitis_HLS/2022.2/include
VITIS_HLS ?= $(XILINX)/Vitis_HLS/2022.2/bin/vitis_hls
BIN      ?= $(GEMV_DIR)/bin
VECTORS  ?=

# #75 experiment switches, e.g. GEMV_DEFS="-DSOC_GEMV_RES_MODE=1" (soc_gemv.h); empty builds v1.
GEMV_DEFS ?=
CXXFLAGS := -std=c++14 -O2 -ffp-contract=off -I$(GEMV_DIR) -I$(GOLDEN) -I$(HLS_INC) $(GEMV_DEFS)
CFLAGS   := -std=c11 -O2 -ffp-contract=off -I$(GOLDEN)

.PHONY: csim quick hls clean FORCE
FORCE:
# A bare make runs the fast C simulation; without this the first rule ($(BIN)) would be the goal.
.DEFAULT_GOAL := csim

$(BIN):
	mkdir -p $@

$(BIN)/gemv_q8_0.o: $(GOLDEN)/gemv_q8_0.c $(GOLDEN)/gemv_q8_0.h $(GOLDEN)/soc_accel_regs.h | $(BIN)
	$(CC) $(CFLAGS) -c $< -o $@

# Every header the kernel and testbench include, so a constants or register-map change rebuilds the testbench.
$(BIN)/tb_soc_gemv: $(GEMV_DIR)/soc_gemv.cpp $(GEMV_DIR)/tb_soc_gemv.cpp $(GEMV_DIR)/soc_gemv.h $(GOLDEN)/soc_accel_regs.h \
	$(GOLDEN)/gemv_q8_0.h $(BIN)/gemv_q8_0.o
	$(CXX) $(CXXFLAGS) $(GEMV_DIR)/soc_gemv.cpp $(GEMV_DIR)/tb_soc_gemv.cpp $(BIN)/gemv_q8_0.o -o $@

csim: $(BIN)/tb_soc_gemv
	$(BIN)/tb_soc_gemv $(if $(VECTORS),$(wildcard $(VECTORS)/*.bin))

quick: $(BIN)/tb_soc_gemv
	$(BIN)/tb_soc_gemv quick

hls:
	$(VITIS_HLS) -f $(GEMV_DIR)/run_hls.tcl

clean:
	rm -rf $(BIN)
