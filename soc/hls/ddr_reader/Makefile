# DDR reader test IP (#16).
#   make            C simulation with g++ and the Vitis HLS headers (same as make csim)
#   make hls        Vitis HLS: csim, synthesis, co-simulation, IP export (run_hls.tcl)
#   DDR_BURST=<beats> DDR_OUTSTANDING=<n> select the build variant for both
DDR_DIR  := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
XILINX   ?= /usr/local/packages/Xilinx_2022.2
HLS_INC  ?= $(XILINX)/Vitis_HLS/2022.2/include
VITIS_HLS ?= $(XILINX)/Vitis_HLS/2022.2/bin/vitis_hls
BIN      ?= $(DDR_DIR)/bin
DDR_BURST       ?= 256
DDR_OUTSTANDING ?= 16
export DDR_BURST DDR_OUTSTANDING

CXXFLAGS := -std=c++14 -O2 -I$(DDR_DIR) -I$(HLS_INC) -DDDR_BURST=$(DDR_BURST) -DDDR_OUTSTANDING=$(DDR_OUTSTANDING)
TB       := $(BIN)/tb_ddr_reader-$(DDR_BURST)-$(DDR_OUTSTANDING)

.DEFAULT_GOAL := csim
.PHONY: csim hls clean

$(TB): $(DDR_DIR)/ddr_reader.cpp $(DDR_DIR)/tb_ddr_reader.cpp $(DDR_DIR)/ddr_reader.h
	mkdir -p $(BIN)
	$(CXX) $(CXXFLAGS) $(DDR_DIR)/ddr_reader.cpp $(DDR_DIR)/tb_ddr_reader.cpp -o $@

csim: $(TB)
	$(TB)

hls:
	$(VITIS_HLS) -f $(DDR_DIR)/run_hls.tcl

clean:
	rm -rf $(BIN)
