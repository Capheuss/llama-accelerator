# DDR read test (#16).
#   make check    host: ddr_test against the ddr_reader kernel in C simulation (ddr_dev_stub.cpp), then
#                 once with a planted address skew, which must fail every checksum, and once with --load
#                 killed mid-run, whose child must not outlive it
#   make ARM=1    board binary bin/arm/ddr_test (driver backend, ../accel/accel_dev_board.c)
DDR_DIR   := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
SOC_DIR   := $(abspath $(DDR_DIR)/../..)
ACCEL     := $(SOC_DIR)/tests/accel
READER    := $(SOC_DIR)/hls/ddr_reader
GOLDEN    := $(SOC_DIR)/golden
DRIVER    := $(SOC_DIR)/driver
XILINX    ?= /usr/local/packages/Xilinx_2022.2
HLS_INC   ?= $(XILINX)/Vitis_HLS/2022.2/include
XILINX_GNU ?= $(XILINX)/Vitis/2022.2/gnu/aarch64/lin/aarch64-linux

ifeq ($(ARM),1)
CC      := $(XILINX_GNU)/bin/aarch64-linux-gnu-gcc
SYSROOT := --sysroot=$(XILINX_GNU)/aarch64-xilinx-linux
BIN     ?= $(DDR_DIR)/bin/arm
else
BIN     ?= $(DDR_DIR)/bin/host
endif

CFLAGS     ?= -std=c11 -O2 -Wall -Wextra -Werror
CXXFLAGS   ?= -std=c++14 -O2 -Wall
REQ_CFLAGS := $(SYSROOT) -I$(ACCEL) -I$(READER)

.DEFAULT_GOAL := all
.PHONY: all check clean
all: $(BIN)/ddr_test

$(BIN):
	mkdir -p $@

$(BIN)/ddr_test.o: $(DDR_DIR)/ddr_test.c $(ACCEL)/accel_dev.h $(READER)/ddr_reader_regs.h | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) -c $< -o $@

ifeq ($(ARM),1)
$(BIN)/accel_dev.o: $(ACCEL)/accel_dev_board.c $(ACCEL)/accel_dev.h $(DRIVER)/soc_accel_uapi.h $(GOLDEN)/soc_accel_regs.h | $(BIN)
	$(CC) $(CFLAGS) $(REQ_CFLAGS) -I$(GOLDEN) -I$(DRIVER) -c $< -o $@

$(BIN)/ddr_test: $(BIN)/ddr_test.o $(BIN)/accel_dev.o
	$(CC) $(SYSROOT) $^ -lpthread -o $@
else
$(BIN)/accel_dev.o: $(DDR_DIR)/ddr_dev_stub.cpp $(ACCEL)/accel_dev.h $(READER)/ddr_reader.h $(READER)/ddr_reader_regs.h | $(BIN)
	$(CXX) $(CXXFLAGS) -I$(ACCEL) -I$(READER) -I$(HLS_INC) -c $< -o $@

$(BIN)/ddr_reader.o: $(READER)/ddr_reader.cpp $(READER)/ddr_reader.h | $(BIN)
	$(CXX) -std=c++14 -O2 -I$(READER) -I$(HLS_INC) -c $< -o $@

$(BIN)/ddr_test: $(BIN)/ddr_test.o $(BIN)/accel_dev.o $(BIN)/ddr_reader.o
	$(CXX) $^ -lpthread -o $@

check: $(BIN)/ddr_test
	$(BIN)/ddr_test --mb 40 --chunk 16 --repeat 3 --cpu
	@echo "== planted fault: every port reads 16 bytes past its address; ddr_test must fail"
	@if DDR_STUB_SKEW=16 $(BIN)/ddr_test --mb 8 --chunk 8 --repeat 1 > $(BIN)/skew.log; then \
		echo "FAIL: ddr_test passed with skewed addresses"; exit 1; fi
	@grep -E '^[0-9]+ checksum jobs' $(BIN)/skew.log | tail -1
	@! grep -q '^PASS' $(BIN)/skew.log || { echo "FAIL: a skewed checksum passed"; exit 1; }
	@echo "planted fault caught: RESULT: PASS"
	@echo "== --load child: SIGKILL ddr_test mid-run; no copy of it may be left (it would hold /dev/soc_accel)"
	@$(BIN)/ddr_test --mb 40 --chunk 16 --repeat 64 --load > $(BIN)/load.log 2>&1 & p=$$!; \
		sleep 1; kill -9 $$p; wait $$p 2>/dev/null; sleep 0.5; \
		c=$$(sed -n 's/^CPU load: pid \([0-9]*\).*/\1/p' $(BIN)/load.log); \
		[ -n "$$c" ] || { echo "FAIL: the load child never started"; exit 1; }; \
		if kill -0 $$c 2>/dev/null; then kill -9 $$c; echo "FAIL: the --load child $$c outlived ddr_test"; exit 1; fi
	@echo "load child gone with its parent: RESULT: PASS"
endif

clean:
	rm -rf $(DDR_DIR)/bin
