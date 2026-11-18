# Result-copy benchmark (#75 step 3).
#   make check    host: rescopy --cached (memcpy and scalar only; the NEON methods need aarch64)
#   make ARM=1    board binary bin/arm/rescopy
RC_DIR    := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
DRIVER    := $(abspath $(RC_DIR)/../../driver)
GOLDEN    := $(abspath $(RC_DIR)/../../golden)
XILINX    ?= /usr/local/packages/Xilinx_2022.2
XILINX_GNU ?= $(XILINX)/Vitis/2022.2/gnu/aarch64/lin/aarch64-linux

ifeq ($(ARM),1)
CC      := $(XILINX_GNU)/bin/aarch64-linux-gnu-gcc
SYSROOT := --sysroot=$(XILINX_GNU)/aarch64-xilinx-linux
BIN     ?= $(RC_DIR)/bin/arm
else
BIN     ?= $(RC_DIR)/bin/host
endif
# -O2, as llama.cpp's release build compiles the HAL: the scalar loop is what the compiler makes of it.
CFLAGS  ?= -std=c11 -O2 -Wall -Wextra -Werror

.DEFAULT_GOAL := all
.PHONY: all check clean
all: $(BIN)/rescopy

$(BIN)/rescopy: $(RC_DIR)/rescopy.c $(DRIVER)/soc_accel_uapi.h $(GOLDEN)/soc_accel_regs.h
	mkdir -p $(BIN)
	$(CC) $(CFLAGS) $(SYSROOT) -I$(DRIVER) -I$(GOLDEN) $< -o $@

check: $(BIN)/rescopy
	$(BIN)/rescopy --cached --repeat 3

clean:
	rm -rf $(RC_DIR)/bin
