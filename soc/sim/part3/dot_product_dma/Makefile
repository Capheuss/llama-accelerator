.DEFAULT_GOAL := all
SYSTEMC ?= /usr/local/packages/systemc-2.3.4
SYSTEMC_LIBDIR ?= $(SYSTEMC)/lib-linux64
COSIM_ROOT ?= /home/xilinx/systemctlm-cosim-demo
PLATFORM_MK ?= $(abspath ../../platform.mk)
SIM_ROOT ?= $(abspath ../..)
SIM_OUTPUT ?= $(abspath $(SIM_ROOT)/../work/llama-cosim-build)
CXXFLAGS ?= -std=c++14 -O2 -Wall -Wextra -ffp-contract=off
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -ffp-contract=off
CPPFLAGS += -I$(SYSTEMC)/include
LDLIBS += -pthread -lsystemc
LDFLAGS += -L$(SYSTEMC_LIBDIR) -Wl,-rpath,$(SYSTEMC_LIBDIR)
CROSS_COMPILE ?= /usr/local/packages/Xilinx_2022.2/Vitis/2022.2/gnu/aarch64/lin/aarch64-linux/bin/aarch64-linux-gnu-

.PHONY: all check platform driver clean clean-platform
all: bin/dp_accel_tb
check: all
	./bin/dp_accel_tb --test all
platform:
	$(MAKE) -C "$(COSIM_ROOT)" -f "$(PLATFORM_MK)" accel-dma-platform SIM_ROOT="$(SIM_ROOT)" SIM_OUTPUT="$(SIM_OUTPUT)" SYSTEMC="$(SYSTEMC)"
clean-platform:
	$(MAKE) -C "$(COSIM_ROOT)" -f "$(PLATFORM_MK)" clean SIM_ROOT="$(SIM_ROOT)" SIM_OUTPUT="$(SIM_OUTPUT)" SYSTEMC="$(SYSTEMC)"
KDIR ?= /home/projects/gerstl/ece382m/linux-xlnx
driver:
	$(MAKE) -C $(KDIR) M=$(CURDIR)/driver ARCH=arm64 CROSS_COMPILE=$(CROSS_COMPILE) modules

bin:
	mkdir -p $@
bin/accel_reference.o: ../tests/q8_reference.c | bin
	$(CC) $(CFLAGS) -c $< -o $@
bin/dp_accel_tb: dp_accel_tb.cpp dp_accel_dma.cpp dp_accel_dma.h ../dot_product/dp_accel.cpp ../dot_product/dp_accel.h ../timing/dp_accel_timing.h bin/accel_reference.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) dp_accel_tb.cpp dp_accel_dma.cpp ../dot_product/dp_accel.cpp bin/accel_reference.o $(LDFLAGS) $(LDLIBS) -o $@
clean:
	$(RM) bin/dp_accel_tb bin/accel_reference.o bin/zynqmp_dma
