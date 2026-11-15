#
# Cosim Makefiles
#
# Copyright (c) 2016 Xilinx Inc.
# Written by Edgar E. Iglesias
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

# Recipes start with ">" instead of a tab so the repo EditorConfig (spaces everywhere but Makefile) accepts this file.
.RECIPEPREFIX := >
.DEFAULT_GOAL := all
-include .config.mk

# Lab 3 native build; invoke from systemctlm-cosim-demo with -f ../platform.mk.
# The upstream Makefile remains untouched. VCS_HOME is intentionally unused.
SYSTEMC ?= /usr/local/packages/systemc-2.3.4
SYSTEMC_INCLUDE ?= $(SYSTEMC)/include
SYSTEMC_LIBDIR ?= $(SYSTEMC)/lib-linux64
BUILD_DIR := bin
LIBSOC := libsystemctlm-soc
LIBRP := $(LIBSOC)/libremote-port
C_OPTIMIZE ?= -O2
CFLAGS ?= -std=gnu11
CXXFLAGS ?= -std=c++14
CFLAGS += -Wall $(C_OPTIMIZE) -g -MMD -MP
CXXFLAGS += -Wall $(C_OPTIMIZE) -g -MMD -MP -ffp-contract=off
CPPFLAGS += -I$(SYSTEMC_INCLUDE) -I. -I$(LIBSOC) -I$(LIBSOC)/trace -I$(LIBRP)
LDFLAGS += -L$(SYSTEMC_LIBDIR) -Wl,-rpath,$(SYSTEMC_LIBDIR)
LDLIBS += -pthread -lsystemc

C_SOURCES := $(LIBRP)/safeio.c $(LIBRP)/remote-port-proto.c $(LIBRP)/remote-port-sk.c
COMMON_CXX_SOURCES := debugdev.cc $(LIBSOC)/trace/trace.cc \
 $(LIBRP)/remote-port-tlm.cc $(LIBRP)/remote-port-tlm-memory-master.cc \
 $(LIBRP)/remote-port-tlm-memory-slave.cc $(LIBRP)/remote-port-tlm-wires.cc \
 $(LIBRP)/remote-port-tlm-ats.cc
ZYNQMP_CXX_SOURCES := zynqmp_demo.cc demo-dma.cc \
 $(LIBSOC)/soc/xilinx/zynqmp/xilinx-zynqmp.cc $(LIBSOC)/tests/test-modules/memory.cc
ZYNQ_CXX_SOURCES := zynq_demo.cc $(LIBSOC)/soc/xilinx/zynq/xilinx-zynq.cc
COMMON_OBJECTS := $(addprefix $(BUILD_DIR)/,$(C_SOURCES:.c=.o) $(COMMON_CXX_SOURCES:.cc=.o))
ZYNQMP_OBJECTS := $(addprefix $(BUILD_DIR)/,$(ZYNQMP_CXX_SOURCES:.cc=.o))
ZYNQ_OBJECTS := $(addprefix $(BUILD_DIR)/,$(ZYNQ_CXX_SOURCES:.cc=.o))
PIO_OBJECTS := $(filter-out $(BUILD_DIR)/zynqmp_demo.o,$(ZYNQMP_OBJECTS)) \
 $(BUILD_DIR)/zynqmp_pio.o $(BUILD_DIR)/dp_accel.o
DMA_OBJECTS := $(filter-out $(BUILD_DIR)/zynqmp_demo.o,$(ZYNQMP_OBJECTS)) \
 $(BUILD_DIR)/zynqmp_dma.o $(BUILD_DIR)/dp_accel_dma.o
ALL_OBJECTS := $(sort $(COMMON_OBJECTS) $(ZYNQMP_OBJECTS) $(ZYNQ_OBJECTS) $(PIO_OBJECTS) $(DMA_OBJECTS))

.PHONY: all clean accel-platform accel-dma-platform
all: zynqmp_demo

accel-platform: ../part3/dot_product/bin/zynqmp

../part3/dot_product/bin/zynqmp: $(COMMON_OBJECTS) $(PIO_OBJECTS)
> mkdir -p "$(@D)"
> $(CXX) $(LDFLAGS) -o $@ $^ $(LDLIBS)

zynqmp_demo: $(COMMON_OBJECTS) $(ZYNQMP_OBJECTS)
> $(CXX) $(LDFLAGS) -o $@ $^ $(LDLIBS)

# Separate bus-mastering implementation; the original target remains unchanged.
accel-dma-platform: ../part3/dot_product_dma/bin/zynqmp_dma

../part3/dot_product_dma/bin/zynqmp_dma: $(COMMON_OBJECTS) $(DMA_OBJECTS)
> mkdir -p "$(@D)"
> $(CXX) $(LDFLAGS) -o $@ $^ $(LDLIBS)

zynqmp_dma_demo: ../part3/dot_product_dma/bin/zynqmp_dma
> cp $< $@

$(BUILD_DIR)/zynqmp_pio.o: ../part3/dot_product/zynqmp.cc ../platform.mk
> mkdir -p "$(@D)"
> $(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/zynqmp_dma.o: ../part3/dot_product_dma/zynqmp_dma.cc ../platform.mk
> mkdir -p "$(@D)"
> $(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/dp_accel_dma.o: ../part3/dot_product_dma/dp_accel_dma.cpp ../platform.mk
> mkdir -p "$(@D)"
> $(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

# Retained Zynq-7000 tutorial reference, without the Lab 3 accelerator.
zynq_demo: $(COMMON_OBJECTS) $(ZYNQ_OBJECTS)
> $(CXX) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD_DIR)/%.o: %.cc ../platform.mk
> mkdir -p "$(@D)"
> $(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: %.c ../platform.mk
> mkdir -p "$(@D)"
> $(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/dp_accel.o: ../part3/dot_product/dp_accel.cpp ../platform.mk
> mkdir -p "$(@D)"
> $(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

-include $(ALL_OBJECTS:.o=.d)

clean:
> $(RM) -r $(BUILD_DIR) zynqmp_demo zynqmp_dma_demo zynq_demo trace.vcd
