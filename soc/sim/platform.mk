.RECIPEPREFIX := >
.DEFAULT_GOAL := accel-dma-platform

SYSTEMC ?= /usr/local/packages/systemc-2.3.3
SYSTEMC_INCLUDE ?= $(SYSTEMC)/include
SYSTEMC_LIBDIR ?= $(SYSTEMC)/lib-linux64
COSIM_ROOT ?= $(CURDIR)
SIM_ROOT ?= $(abspath ..)
SIM_OUTPUT ?= $(abspath $(SIM_ROOT)/../work/llama-cosim-build)
LIBSOC := $(COSIM_ROOT)/libsystemctlm-soc
LIBRP := $(LIBSOC)/libremote-port
DMA_DIR := $(SIM_ROOT)/part3/dot_product_dma
BUILD_DIR := $(SIM_OUTPUT)/build

CFLAGS ?= -std=gnu11 -O2
CXXFLAGS ?= -std=c++14 -O2 -ffp-contract=off
CFLAGS += -Wall -g -MMD -MP
CXXFLAGS += -Wall -g -MMD -MP
CPPFLAGS += -I$(SYSTEMC_INCLUDE) -I$(COSIM_ROOT) -I$(LIBSOC) -I$(LIBSOC)/trace -I$(LIBRP) \
 -I$(DMA_DIR) -I$(SIM_ROOT)/part3/dot_product -I$(SIM_ROOT)/part3/timing
LDFLAGS += -L$(SYSTEMC_LIBDIR) -Wl,-rpath,$(SYSTEMC_LIBDIR)
LDLIBS += -pthread -lsystemc

VPATH := $(COSIM_ROOT):$(LIBRP):$(LIBSOC)/trace:$(LIBSOC)/soc/xilinx/zynqmp:$(LIBSOC)/tests/test-modules:$(DMA_DIR)
C_SOURCES := safeio.c remote-port-proto.c remote-port-sk.c
CXX_SOURCES := debugdev.cc demo-dma.cc trace.cc remote-port-tlm.cc \
 remote-port-tlm-memory-master.cc remote-port-tlm-memory-slave.cc \
 remote-port-tlm-wires.cc remote-port-tlm-ats.cc xilinx-zynqmp.cc memory.cc zynqmp_dma.cc
CPP_SOURCES := dp_accel_dma.cpp
OBJECTS := $(addprefix $(BUILD_DIR)/,$(C_SOURCES:.c=.o) $(CXX_SOURCES:.cc=.o) $(CPP_SOURCES:.cpp=.o))
PLATFORM := $(SIM_OUTPUT)/zynqmp_dma

.PHONY: accel-dma-platform clean
accel-dma-platform: $(PLATFORM)

$(PLATFORM): $(OBJECTS)
> mkdir -p "$(@D)"
> $(CXX) $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(BUILD_DIR):
> mkdir -p "$@"

$(BUILD_DIR)/%.o: %.c | $(BUILD_DIR)
> $(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: %.cc | $(BUILD_DIR)
> $(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: %.cpp | $(BUILD_DIR)
> $(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

-include $(OBJECTS:.o=.d)

clean:
> $(RM) -r $(BUILD_DIR) $(PLATFORM)
