.DEFAULT_GOAL := all
SYSTEMC ?= /usr/local/packages/systemc-2.3.4
SYSTEMC_LIBDIR ?= $(SYSTEMC)/lib-linux64
CXXFLAGS ?= -std=c++14 -O2 -Wall -Wextra -ffp-contract=off
CPPFLAGS += -I$(SYSTEMC)/include -I../../systemctlm-cosim-demo/libsystemctlm-soc
LDLIBS += -pthread -lsystemc
LDFLAGS += -L$(SYSTEMC_LIBDIR) -Wl,-rpath,$(SYSTEMC_LIBDIR)

.PHONY: all check platform clean host-test-runner
all: bin/dp_accel_tb
check: all
	./bin/dp_accel_tb --test pio
platform:
	$(MAKE) -C ../../systemctlm-cosim-demo -f ../platform.mk accel-platform VCS_HOME=

bin:
	mkdir -p $@
# The canonical runners are built once in dot_product_dma and linked here.
host-test-runner:
	$(MAKE) -C ../dot_product_dma bin/dp_accel_tb
bin/dp_accel_tb: host-test-runner | bin
	ln -sfn ../../dot_product_dma/bin/dp_accel_tb $@
clean:
	$(RM) bin/dp_accel_tb bin/zynqmp
