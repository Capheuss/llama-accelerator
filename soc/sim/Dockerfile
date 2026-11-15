FROM gerstla/qemu-systemc:2020.2@sha256:91f15299d7e0a0318419afca17959e49d1c326b75c77cd51054dfb15a0f61a12

COPY --chown=xilinx:xilinx part3 /home/xilinx/soc-sim/part3
COPY --chown=xilinx:xilinx platform.mk /home/xilinx/soc-sim/platform.mk

RUN make -C /home/xilinx/soc-sim/part3/dot_product_dma platform \
    COSIM_ROOT=/home/xilinx/systemctlm-cosim-demo \
    SYSTEMC=/opt/systemc-2.3.3 \
    SIM_OUTPUT=/home/xilinx/soc-sim/out

WORKDIR /home/xilinx
CMD ["bash"]
