# `soc/sim/`: SystemC and QEMU simulation

Native SystemC testbenches for the Lab 3 dot-product models, plus a Docker-based
QEMU/SystemC co-simulation workflow for the custom DMA model.

| Path | What |
| --- | --- |
| `part3/dot_product_dma/` | DMA model, native testbench and guest kernel driver |
| `part3/dot_product/`, `part3/timing/`, `part3/tests/` | PIO model, cycle table and Q8_0 reference |
| `Dockerfile`, `platform.mk` | Build the project DMA platform against the QEMU/SystemC image's Xilinx library |

The container image pins `gerstla/qemu-systemc:2020.2`, which supplies Xilinx QEMU,
SystemC 2.3.3 and `libsystemctlm-soc`. The guest image directory must include the
course QEMU device trees, including `zynqmp-qemu-multiarch-pmu.dtb` and
`zynqmp-qemu-multiarch-arm.cosim.dtb`.

## Tests

```sh
make -C soc/sim/part3/dot_product_dma check
make -C soc/sim/part3/dot_product check
```

For a host-side platform build, provide the Xilinx demo source path with
`COSIM_ROOT=/path/to/systemctlm-cosim-demo`; artifacts default to
`/misc/scratch/$USER/llama-cosim-build`. Run
`make -C soc/sim/part3/dot_product_dma clean-platform` to remove those artifacts.

## QEMU/SystemC co-simulation

done
Run this on an x86_64 Linux host with Podman and the course QEMU installation.
Build the ARM `llama-cli` and DMA driver with the course AArch64 compiler and
matching guest kernel. By default, `run_cosim.sh` uses the image directory at
`/home/projects/gerstl/ece382m/images/linux` and stores writable files under
`/misc/scratch/$USER`.

Start QEMU in terminal 1. Set `LLAMA_CLI` if your ARM binary is not in the
default build directory:

```sh
LLAMA_CLI=/misc/scratch/$USER/llama-arm/bin/llama-cli soc/sim/run_cosim.sh start
```

In terminal 2, connect the custom SystemC DMA model:

```sh
soc/sim/run_cosim.sh systemc
```

The first command builds the Podman image if needed, copies the writable `.wic`
into scratch, starts the artifact server, and downloads TinyStories inside the
container with `wget`. The model URL is pinned to revision
`3cad9ac61b9fa06f2647b6b77d38640bfa1766aa`, and the script verifies its
SHA-256 before serving it. The server listens only on loopback and defaults to a
per-user port; set `SIM_HTTP_PORT` if that port is already occupied. On this
NFS-backed host, the script uses a local overlay store under
`/var/tmp/podman-$USER`; keep those Podman paths the same in both terminals. The
course's 2022.2 QEMU runs on the host. The custom SystemC model runs in Podman,
and both use the same scratch remote-port socket. This pair was smoke-tested
through guest kernel boot; the guest login and HAL transcript test remain to be
run.

At the PetaLinux guest prompt, download the staged files, load the module, and
run the HAL transcript comparison:

```sh
cd /home/petalinux
port=12345 # Replace with the port printed by run_cosim.sh.
for file in llama-cli dp_accel_dma.ko model.gguf hal_transcript_test.sh; do
  wget -q "http://10.0.2.2:$port/$file"
done
chmod +x llama-cli hal_transcript_test.sh
sudo insmod dp_accel_dma.ko
OUT_DIR=/tmp/hal EXPECT_ACCEL=1 SOC_ACCEL_BACKEND=device \
  sh ./hal_transcript_test.sh ./llama-cli ./model.gguf 10
```

Stop QEMU with Ctrl-A X, then remove the container with
`soc/sim/run_cosim.sh stop`. The manual on-board HAL test is documented in
`soc/tests/hal_board_test.sh`.
