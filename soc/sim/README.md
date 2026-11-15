# `soc/sim/`: SystemC and QEMU simulation

Native SystemC testbenches for the Lab 3 dot-product models, plus a Docker-based
QEMU/SystemC co-simulation workflow for the custom DMA model.

| Path | What |
| --- | --- |
| `part3/dot_product_dma/` | DMA model, native testbench and guest kernel driver |
| `part3/dot_product/`, `part3/timing/`, `part3/tests/` | PIO model, cycle table and Q8_0 reference |
| `Dockerfile`, `platform.mk` | Build the project DMA platform against the QEMU/SystemC image's Xilinx library |

The Docker image pins `gerstla/qemu-systemc:2020.2`, which supplies Xilinx QEMU,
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

Run this on an x86_64 Linux host with Docker. Build the ARM `llama-cli` and DMA
driver on an LRC host with the course AArch64 compiler and matching guest kernel.
Keep the writable disk image and logs under `/misc/scratch`, not in the repository.

Build the container from the repository root:

```sh
docker build -f soc/sim/Dockerfile -t llama-soc-cosim:2020.2 soc/sim
```

Build the driver and ARM CLI, then stage them with a small Q8_0 model and the
transcript test:

```sh
make -C soc/sim/part3/dot_product_dma driver
cmake -S . -B /misc/scratch/$USER/llama-arm \
  -DCMAKE_TOOLCHAIN_FILE=ultra96_toolchain.cmake \
  -DGGML_SOC_ACCEL=ON -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build /misc/scratch/$USER/llama-arm --target llama-cli -j$(nproc)
```

Create a scratch QEMU work directory. Copy the writable `.wic` image; link the
other course image files through the read-only `/course-images` mount:

```sh
COURSE_IMAGES=/path/to/Lab3/images/linux
SIM_WORK=/misc/scratch/$USER/llama-cosim
mkdir -p "$SIM_WORK/images/linux" "$SIM_WORK/tmp" "$SIM_WORK/stage"
for file in "$COURSE_IMAGES"/*; do
  name=$(basename "$file")
  if [ "$name" = petalinux-sdimage.wic ]; then
    cp --reflink=auto "$file" "$SIM_WORK/images/linux/$name"
  else
    ln -sfn "/course-images/$name" "$SIM_WORK/images/linux/$name"
  fi
done
cp /misc/scratch/$USER/llama-arm/bin/llama-cli "$SIM_WORK/stage/"
cp soc/sim/part3/dot_product_dma/driver/dp_accel_dma.ko "$SIM_WORK/stage/"
cp /path/to/tinystories-q8_0.gguf "$SIM_WORK/stage/model.gguf"
cp soc/tests/hal_transcript_test.sh "$SIM_WORK/stage/"
```

Start the container and QEMU in the first terminal:

```sh
docker run --rm -it --name llama-cosim \
  -v "$SIM_WORK/images/linux:/home/xilinx/images/linux" \
  -v "$SIM_WORK/tmp:/home/xilinx/tmp" \
  -v "$COURSE_IMAGES:/course-images:ro" \
  -v "$SIM_WORK/stage:/home/xilinx/stage:ro" \
  llama-soc-cosim:2020.2
```

At the container prompt in that terminal, start QEMU:

```sh
./qemu-boot --cosim 1000000
```

In a second terminal, open a shell in the running container:

```sh
docker exec -it llama-cosim bash
```

At that container prompt, start the file server and the custom SystemC DMA
platform:

```sh
cd /home/xilinx/stage
python3 -m http.server 8000 --bind 0.0.0.0 >/tmp/cosim-http.log 2>&1 &
cd /home/xilinx
```

Then start the SystemC DMA platform in the same container shell:

```sh
./soc-sim/out/zynqmp_dma \
  unix:./tmp/qemu-rport-_amba@0_cosim@0 1000000
```

At the PetaLinux guest prompt, download the staged files, load the module, and
run the HAL transcript comparison:

```sh
cd /home/petalinux
for file in llama-cli dp_accel_dma.ko model.gguf hal_transcript_test.sh; do
  wget -q "http://10.0.2.2:8000/$file"
done
chmod +x llama-cli hal_transcript_test.sh
sudo insmod dp_accel_dma.ko
OUT_DIR=/tmp/hal EXPECT_ACCEL=1 SOC_ACCEL_BACKEND=device \
  sh ./hal_transcript_test.sh ./llama-cli ./model.gguf 10
```

The container uses the published 2020.2 QEMU image; verify compatibility with
the course guest image on the target LRC host before relying on this run. The
manual on-board HAL test is documented in `soc/tests/hal_board_test.sh`.
