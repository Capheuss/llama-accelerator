# soc/sim/: HAL test in an emulated Zynq (#13)

ARM Linux under the course's Xilinx QEMU, with the accelerator as a SystemC model on the other end of a
remote-port co-simulation link. The Lab 3 flow, copied here (Lab 3 is untouched).

| Path | What |
| --- | --- |
| `hal_sim.py` | One command: boots the guest, logs in, copies binaries in, loads the driver, runs `../tests/hal_transcript_test.sh`, cleans up |
| `part3/dot_product_dma/` | Stand-in accelerator: SystemC model (`dp_accel_dma.*`, `zynqmp_dma.cc`), testbench, guest driver `driver/dp_accel_dma.c`. Replaced by the GEMV model when #9, #10 and #12 land |
| `part3/dot_product/`, `part3/timing/`, `part3/tests/` | PIO model, cycle table and Q8_0 reference the DMA model uses |
| `systemctlm-cosim-demo/`, `platform.mk` | Vendored Xilinx co-simulation library and the Lab 3 build rules (`VENDORED_FILES.json` has the upstream commits) |
| `launch_zynq.sh` | Lab 3's manual launcher, for running the two halves by hand |

LRC hosts only: SystemC 2.3.4, the Xilinx QEMU under petalinux, the kernel tree and the images are on the LRC machines.

## Run

```sh
make -C soc/sim/part3/dot_product_dma platform driver check     # SystemC platform, guest driver, native testbench
cmake -S . -B build-arm -DCMAKE_TOOLCHAIN_FILE=ultra96_toolchain.cmake -DGGML_SOC_ACCEL=ON \
      -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build build-arm --target llama-cli -j32                  # the guest's llama-cli, with the HAL
python3 soc/sim/hal_sim.py --cli build-arm/bin/llama-cli --model <tinystories-q8_0.gguf> --tokens 10
```

About 10 minutes with TinyStories. Use a small model: the device path is slow under co-simulation. Options:
`--no-driver` (accelerator absent: the HAL must fall back to the CPU and the transcript must still match),
`--platform` (another SystemC binary, e.g. one built with a deliberate bug to see the run fail).

It passes only when, in the guest, the transcripts with the HAL off, on and in validate mode are identical, the
device ran jobs, and validate mode reports no out-of-tolerance rows.

## Notes

- The guest user is `petalinux`; its first login forces a password change, which the script does on a throwaway copy
  of the disk image (QEMU writes to the image). Images come from `/home/projects/gerstl/ece382m/images/linux`.
- Files go into the guest over HTTP from the host (the guest reaches the host at 10.0.2.2).
- The stand-in accelerator takes rows up to 4,096 elements, so Qwen's 4,864-wide FFN down matrix falls back to the CPU.
- No GitHub workflow runs this yet: it needs a self-hosted runner on an LRC host.
