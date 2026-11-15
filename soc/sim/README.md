# `soc/sim/`: Native SystemC tests

Native SystemC testbenches for the Lab 3 dot-product models. The legacy QEMU/SystemC
co-simulation flow and its upstream demo framework are not included.

| Path | What |
| --- | --- |
| `part3/dot_product_dma/` | DMA model, native testbench and guest kernel driver |
| `part3/dot_product/`, `part3/timing/`, `part3/tests/` | PIO model, cycle table and Q8_0 reference |

SystemC 2.3.4 is required for the native testbenches. The guest driver build also requires the
course kernel tree and AArch64 cross-compiler on an LRC host.

## Tests

```sh
make -C soc/sim/part3/dot_product_dma check
make -C soc/sim/part3/dot_product check
```

The manual on-board HAL test is documented in `soc/tests/hal_board_test.sh`.
