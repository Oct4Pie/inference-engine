# Roadmap

- Run the CUDA and Triton reference checks on NVIDIA hardware. Compare native and HTTP timing and device memory for all three servers. Capture Nsight counters and screenshots. [CUDA setup](CUDA.md)
- Use the transfer timeline to decide how to move KV and activations onto the GPU and batch attention launches.
- Test a packed CPU projection against the current BLAS scratch path and measure accuracy on a larger corpus.
- Measure sustained load and full context before setting a global KV memory budget.
