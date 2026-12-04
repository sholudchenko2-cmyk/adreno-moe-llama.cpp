# Adreno mixture-of-experts fixes for llama.cpp (OpenCL)

Patches that let llama.cpp's OpenCL backend run mixture-of-experts (MoE) models on Adreno A6x/A7x phone GPUs with correct results, where upstream switches those kernels off. Measured on an Adreno 750 (Snapdragon 8 Gen 3). Written for [I-VAN](#about-i-van), a local-first AI that runs a large language model across a person's own devices.

Base: llama.cpp tag `b11549`. License: MIT, like llama.cpp.

## The problem

Upstream excludes Adreno A6x and A7x from the MoE kernels, because some Adreno compilers miscompile the weight-repack kernels (`*_trans4_ns`, which alias a private `ushort8` through a `uchar*`) and corrupt the weights. MoE layers then fall back to slower general kernels or to the CPU.

On the Adreno 750 the same compiler class also breaks other kernels. Every case below was found on the device and fixed by removing the cause, not by hiding it.

## The patches

| Patch | What it fixes | How it was checked |
|---|---|---|
| `0002` | Repack/restore kernels (`cvt.cl`) move bytes one at a time, with no aliasing and no misaligned access, so A6x/A7x can run the MoE kernels again. `GGML_OPENCL_ADRENO_MOE=0` restores the old behaviour, `=1` forces the kernels on. It also lets an RPC server answer `supports_op` questions and lets `test-backend-ops` test a remote device (`SJ_RPC_SERVER=host:port`), failing any tensor that does not survive the upload/download round trip, so the phone's GPU can be checked op by op from a PC. | `tools/sj-cvt-check`: the rewritten kernels produce exactly the same bytes as upstream for q4_0, q4_1, q5_0, q5_1, q4_K, q5_K, q6_K and mxfp4. |
| `0003` | The batched expert kernels read a router table that upstream rebuilds only for certain weight names or when this backend ran the router's argsort. If the argsort ran elsewhere (for example when a device computes only part of the graph), the table was never built: `clCreateSubBuffer` on a null buffer, abort. The table is now rebuilt whenever the ids tensor or the graph pass changes. | On the phone: the 512-token check that used to abort now runs. |
| `0004`, `0005` | Q4_K expert kernels: on the Adreno 750 the upstream variant computes wrong (error 0.97), because the compiler breaks `get_scale_min_k4` writes through a `uchar*` into private memory. Variant 1 returns scale/min by value and is correct on 1 and 512 tokens. Default 1; `GGML_OPENCL_SJ_Q4K_V=0\|1\|2` chooses. | On the phone, against the CPU result. |
| `0006` | The "wide" Q4_K decode GEMV (16-subgroup K-split) computes `inf` on the Adreno 750 while the 4-subgroup one is right. `GGML_OPENCL_SJ_CONSTFOLD=1` applies upstream's A6x constant-folding guard on A7x, so the device can test that cause without a rebuild. | On the phone. |
| `0007` | Adreno 7xx has no dedicated Q8_0 expert kernel and the general one is slower than the phone's CPU (1 token: 884 vs 503 µs; 512 tokens: 401 vs 179 ms), so Q8_0 experts go to the CPU on A7x (`GGML_OPENCL_SJ_Q8_MOE_GPU=1` keeps them on the GPU). Optional cap for the wide Q4_K K-split: `GGML_OPENCL_SJ_Q4K_NSG=2..16`. | Measured on the phone. |
| `0008` | F16 decode rows longer than 256 (kq/kqv): the upstream `y8` kernel keeps arrays in private memory and is inexact on Adreno 7xx (NMSE about 0.1 instead of 5e-4). Variant 1 uses eight named sums, variant 2 processes rows in turn like `x8`. | On the phone, against the CPU result. |

## Use

```
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout b11549
git apply ../patches/000*.patch
```

All seven patches apply cleanly, in order, to a clean `b11549` checkout (checked on 4 December 2026). Then build with `-DGGML_OPENCL=ON` for Android as usual.

`tools/sj-cvt-check.py` cuts the upstream and the rewritten repack kernels out of `cvt.cl`, compiles `sj-cvt-check.cpp` and compares the bytes; exit code 0 means identical.

## Status

- Tested on one device: Adreno 750 (Samsung Galaxy S24 Ultra). Other A6x/A7x GPUs are untested.
- Not yet submitted upstream. The plan is to send these to llama.cpp as separate pull requests.
- The patches still carry the project's internal markers (`★Sovereign`, `SJ`) and environment switches used for on-device checks.

## About I-VAN

I-VAN is a local-first AI I build alone, with Claude Code as my main tool. All of a person's devices (PC, phone, more) become one device that runs one large language model, with bit-identical results across different hardware, and nothing irreversible happens without the person's own "yes". These patches are the part of it that makes the phone's GPU a full member of that one device.

Ivan Sholudchenko
