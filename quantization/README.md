## Qwen3-Omni-30B-A3B-Instruct PTPC FP8 Quantization with llm-compressor
1. Launch sglang docker image
```bash
docker run -it --ipc=host --network=host --privileged --security-opt seccomp=unconfined --cap-add=CAP_SYS_ADMIN --cap-add=SYS_PTRACE --device=/dev/dri --device=/dev/mem -v /raid/users/xisun/:/root/workspace/ -v /raid/models:/models  --name lmsysorg_sglang_v0.5.6.post1-rocm700-mi30x lmsysorg/sglang:v0.5.6.post1-rocm700-mi30x
```

2. Install llm-compressor
```bash
pip install llmcompressor==0.9.0 transformers==4.57.1
```

3. Run Qwen3-Omni PTPC FP8 Quantization with llm-compressor
```python
python3 qwen3-omni_fp8_ptpc_quant.py
```

## Qwen3.8-Flash-Next PTPC FP8 Quantization with llm-compressor

`qwen3.8-flash-next-quantize.py` creates a data-free `FP8_DYNAMIC` checkpoint from `Qwen/Qwen3.8-Flash-Next`. It uses `Qwen/Qwen3.8-Flash-Next-FP8` for the official FP8 PLE embedding, preserves MTP in BF16, and writes `/models/Qwen3.8-Flash-Next-PTPC-FP8` only after the saved checkpoint passes its audit.

Use Transformers `5.16.x`, llmcompressor `0.13.x`, compressed-tensors `0.18.x`, tokenizers `0.23.x`

```bash
pip install transformers==5.16 llmcompressor==0.13 compressed-tensors==0.18 tokenizers==0.23
```

```bash
python3 qwen3.8-flash-next-quantize.py
```

## Qwen4-35B-A3B PTPC FP8 Quantization with llm-compressor

`qwen4-35b-a3b-quantize.py` creates a data-free `FP8_DYNAMIC` checkpoint from `Qwen/Qwen4-35B-A3B` with the same ignore scope as `qwen3.8-flash-next-quantize.py`. Routed experts, the shared expert, GDN `in_proj_qkv`/`in_proj_z`/`out_proj` and QSA `q/k/v/o` are quantized to FP8. The PLE n-gram embedding, MTP and all other modules stay in BF16 and are verified bit-for-bit against the source. `/models/Qwen4-35B-A3B-PTPC-FP8-PLE-BF16` is written only after the saved checkpoint passes its audit.

1. Launch the SGLang Qwen4 docker image (one MI355X GPU is enough)
```bash
docker run -it --ipc=host --network=host --privileged --security-opt seccomp=unconfined --cap-add=SYS_PTRACE --device=/dev/kfd --device=/dev/dri -v /raid/models:/models lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-Qwen4
```

2. Install llm-compressor. Qwen4-MoE needs Transformers `5.26`, while this llm-compressor commit pins Transformers `<=5.25`, so install it without dependencies.
```bash
pip install transformers==5.26.0 compressed-tensors==0.20.2a20261130
pip install --no-deps "git+https://github.com/vllm-project/llm-compressor.git@5ee2dd745802fda230c95a499c8f96fc0e0b15b5"
```

3. Download the BF16 model and run the quantization
```bash
hf download Qwen/Qwen4-35B-A3B --local-dir /models/Qwen4-35B-A3B
python3 qwen4-35b-a3b-quantize.py
```
