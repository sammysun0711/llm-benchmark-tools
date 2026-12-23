"""Quantize the BF16 Qwen3-30B-A3B-Instruct-2507 checkpoint and audit it."""

import argparse
import gc
import json
import shutil
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

import torch
from llmcompressor import oneshot
from llmcompressor.modeling.moe.linearize import load_quantizable_moe
from llmcompressor.modifiers.quantization import QuantizationModifier
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen3MoeForCausalLM


BASE = Path("/models/Qwen3-30B-A3B-Instruct-2507")
OUTPUT = BASE.with_name(BASE.name + "-PTPC-FP8")
IGNORE = ["lm_head", *(f"model.layers.{i}.mlp.gate" for i in range(48))]


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def target_modules():
    targets = {}
    for layer in range(48):
        prefix = f"model.layers.{layer}"
        for expert in range(128):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                targets[f"{prefix}.mlp.experts.{expert}.{projection}"] = "experts"
        for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
            targets[f"{prefix}.self_attn.{projection}"] = "attention"
    return targets


def quantize(source, staging, targets):
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    with load_quantizable_moe(Qwen3MoeForCausalLM):
        model = Qwen3MoeForCausalLM.from_pretrained(
            source, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
        ).eval()
    linears = {n for n, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)}
    selected = linears.difference(IGNORE)
    if selected != targets.keys():
        raise ValueError(f"Linear coverage mismatch: missing={sorted(targets.keys() - selected)[:10]}, "
                         f"extra={sorted(selected - targets.keys())[:10]}")
    print(f"Matched all {len(selected)} expert and attention projections", flush=True)
    recipe = QuantizationModifier(
        targets="Linear", scheme="FP8_DYNAMIC", weight_observer="minmax", ignore=IGNORE
    )
    oneshot(model=model, processor=tokenizer, recipe=recipe, pipeline="datafree",
            dataset=None, save_compressed=True, output_dir=str(staging),
            tie_word_embeddings=False)


def open_weights(path, stack):
    weights = {}
    file_names = {}
    for shard in sorted(path.glob("*.safetensors")):
        handle = stack.enter_context(safe_open(str(shard), framework="pt", device="cpu"))
        for key in handle.keys():
            if key in weights:
                raise ValueError(f"Duplicate tensor in {path}: {key}")
            weights[key] = handle
            file_names[key] = shard.name
    index = path / "model.safetensors.index.json"
    if index.exists() and read_json(index)["weight_map"] != file_names:
        raise ValueError(f"Index does not match shard headers: {index}")
    return weights


def verify_config(config):
    qc = config["quantization_config"]
    if (qc["quant_method"], qc["format"], qc["quantization_status"]) != (
        "compressed-tensors", "float-quantized", "compressed"
    ):
        raise ValueError(f"Unexpected export format: {qc}")
    group, = qc["config_groups"].values()
    if (group["targets"] != ["Linear"] or set(qc["ignore"]) != set(IGNORE)
            or qc.get("kv_cache_scheme") or group.get("output_activations")):
        raise ValueError(f"Unexpected quantization scope: {qc}")
    for key, strategy, dynamic in (("weights", "channel", False), ("input_activations", "token", True)):
        scheme = group[key]
        if (scheme["num_bits"], scheme["type"], scheme["symmetric"], scheme["strategy"],
                scheme["dynamic"]) != (8, "float", True, strategy, dynamic):
            raise ValueError(f"Unexpected {key}: {scheme}")
    if group["weights"]["observer"] != "minmax" or group["input_activations"].get("observer"):
        raise ValueError(f"Unexpected PTPC observers: {group}")


def verify_weights(source, staging, targets):
    max_error = {"experts": 0.0, "attention": 0.0}
    max_scale_error = 0.0
    scale_names = {name + ".weight_scale" for name in targets}
    preserved = 0
    with ExitStack() as stack:
        originals = open_weights(source, stack)
        output = open_weights(staging, stack)
        if output.keys() != originals.keys() | scale_names:
            raise ValueError("Exported tensor names differ from expected source weights and PTPC scales")
        for name in sorted(originals):
            original = originals[name].get_tensor(name)
            saved = output[name].get_tensor(name)
            if saved.shape != original.shape or original.dtype != torch.bfloat16:
                raise ValueError(f"Weight shape or source dtype mismatch: {name}")
            module = name.removesuffix(".weight")
            if module not in targets:
                if saved.dtype != original.dtype or not torch.equal(original, saved):
                    raise ValueError(f"Preserved BF16 tensor differs: {name}")
                preserved += 1
                continue
            scale_name = module + ".weight_scale"
            scale = output[scale_name].get_tensor(scale_name)
            if (saved.dtype != torch.float8_e4m3fn or scale.shape != (saved.shape[0], 1)
                    or scale.dtype not in (torch.bfloat16, torch.float32)):
                raise ValueError(f"Unexpected PTPC weight or scale layout: {name}")
            ref = original.to("cuda", torch.float32)
            scale = scale.to("cuda", torch.float32)
            row_scale = ref.abs().amax(dim=1, keepdim=True) / 448
            nonzero = row_scale > 0
            scale_error = torch.where(nonzero, (scale - row_scale).abs() / row_scale, 0).amax().item()
            dequantized = saved.to("cuda", torch.float32) * scale
            error = ((dequantized - ref).norm() / ref.norm().clamp_min(1e-12)).item()
            if not (scale_error < 0.01 and error < 0.07 and (scale > 0).all().item()):
                raise ValueError(f"Unexpected scale or dequantization error at {name}: {scale_error}, {error}")
            family = targets[module]
            max_error[family] = max(max_error[family], error)
            max_scale_error = max(max_scale_error, scale_error)
    return {"fp8_weights": len(targets), "weight_scales": len(scale_names),
            "experts": sum(f == "experts" for f in targets.values()),
            "attention": sum(f == "attention" for f in targets.values()),
            "bitwise_equal_bf16": preserved, "max_relative_l2": max_error,
            "max_relative_scale_error": max_scale_error}


def preserve_inputs(source, staging, base_config, exported_config):
    quantization_config = exported_config["quantization_config"]
    write_json(staging / "config.json", dict(base_config, quantization_config=quantization_config))
    source_shard = next(source.glob("*.safetensors"))
    for shard in staging.glob("*.safetensors"):
        shutil.copymode(source_shard, shard)
    for name in ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
                 "merges.txt", "added_tokens.json", "special_tokens_map.json", "chat_template.jinja"):
        if (source / name).is_file():
            shutil.copyfile(source / name, staging / name)
    source_tok, saved_tok = (AutoTokenizer.from_pretrained(p, local_files_only=True) for p in (source, staging))
    messages = [{"role": "user", "content": "请从 A、B、C、D 中选一项。"}]
    if (source_tok.get_chat_template() != saved_tok.get_chat_template()
            or source_tok.apply_chat_template(messages, return_dict=False, add_generation_prompt=True)
            != saved_tok.apply_chat_template(messages, return_dict=False, add_generation_prompt=True)):
        raise ValueError("Exported tokenizer or chat template differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--finalize-only", action="store_true", help="Audit an already saved .incomplete checkpoint")
    args = parser.parse_args()
    base_config = read_json(args.source / "config.json")
    if (base_config["model_type"], base_config["num_hidden_layers"], base_config["num_experts"],
            base_config.get("quantization_config")) != ("qwen3_moe", 48, 128, None):
        raise ValueError("Expected an unquantized 48-layer Qwen3 MoE checkpoint with 128 experts")
    if args.output.exists():
        raise FileExistsError(args.output)
    staging = args.output.with_name(args.output.name + ".incomplete")
    targets = target_modules()
    if not args.finalize_only:
        staging.mkdir()
        quantize(args.source, staging, targets)
        gc.collect()
        torch.cuda.empty_cache()
    config = read_json(staging / "config.json")
    verify_config(config)
    audit = verify_weights(args.source, staging, targets)
    preserve_inputs(args.source, staging, base_config, config)
    revision_file = args.source / ".cache/huggingface/download/config.json.metadata"
    report = {"source": str(args.source), "source_revision": revision_file.read_text().splitlines()[0]
              if revision_file.is_file() else None, "audit": audit,
              "versions": {p: version(p) for p in ("torch", "triton", "transformers", "llmcompressor",
                                                   "compressed-tensors", "safetensors")}}
    write_json(staging / "ptpc_quantization_manifest.json", report)
    staging.rename(args.output)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
