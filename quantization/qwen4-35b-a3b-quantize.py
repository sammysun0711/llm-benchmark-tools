#!/usr/bin/env python3
"""Create a Qwen4-35B-A3B FP8 PTPC checkpoint with llm-compressor.

Language-model Linear layers are quantized with FP8_DYNAMIC (per-output-channel
FP8 weights, dynamic per-token FP8 activations), except for the families in
``LAYERS_TO_IGNORE``. The ignore scope matches qwen3.8-flash-next-quantize.py,
with the PLE n-gram embedding kept in BF16:

* FP8: routed experts, shared expert, GDN in_proj_qkv/in_proj_z/out_proj and
  QSA q/k/v/o projections.
* BF16: lm_head, embed_tokens, vision tower, MTP, MoE router, shared-expert
  gate, GDN in_proj_a/b and conv1d, hyper-connections, QSA indexer projection
  and the whole PLE subtree, including the 20B-parameter n-gram embedding.

MTP is not loaded; llm-compressor copies the original BF16 ``mtp.*`` tensors.
The script writes to a hidden sibling work directory, restores the source
config with the new quantization_config, copies the source tokenizer/processor
files verbatim, audits the checkpoint against the source (bit-exact BF16
tensors, dequantized FP8 error and scales) and renames the work directory only
after the audit passes. It never overwrites an existing output.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import math
import os
import re
import shutil
import sys
from contextlib import ExitStack
from pathlib import Path

DEFAULT_MODEL = Path("/models/Qwen4-35B-A3B")
DEFAULT_OUTPUT = Path("/models/Qwen4-35B-A3B-PTPC-FP8-PLE-BF16")
DEFAULT_OFFLOAD = Path("/models/.qwen4-offload")

EXPECTED_LAYERS = 40
EXPECTED_EXPERTS = 256
EXPECTED_PLE_SHARDS = 128
EXPECTED_MTP_TENSORS = 31
EXPECTED_COUNTS = {
    "routed_expert": EXPECTED_LAYERS * EXPECTED_EXPERTS * 3,
    "shared_expert": EXPECTED_LAYERS * 3,
    "gdn": 30 * 3,
    "qwen_sparse_attention": 10 * 4,
}

MTP_PREFIX = "mtp."
MTP_IGNORE_PATTERN = r"re:^mtp(?:\.|$)"

# Same scope as the Qwen3.8-Flash-Next PTPC recipe. ``mlp.gate`` is the router
# and stays BF16; ``gate_proj`` is an expert matrix and is quantized.
LAYERS_TO_IGNORE = [
    "re:.*lm_head.*",
    "model.language_model.embed_tokens",
    "re:.*visual.*",
    MTP_IGNORE_PATTERN,
    r"re:.*\.mlp\.gate$",
    r"re:.*\.mlp\.shared_expert_gate$",
    r"re:.*\.linear_attn\.in_proj_[ab]$",
    r"re:.*\.linear_attn\.conv1d$",
    "re:.*hyper_connection.*",
    r"re:.*\.self_attn\.indexer\.index_qk_proj$",
    r"re:.*\.ple\..*",
]

LAYER = r"^model\.language_model\.layers\.\d+\."
FAMILY_RES = {
    "routed_expert": re.compile(LAYER + r"mlp\.experts\.\d+\.(?:gate|up|down)_proj$"),
    "shared_expert": re.compile(LAYER + r"mlp\.shared_expert\.(?:gate|up|down)_proj$"),
    "gdn": re.compile(LAYER + r"linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)$"),
    "qwen_sparse_attention": re.compile(LAYER + r"self_attn\.(?:q|k|v|o)_proj$"),
}
FUSED_EXPERT_RE = re.compile(LAYER + r"mlp\.experts\.(?:gate_up_proj|down_proj)$")
PLE_SHARD_RE = re.compile(r"\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")
# Weight files and index come from llm-compressor; README.md describes the BF16 release.
SKIP_SOURCE_FILES = {"README.md", "config.json", "model.safetensors.index.json"}
KEEP_GENERATED_FILES = {"config.json", "model.safetensors.index.json", "recipe.yaml"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--offload-dir", type=Path, default=DEFAULT_OFFLOAD)
    parser.add_argument("--max-shard-size", default="5GB")
    parser.add_argument("--min-free-disk-gib", type=int, default=120)
    parser.add_argument(
        "--finalize-existing-work",
        action="store_true",
        help="Resume config/file normalization and the audit from the hidden "
        "work directory without loading or quantizing the model again.",
    )
    parser.add_argument(
        "--skip-value-verification",
        action="store_true",
        help="Skip bit-exact BF16 checks and dequantized FP8 error checks.",
    )
    return parser.parse_args()


def fail(message: str) -> None:
    raise RuntimeError(message)


def package_versions() -> dict[str, str]:
    names = ["torch", "transformers", "llmcompressor", "compressed-tensors", "accelerate", "safetensors"]
    return {name: importlib.metadata.version(name) for name in names}


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def checkpoint_weight_map(model_dir: Path) -> dict[str, str]:
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        fail(f"Expected a sharded checkpoint index: {index_path}")
    weight_map = read_json(index_path).get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        fail(f"Invalid or empty weight_map in {index_path}")
    return weight_map


class CheckpointReader:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.weight_map = checkpoint_weight_map(model_dir)
        self._stack = ExitStack()
        self._handles: dict[str, object] = {}

    def __enter__(self) -> "CheckpointReader":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._stack.close()

    def _handle(self, filename: str):
        from safetensors import safe_open

        if filename not in self._handles:
            path = self.model_dir / filename
            if not path.is_file():
                fail(f"Checkpoint shard does not exist: {path}")
            self._handles[filename] = self._stack.enter_context(
                safe_open(str(path), framework="pt", device="cpu")
            )
        return self._handles[filename]

    def names(self) -> set[str]:
        return set(self.weight_map)

    def slice_info(self, name: str) -> tuple[str, tuple[int, ...]]:
        tensor_slice = self._handle(self.weight_map[name]).get_slice(name)
        return tensor_slice.get_dtype(), tuple(tensor_slice.get_shape())

    def tensor(self, name: str):
        return self._handle(self.weight_map[name]).get_tensor(name)


def validate_source(model_dir: Path) -> None:
    config = read_json(model_dir / "config.json")
    if config.get("model_type") != "qwen4_moe":
        fail(f"Expected a qwen4_moe source, got {config.get('model_type')!r}")
    text = config.get("text_config", {})
    expected = {
        "num_hidden_layers": EXPECTED_LAYERS,
        "num_experts": EXPECTED_EXPERTS,
        "split_ngram_parts": EXPECTED_PLE_SHARDS,
        "mtp_num_hidden_layers": 1,
    }
    for key, value in expected.items():
        if text.get(key) != value:
            fail(f"Unexpected source text_config.{key}: {text.get(key)!r}")
    expected_layer_types = [
        "full_attention" if (index + 1) % 4 == 0 else "linear_attention"
        for index in range(EXPECTED_LAYERS)
    ]
    if text.get("layer_types") != expected_layer_types:
        fail("Unexpected source text_config.layer_types schedule")

    with CheckpointReader(model_dir) as reader:
        names = reader.names()
        ple = [name for name in names if PLE_SHARD_RE.search(name)]
        mtp = [name for name in names if name.startswith(MTP_PREFIX)]
        fused = [name for name in names if FUSED_EXPERT_RE.match(name)]
        if len(ple) != EXPECTED_PLE_SHARDS:
            fail(f"Expected {EXPECTED_PLE_SHARDS} PLE shards, found {len(ple)}")
        if len(mtp) != EXPECTED_MTP_TENSORS:
            fail(f"Expected {EXPECTED_MTP_TENSORS} MTP tensors, found {len(mtp)}")
        if len(fused) != EXPECTED_LAYERS * 2:
            fail(f"Expected {EXPECTED_LAYERS * 2} fused expert tensors, found {len(fused)}")
        for name in [*ple, *mtp, *fused]:
            dtype, _ = reader.slice_info(name)
            if dtype != "BF16":
                fail(f"Source tensor is not BF16: {name} ({dtype})")


def matches_ignore(name: str) -> bool:
    for target in LAYERS_TO_IGNORE:
        if target.startswith("re:"):
            if re.match(target[3:], name):
                return True
        elif name == target or name.endswith(f".{target}"):
            return True
    return False


def linear_kind(module_name: str) -> str | None:
    for kind, pattern in FAMILY_RES.items():
        if pattern.match(module_name):
            return kind
    return None


def weight_kind(tensor_name: str) -> str | None:
    if not tensor_name.endswith(".weight"):
        return None
    return linear_kind(tensor_name[: -len(".weight")])


def audit_model_structure(model) -> dict:
    import torch

    counts = {kind: 0 for kind in EXPECTED_COUNTS}
    ignored: dict[str, int] = {}
    unexpected: list[str] = []
    routers: list[str] = []
    total = 0
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        total += 1
        if matches_ignore(name):
            family = re.sub(r"\.\d+(?=\.|$)", ".N", name)
            ignored[family] = ignored.get(family, 0) + 1
            continue
        kind = linear_kind(name)
        if kind is None:
            unexpected.append(name)
        else:
            counts[kind] += 1
        if name.endswith((".mlp.gate", ".shared_expert_gate")):
            routers.append(name)

    print(f"Linear selection audit: {total} Linear modules")
    for kind, value in counts.items():
        print(f"  quantize {kind}: {value} (expected {EXPECTED_COUNTS[kind]})")
    print(f"  ignored (BF16): {sum(ignored.values())}")
    for family, value in sorted(ignored.items()):
        if not family.startswith("model.visual"):
            print(f"    {value:5d}  {family}")
    print(f"    {sum(v for f, v in ignored.items() if f.startswith('model.visual')):5d}  model.visual.*")
    if unexpected:
        fail("Unexpected Linear modules selected: " + ", ".join(unexpected[:20]))
    if routers:
        fail("MoE routers were selected: " + ", ".join(routers[:20]))
    if counts != EXPECTED_COUNTS:
        fail(f"Linear selection counts do not match the reviewed plan: {counts}")
    return {"linear_modules": total, "ignored_linears": sum(ignored.values()), **counts}


def work_directory_for(output_dir: Path) -> Path:
    return output_dir.parent / f".{output_dir.name}.llmcompressor-work"


def prepare_output_paths(output_dir: Path, minimum_free_gib: int) -> Path:
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    work_dir = work_directory_for(output_dir)
    if output_dir.exists():
        fail(f"Output already exists; refusing to overwrite: {output_dir}")
    if work_dir.exists():
        fail(f"Work directory already exists, probably from an interrupted run: {work_dir}")
    free_gib = shutil.disk_usage(output_dir.parent).free / 1024**3
    if free_gib < minimum_free_gib:
        fail(f"Only {free_gib:.1f} GiB free on {output_dir.parent}; need {minimum_free_gib} GiB")
    return work_dir


def ensure_mtp_copied(source_dir: Path, work_dir: Path) -> None:
    source_mtp = {n for n in checkpoint_weight_map(source_dir) if n.startswith(MTP_PREFIX)}
    output_mtp = {n for n in checkpoint_weight_map(work_dir) if n.startswith(MTP_PREFIX)}
    if not output_mtp:
        from compressed_tensors.utils import save_mtp_tensors_to_checkpoint

        print("Copying original BF16 MTP tensors into the quantized checkpoint")
        save_mtp_tensors_to_checkpoint(str(source_dir), str(work_dir))
        output_mtp = {n for n in checkpoint_weight_map(work_dir) if n.startswith(MTP_PREFIX)}
    if output_mtp != source_mtp:
        fail(f"MTP tensor set mismatch: missing={sorted(source_mtp - output_mtp)[:10]}")


def restore_source_config(source_dir: Path, work_dir: Path, transformers_version: str) -> None:
    """Keep the release config verbatim (serving engines parse it) plus the new quantization_config."""
    generated = read_json(work_dir / "config.json")
    quant_config = generated.get("quantization_config")
    if not isinstance(quant_config, dict):
        fail(f"Missing quantization_config in {work_dir / 'config.json'}")
    ignore = quant_config.setdefault("ignore", [])
    if not any(isinstance(item, str) and item.startswith("re:^mtp") for item in ignore):
        ignore.append(MTP_IGNORE_PATTERN)
    restored = read_json(source_dir / "config.json")
    restored["quantization_config"] = quant_config
    restored["transformers_version"] = transformers_version
    write_json(work_dir / "config.json", restored)
    print("Restored the source config with the generated quantization_config")


def sync_support_files(source_dir: Path, work_dir: Path) -> None:
    """Make every non-weight file identical to the source release."""
    weight_files = set(checkpoint_weight_map(work_dir).values())
    removed = []
    for path in sorted(work_dir.iterdir()):
        if path.name in KEEP_GENERATED_FILES or path.name in weight_files:
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        removed.append(path.name)
    copied = []
    for source in sorted(source_dir.iterdir()):
        if (
            source.name in SKIP_SOURCE_FILES
            or source.name.startswith(".")
            or source.suffix == ".safetensors"
        ):
            continue
        if source.is_dir():
            shutil.copytree(source, work_dir / source.name)
        else:
            shutil.copy2(source, work_dir / source.name)
        copied.append(source.name)
    print(f"Removed generated support files: {removed}")
    print(f"Copied source support files: {copied}")


def check_quantized_values(output, source, device: str) -> dict:
    """Compare dequantized FP8 weights and scales with the BF16 source."""
    import torch

    stats = {kind: {"tensors": 0, "max_rel_err": 0.0, "sum_rel_err": 0.0, "max_scale_dev": 0.0} for kind in EXPECTED_COUNTS}

    def compare(kind: str, module_name: str, reference) -> None:
        weight = output.tensor(f"{module_name}.weight").to(device)
        scale = output.tensor(f"{module_name}.weight_scale").to(device).float()
        reference = reference.to(device).float()
        if weight.dtype != torch.float8_e4m3fn or tuple(weight.shape) != tuple(reference.shape):
            fail(f"FP8 weight dtype/shape mismatch: {module_name}")
        rel_err = ((weight.float() * scale - reference).norm() / reference.norm().clamp_min(1e-12)).item()
        expected_scale = reference.abs().amax(dim=1, keepdim=True) / torch.finfo(torch.float8_e4m3fn).max
        nonzero = expected_scale > 0
        scale_dev = ((scale - expected_scale).abs() / expected_scale.clamp_min(1e-30))[nonzero]
        scale_dev = scale_dev.max().item() if scale_dev.numel() else 0.0
        # Python max() keeps the previous value when the new one is NaN.
        if not (math.isfinite(rel_err) and math.isfinite(scale_dev)):
            fail(f"Non-finite dequantization error or scale deviation: {module_name}")
        entry = stats[kind]
        entry["tensors"] += 1
        entry["sum_rel_err"] += rel_err
        entry["max_rel_err"] = max(entry["max_rel_err"], rel_err)
        entry["max_scale_dev"] = max(entry["max_scale_dev"], scale_dev)

    layer_prefix = "model.language_model.layers"
    for layer in range(EXPECTED_LAYERS):
        gate_up = source.tensor(f"{layer_prefix}.{layer}.mlp.experts.gate_up_proj").to(device)
        down = source.tensor(f"{layer_prefix}.{layer}.mlp.experts.down_proj").to(device)
        intermediate = gate_up.shape[1] // 2
        for expert in range(gate_up.shape[0]):
            base = f"{layer_prefix}.{layer}.mlp.experts.{expert}"
            # Transformers fuses [gate; up] along the output dimension.
            compare("routed_expert", f"{base}.gate_proj", gate_up[expert, :intermediate])
            compare("routed_expert", f"{base}.up_proj", gate_up[expert, intermediate:])
            compare("routed_expert", f"{base}.down_proj", down[expert])
        del gate_up, down
        if (layer + 1) % 10 == 0:
            print(f"  checked routed experts: {layer + 1}/{EXPECTED_LAYERS} layers")
    for name in sorted(output.names()):
        kind = weight_kind(name)
        if kind is not None and kind != "routed_expert":
            compare(kind, name[: -len(".weight")], source.tensor(name))

    result = {}
    for kind, entry in stats.items():
        if entry["tensors"] != EXPECTED_COUNTS[kind]:
            fail(f"Value check covered {entry['tensors']} {kind} tensors, expected {EXPECTED_COUNTS[kind]}")
        result[kind] = {
            "tensors": entry["tensors"],
            "mean_rel_err": round(entry["sum_rel_err"] / entry["tensors"], 5),
            "max_rel_err": round(entry["max_rel_err"], 5),
            "max_scale_rel_dev": round(entry["max_scale_dev"], 5),
        }
        # FP8 E4M3 per-channel error is ~2-3%; a wrong expert split is ~140%.
        if entry["max_rel_err"] > 0.06 or entry["max_scale_dev"] > 0.01:
            fail(f"Dequantized {kind} weights deviate from the source: {result[kind]}")
    print("Dequantized FP8 vs BF16 source:")
    print(json.dumps(result, indent=2))
    return result


def audit_saved_checkpoint(output_dir: Path, source_dir: Path, verify_values: bool) -> dict:
    import torch

    config = read_json(output_dir / "config.json")
    source_config = read_json(source_dir / "config.json")
    quant_config = config.get("quantization_config", {})
    if quant_config.get("quant_method") != "compressed-tensors":
        fail(f"Unexpected quant_method: {quant_config.get('quant_method')!r}")
    if quant_config.get("format") != "float-quantized":
        fail(f"Unexpected quantization format: {quant_config.get('format')!r}")
    groups = list(quant_config.get("config_groups", {}).values())
    if len(groups) != 1 or groups[0].get("targets") != ["Linear"]:
        fail(f"Unexpected config_groups: {quant_config.get('config_groups')}")
    weights, activations = groups[0]["weights"], groups[0]["input_activations"]
    expected_weights = {"num_bits": 8, "type": "float", "strategy": "channel", "dynamic": False, "symmetric": True}
    expected_activations = {"num_bits": 8, "type": "float", "strategy": "token", "dynamic": True, "symmetric": True}
    if any(weights.get(k) != v for k, v in expected_weights.items()):
        fail(f"Weights are not static per-channel FP8: {weights}")
    if any(activations.get(k) != v for k, v in expected_activations.items()):
        fail(f"Activations are not dynamic per-token FP8: {activations}")
    if not any(isinstance(i, str) and i.startswith("re:^mtp") for i in quant_config.get("ignore", [])):
        fail("quantization_config.ignore does not exclude the BF16 MTP subtree")
    stripped = {k: v for k, v in config.items() if k not in ("quantization_config", "transformers_version")}
    if stripped != {k: v for k, v in source_config.items() if k != "transformers_version"}:
        fail("Saved config differs from the source config outside quantization_config")

    counts = {kind: 0 for kind in EXPECTED_COUNTS}
    scale_counts = {kind: 0 for kind in EXPECTED_COUNTS}
    with CheckpointReader(output_dir) as output, CheckpointReader(source_dir) as source:
        output_names, source_names = output.names(), source.names()
        for name in output_names:
            dtype, shape = output.slice_info(name)
            kind = weight_kind(name)
            if kind is not None:
                if dtype != "F8_E4M3" or len(shape) != 2:
                    fail(f"Selected weight is not 2D FP8 E4M3: {name} ({dtype}, {shape})")
                counts[kind] += 1
                continue
            if name.endswith(".weight_scale"):
                kind = weight_kind(name[: -len("_scale")])
                if kind is None:
                    fail(f"Excluded module carries a quantization scale: {name}")
                _, weight_shape = output.slice_info(name[: -len("_scale")])
                if dtype not in {"BF16", "F32"} or shape != (weight_shape[0], 1):
                    fail(f"Invalid PTPC scale {name}: dtype={dtype}, shape={shape}")
                scale_counts[kind] += 1
                continue
            if dtype.startswith("F8"):
                fail(f"Unexpected FP8 tensor outside the quantized families: {name}")
            if name not in source_names:
                fail(f"Output tensor has no source counterpart: {name}")
        if counts != EXPECTED_COUNTS or scale_counts != EXPECTED_COUNTS:
            fail(f"Saved FP8 weight/scale counts are wrong: {counts} / {scale_counts}")

        missing = sorted(n for n in source_names - output_names if not FUSED_EXPERT_RE.match(n))
        if missing:
            fail(f"Source tensors missing from the output: {missing[:20]}")
        if any(FUSED_EXPERT_RE.match(n) for n in output_names):
            fail("Output still contains fused 3D expert tensors")

        ple = sorted((n for n in output_names if PLE_SHARD_RE.search(n)), key=lambda n: int(PLE_SHARD_RE.search(n).group(1)))
        if len(ple) != EXPECTED_PLE_SHARDS:
            fail(f"Expected {EXPECTED_PLE_SHARDS} BF16 PLE shards in the output, found {len(ple)}")
        mtp = sorted(n for n in output_names if n.startswith(MTP_PREFIX))
        if mtp != sorted(n for n in source_names if n.startswith(MTP_PREFIX)):
            fail("Output MTP tensor set differs from the source")

        preserved = sorted(n for n in source_names & output_names if weight_kind(n) is None)
        for name in preserved:
            if output.slice_info(name) != source.slice_info(name):
                fail(f"Preserved tensor dtype/shape differs from the source: {name}")

        value_stats = None
        if verify_values:
            print(f"Verifying {len(preserved)} preserved tensors bit-for-bit (incl. PLE and MTP)")
            for index, name in enumerate(preserved, start=1):
                left, right = output.tensor(name), source.tensor(name)
                if left.dtype != right.dtype or not torch.equal(left, right):
                    fail(f"Preserved tensor differs from the BF16 source: {name}")
                if index % 200 == 0 or index == len(preserved):
                    print(f"  verified preserved tensors: {index}/{len(preserved)}")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            value_stats = check_quantized_values(output, source, device)

    result = {
        "quantized_linear_weights": sum(counts.values()),
        "quantized_linear_scales": sum(scale_counts.values()),
        "quantized_by_family": counts,
        "ple_bf16_shards": len(ple),
        "mtp_bf16_tensors": len(mtp),
        "preserved_bf16_tensors": len(preserved),
        "value_verification": verify_values,
        "dequantization_error": value_stats,
    }
    print("Saved checkpoint audit passed:")
    print(json.dumps({k: v for k, v in result.items() if k != "dequantization_error"}, indent=2))
    return result


def finalize_existing_work(args: argparse.Namespace, versions: dict[str, str], structure: dict | None) -> None:
    output_dir = args.output
    work_dir = work_directory_for(output_dir)
    if output_dir.exists():
        fail(f"Output already exists; refusing to overwrite: {output_dir}")
    if not work_dir.is_dir():
        fail(f"Work directory was not found: {work_dir}")

    ensure_mtp_copied(args.model, work_dir)
    restore_source_config(args.model, work_dir, versions["transformers"])
    sync_support_files(args.model, work_dir)
    audit = audit_saved_checkpoint(work_dir, args.model, verify_values=not args.skip_value_verification)
    manifest = {
        "source_model": str(args.model),
        "output_model": str(output_dir),
        "versions": versions,
        "scheme": "FP8_DYNAMIC",
        "targets": ["Linear"],
        "ignore": LAYERS_TO_IGNORE,
        "ple": {"source": str(args.model), "dtype": "bfloat16", "shards": EXPECTED_PLE_SHARDS},
        "mtp": {"source": str(args.model), "dtype": "bfloat16", "quantized": False},
        "load_time_linear_audit": structure,
        "audit": audit,
    }
    write_json(work_dir / "ptpc_quantization_manifest.json", manifest)
    work_dir.rename(output_dir)
    print(f"Quantization complete: {output_dir}")


def quantize(args: argparse.Namespace, versions: dict[str, str]) -> None:
    import torch
    from transformers import Qwen4MoeForConditionalGeneration

    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from llmcompressor.utils import load_context

    if torch.version.hip is None or not torch.cuda.is_available():
        fail("This script expects a ROCm PyTorch build with a visible GPU")
    work_dir = prepare_output_paths(args.output, args.min_free_disk_gib)
    args.offload_dir.mkdir(parents=True, exist_ok=True)
    print(f"Final output: {args.output}\nWork output:  {work_dir}")

    print("Loading Qwen4-MoE (MTP not loaded) and linearizing routed experts")
    with load_context(Qwen4MoeForConditionalGeneration, load_mtp=False):
        model = Qwen4MoeForConditionalGeneration.from_pretrained(
            str(args.model),
            dtype=torch.bfloat16,
            device_map="auto_offload",
            offload_folder=str(args.offload_dir),
            local_files_only=True,
        )
    model.eval()
    if hasattr(model, "mtp"):
        fail("MTP was instantiated; this recipe copies the BF16 MTP tensors instead")
    structure = audit_model_structure(model)

    recipe = QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=LAYERS_TO_IGNORE)
    print("Starting data-free FP8 PTPC quantization")
    oneshot(model=model, recipe=recipe, pipeline="datafree", tie_word_embeddings=False)
    model.save_pretrained(str(work_dir), save_compressed=True, max_shard_size=args.max_shard_size)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    finalize_existing_work(args, versions, structure)


def main() -> int:
    args = parse_args()
    args.model = args.model.resolve()
    args.output = args.output.resolve()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    versions = package_versions()
    print("Package versions:\n" + "\n".join(f"  {k}: {v}" for k, v in versions.items()))
    validate_source(args.model)
    if args.finalize_existing_work:
        finalize_existing_work(args, versions, structure=None)
    else:
        quantize(args, versions)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
