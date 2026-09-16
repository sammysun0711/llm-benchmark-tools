#!/usr/bin/env python3
"""Create a Qwen3.8-Flash-Next FP8 PTPC checkpoint.

The language-model Linear layers are quantized with llmcompressor FP8_DYNAMIC
(per-channel weights, dynamic per-token activations), except for the sensitive
architecture-specific families listed in ``LAYERS_TO_IGNORE``.

Two non-Linear/special subtrees are handled separately:

* PLE: use the 128 scalar-scaled FP8 embedding shards from the official Qwen
  FP8 checkpoint. PLE projections, convolution, and norms stay BF16.
* MTP: copy every original BF16 ``mtp.*`` tensor unchanged. Transformers 5.16
  intentionally does not instantiate the MTP model.

The script writes to a hidden sibling work directory, audits the saved
checkpoint, and renames it to the requested output only after validation.
It never overwrites an existing output or work directory.
"""

from __future__ import annotations

import argparse
import functools
import gc
import importlib.metadata
import json
import os
import re
import shutil
import sys
from contextlib import ExitStack
from pathlib import Path

from packaging.specifiers import SpecifierSet
from packaging.version import Version


DEFAULT_MODEL = Path("/models/Qwen3.8-Flash-Next")
DEFAULT_FP8_REFERENCE = Path("/models/Qwen3.8-Flash-Next-FP8")
DEFAULT_OUTPUT = Path("/models/Qwen3.8-Flash-Next-PTPC-FP8")

REQUIRED_GPU_COUNT = 8
EXPECTED_GPU_ARCH = "gfx942"

EXPECTED_LAYERS = 48
EXPECTED_EXPERTS = 512
EXPECTED_LINEAR_ATTN_LAYERS = 36
EXPECTED_SPARSE_ATTN_LAYERS = 12
EXPECTED_PLE_SHARDS = 128
EXPECTED_MTP_TENSORS = 31

EXPECTED_ROUTED_EXPERT_LINEARS = EXPECTED_LAYERS * EXPECTED_EXPERTS * 3
EXPECTED_SHARED_EXPERT_LINEARS = EXPECTED_LAYERS * 3
EXPECTED_GDN_LINEARS = EXPECTED_LINEAR_ATTN_LAYERS * 3
EXPECTED_SPARSE_ATTN_LINEARS = EXPECTED_SPARSE_ATTN_LAYERS * 4
EXPECTED_QUANTIZED_LINEARS = (
    EXPECTED_ROUTED_EXPERT_LINEARS
    + EXPECTED_SHARED_EXPERT_LINEARS
    + EXPECTED_GDN_LINEARS
    + EXPECTED_SPARSE_ATTN_LINEARS
)
EXPECTED_ALL_LINEARS = 74_563
EXPECTED_IGNORED_LINEARS = EXPECTED_ALL_LINEARS - EXPECTED_QUANTIZED_LINEARS

PLE_MODULE_NAME = (
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
)
PLE_TENSOR_PREFIX = f"{PLE_MODULE_NAME}."
PLE_SCALE_NAME = f"{PLE_MODULE_NAME}.weight_scale"
MTP_PREFIX = "mtp."
MTP_IGNORE_PATTERN = r"re:^mtp(?:\.|$)"

# The end anchors on the router patterns are deliberate. ``mlp.gate`` is a
# router and stays BF16; ``gate_proj`` is an expert matrix and is quantized.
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

ROUTED_EXPERT_WEIGHT_RE = re.compile(
    r"^model\.language_model\.layers\.\d+\.mlp\.experts\.\d+\."
    r"(?:gate_proj|up_proj|down_proj)\.weight$"
)
SHARED_EXPERT_WEIGHT_RE = re.compile(
    r"^model\.language_model\.layers\.\d+\.mlp\.shared_expert\."
    r"(?:gate_proj|up_proj|down_proj)\.weight$"
)
GDN_WEIGHT_RE = re.compile(
    r"^model\.language_model\.layers\.\d+\.linear_attn\."
    r"(?:in_proj_qkv|in_proj_z|out_proj)\.weight$"
)
SPARSE_ATTN_WEIGHT_RE = re.compile(
    r"^model\.language_model\.layers\.\d+\.self_attn\."
    r"(?:q_proj|k_proj|v_proj|o_proj)\.weight$"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--fp8-reference", type=Path, default=DEFAULT_FP8_REFERENCE
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--gpu-max-memory-gib",
        type=int,
        default=80,
        help=(
            "Per-GPU limit passed to Transformers device_map=auto. The default "
            "keeps the 95 GiB BF16 PLE table on CPU before it is replaced."
        ),
    )
    parser.add_argument(
        "--cpu-max-memory-gib",
        type=int,
        default=1536,
        help="CPU limit passed to Transformers device_map=auto.",
    )
    parser.add_argument(
        "--min-free-disk-gib",
        type=int,
        default=260,
        help="Minimum free space required on the output filesystem.",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help=(
            "Validate versions, configs, model structure, and layer selection "
            "without loading weights."
        ),
    )
    parser.add_argument(
        "--finalize-existing-work",
        action="store_true",
        help=(
            "Resume post-save normalization and audit from the hidden work "
            "directory without loading or quantizing the model again."
        ),
    )
    parser.add_argument(
        "--skip-value-verification",
        action="store_true",
        help="Skip bit-for-bit verification of copied MTP and PLE tensors.",
    )
    parser.add_argument(
        "--allow-untested-versions",
        action="store_true",
        help="Permit package versions outside the tested ranges.",
    )
    return parser.parse_args()


def fail(message: str) -> None:
    raise RuntimeError(message)


def distribution_version(name: str) -> Version:
    try:
        return Version(importlib.metadata.version(name))
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(f"Required package is not installed: {name}") from exc


def check_versions(allow_untested: bool) -> dict[str, str]:
    requirements = {
        "transformers": SpecifierSet(">=5.16.0,<5.17.0"),
        "llmcompressor": SpecifierSet(">=0.13.0,<0.14.0"),
        "compressed-tensors": SpecifierSet(">=0.18.0,<0.19.0"),
        "tokenizers": SpecifierSet(">=0.23.1,<0.24.0"),
    }
    versions: dict[str, str] = {}
    failures: list[str] = []
    for package, requirement in requirements.items():
        installed = distribution_version(package)
        versions[package] = str(installed)
        if installed not in requirement:
            failures.append(f"{package}=={installed} does not satisfy {requirement}")

    if failures and not allow_untested:
        fail(
            "Unsupported quantization environment:\n  - "
            + "\n  - ".join(failures)
            + "\nCreate an isolated environment with Transformers 5.16.x, "
            "llmcompressor 0.13.x, compressed-tensors 0.18.x, and "
            "tokenizers 0.23.x, then run:\n  "
            f"{sys.executable} {Path(__file__).name} --preflight-only"
        )
    if failures:
        print("WARNING: continuing with untested versions:")
        for item in failures:
            print(f"  - {item}")
    return versions


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def checkpoint_weight_map(model_dir: Path) -> dict[str, str]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = read_json(index_path)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            fail(f"Invalid or empty weight_map in {index_path}")
        return weight_map

    single_file = model_dir / "model.safetensors"
    if single_file.is_file():
        from safetensors import safe_open

        with safe_open(str(single_file), framework="pt", device="cpu") as handle:
            return {name: single_file.name for name in handle.keys()}

    fail(f"No safetensors checkpoint found in {model_dir}")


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
        filename = self.weight_map[name]
        tensor_slice = self._handle(filename).get_slice(name)
        return tensor_slice.get_dtype(), tuple(tensor_slice.get_shape())

    def tensor(self, name: str):
        filename = self.weight_map[name]
        return self._handle(filename).get_tensor(name)


def validate_model_inputs(model_dir: Path, fp8_reference: Path) -> None:
    for directory, label in [
        (model_dir, "BF16 source"),
        (fp8_reference, "official FP8 reference"),
    ]:
        if not directory.is_dir():
            fail(f"{label} directory does not exist: {directory}")
        if not (directory / "config.json").is_file():
            fail(f"{label} config does not exist: {directory / 'config.json'}")
        checkpoint_weight_map(directory)

    base_config = read_json(model_dir / "config.json")
    ref_config = read_json(fp8_reference / "config.json")
    if base_config.get("model_type") != "qwen4_exp":
        fail(f"Expected qwen4_exp source, got {base_config.get('model_type')!r}")
    if ref_config.get("model_type") != "qwen4_exp":
        fail(
            "Expected qwen4_exp official FP8 reference, got "
            f"{ref_config.get('model_type')!r}"
        )

    base_text = base_config.get("text_config", {})
    ref_text = ref_config.get("text_config", {})
    expected = {
        "num_hidden_layers": EXPECTED_LAYERS,
        "num_experts": EXPECTED_EXPERTS,
        "split_ngram_parts": EXPECTED_PLE_SHARDS,
        "mtp_num_hidden_layers": 1,
    }
    for key, value in expected.items():
        if base_text.get(key) != value:
            fail(f"Unexpected source text_config.{key}: {base_text.get(key)!r}")
        if ref_text.get(key) != value:
            fail(f"Unexpected reference text_config.{key}: {ref_text.get(key)!r}")

    # The published checkpoint uses the legacy label ``full_attention`` for
    # these 12 layers. Transformers 5.16 correctly normalizes that alias to
    # ``qwen_sparse_attention`` because each layer executes QSA with an
    # indexer rather than dense full attention.
    def normalize_layer_types(text_config: dict) -> list[str]:
        return [
            "qwen_sparse_attention" if item == "full_attention" else item
            for item in text_config.get("layer_types", [])
        ]

    expected_layer_types = [
        "qwen_sparse_attention" if (index + 1) % 4 == 0 else "linear_attention"
        for index in range(EXPECTED_LAYERS)
    ]
    base_layer_types = normalize_layer_types(base_text)
    ref_layer_types = normalize_layer_types(ref_text)
    if base_layer_types != expected_layer_types:
        fail("Unexpected normalized source text_config.layer_types schedule")
    if ref_layer_types != expected_layer_types:
        fail("Unexpected normalized reference text_config.layer_types schedule")

    compatibility_keys = [
        "hidden_size",
        "num_hidden_layers",
        "num_experts",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
        "ngram_size",
        "ngram_vocab_size_base",
        "split_ngram_parts",
        "vocab_size",
    ]
    mismatches = [
        key
        for key in compatibility_keys
        if base_text.get(key) != ref_text.get(key)
    ]
    if mismatches:
        fail(f"BF16/FP8 reference config mismatch for: {', '.join(mismatches)}")

    quant_config = ref_config.get("quantization_config", {})
    modules_to_convert = quant_config.get("modules_to_convert", [])
    declares_ple = any(
        "ple.ple_embedding.ngram_embedding" in item
        for item in modules_to_convert
    )
    if not declares_ple:
        print(
            "WARNING: the local official FP8 config omits modules_to_convert; "
            "validating the actual FP8 PLE tensors instead"
        )

    with CheckpointReader(fp8_reference) as reader:
        ple_shards = sorted(
            (
                name
                for name in reader.names()
                if name.startswith(f"{PLE_MODULE_NAME}.shard_")
                and name.endswith(".weight")
            ),
            key=ple_shard_number,
        )
        if len(ple_shards) != EXPECTED_PLE_SHARDS:
            fail(
                f"Expected {EXPECTED_PLE_SHARDS} FP8 PLE shards, "
                f"found {len(ple_shards)}"
            )
        for name in ple_shards:
            dtype, _ = reader.slice_info(name)
            if dtype != "F8_E4M3":
                fail(f"Official PLE shard is not FP8 E4M3: {name} ({dtype})")
        if PLE_SCALE_NAME not in reader.names():
            fail(f"Official PLE scale is missing: {PLE_SCALE_NAME}")
        scale_dtype, scale_shape = reader.slice_info(PLE_SCALE_NAME)
        if scale_dtype != "BF16" or scale_shape != (1,):
            fail(
                f"Unexpected official PLE scale: dtype={scale_dtype}, "
                f"shape={scale_shape}"
            )


def ple_shard_number(name: str) -> int:
    match = re.search(r"\.shard_(\d+)\.weight$", name)
    if match is None:
        fail(f"Invalid PLE shard name: {name}")
    return int(match.group(1))


def matches_ignore(name: str) -> bool:
    for target in LAYERS_TO_IGNORE:
        if target.startswith("re:"):
            if re.match(target[3:], name):
                return True
        elif name == target or name.endswith(f".{target}"):
            return True
    return False


def selected_linear_kind(name: str) -> str | None:
    weight_name = f"{name}.weight"
    if ROUTED_EXPERT_WEIGHT_RE.match(weight_name):
        return "routed_expert"
    if SHARED_EXPERT_WEIGHT_RE.match(weight_name):
        return "shared_expert"
    if GDN_WEIGHT_RE.match(weight_name):
        return "gdn"
    if SPARSE_ATTN_WEIGHT_RE.match(weight_name):
        return "qwen_sparse_attention"
    return None


def audit_model_structure(model) -> None:
    import torch

    counts = {
        "all": 0,
        "ignored": 0,
        "selected": 0,
        "routed_expert": 0,
        "shared_expert": 0,
        "gdn": 0,
        "qwen_sparse_attention": 0,
    }
    unexpected_selected: list[str] = []
    selected_router: list[str] = []

    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        counts["all"] += 1
        if matches_ignore(name):
            counts["ignored"] += 1
            continue
        counts["selected"] += 1
        kind = selected_linear_kind(name)
        if kind is None:
            unexpected_selected.append(name)
        else:
            counts[kind] += 1
        if name.endswith(".mlp.gate"):
            selected_router.append(name)

    expected = {
        "all": EXPECTED_ALL_LINEARS,
        "ignored": EXPECTED_IGNORED_LINEARS,
        "selected": EXPECTED_QUANTIZED_LINEARS,
        "routed_expert": EXPECTED_ROUTED_EXPERT_LINEARS,
        "shared_expert": EXPECTED_SHARED_EXPERT_LINEARS,
        "gdn": EXPECTED_GDN_LINEARS,
        "qwen_sparse_attention": EXPECTED_SPARSE_ATTN_LINEARS,
    }
    print("Linear selection audit:")
    for key in expected:
        print(f"  {key}: {counts[key]} (expected {expected[key]})")
    if counts != expected:
        fail(f"Linear selection counts do not match the reviewed plan: {counts}")
    if unexpected_selected:
        fail(
            "Unexpected Linear modules selected for quantization: "
            + ", ".join(unexpected_selected[:20])
        )
    if selected_router:
        fail("MoE routers were selected: " + ", ".join(selected_router[:20]))


def add_partial_forward_compatibility(model) -> int:
    """Make Accelerate-wrapped forwards acceptable to compressed-tensors.

    Transformers/Accelerate installs ``functools.partial`` forward callables on
    dispatched modules. compressed-tensors 0.18 uses ``forward.__func__`` both
    while installing quantized forwards and while converting the complete model
    to its data-free offload representation. A partial is callable but has no
    ``__func__`` attribute.

    Adding the underlying class forward as metadata preserves the existing
    callable until compressed-tensors replaces or wraps it. Patch every module,
    including ignored and container modules, because the data-free pipeline
    traverses the complete model rather than only quantized Linear layers.
    """

    patched = 0
    examples: list[str] = []
    for name, module in model.named_modules():
        forward = module.forward
        if isinstance(forward, functools.partial) and not hasattr(
            forward, "__func__"
        ):
            forward.__func__ = module.__class__.forward
            patched += 1
            if len(examples) < 5:
                examples.append(name)

    print(f"Added __func__ metadata to {patched} partial module forwards")
    if examples:
        print("  examples: " + ", ".join(examples))
    return patched


def run_meta_preflight(model_dir: Path) -> None:
    import torch
    from transformers import AutoConfig, Qwen4ExpForConditionalGeneration

    import llmcompressor.modeling.moe.linear_experts as linear_experts_module
    from llmcompressor.modeling.moe.linearize import (
        get_non_linearized_moes,
        linearize_moe,
    )

    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    originals = (
        linear_experts_module.ExpertMLPWithGate.copy_from_experts_module,
        linear_experts_module.ExpertMLPWithoutGate.copy_from_experts_module,
        linear_experts_module.offload_module,
    )
    try:
        # A meta tensor has no backing storage. For this structure-only check,
        # bypass data copies and offload registration while retaining the exact
        # modules and names that the real linearizer creates.
        linear_experts_module.ExpertMLPWithGate.copy_from_experts_module = (
            lambda self, experts, index: None
        )
        linear_experts_module.ExpertMLPWithoutGate.copy_from_experts_module = (
            lambda self, experts, index: None
        )
        linear_experts_module.offload_module = lambda module, **kwargs: module

        with torch.device("meta"):
            model = Qwen4ExpForConditionalGeneration(config)
        embedding = model.get_input_embeddings()
        if tuple(embedding.weight.shape) != (248_320, 2_560):
            fail(f"Unexpected input embedding shape: {tuple(embedding.weight.shape)}")

        fused_moes = get_non_linearized_moes(model)
        if len(fused_moes) != EXPECTED_LAYERS:
            fail(
                f"Expected {EXPECTED_LAYERS} fused MoE modules, "
                f"found {len(fused_moes)}"
            )
        linearize_moe(model)
        audit_model_structure(model)
        if any(
            name == "mtp" or name.startswith(MTP_PREFIX)
            for name, _ in model.named_modules()
        ):
            fail("Transformers unexpectedly instantiated MTP; review preservation logic")
    finally:
        (
            linear_experts_module.ExpertMLPWithGate.copy_from_experts_module,
            linear_experts_module.ExpertMLPWithoutGate.copy_from_experts_module,
            linear_experts_module.offload_module,
        ) = originals
        if "model" in locals():
            del model
        gc.collect()


def replace_ple_embedding_with_official_fp8(model, fp8_reference: Path) -> None:
    import torch

    modules = dict(model.named_modules())
    embedding = modules.get(PLE_MODULE_NAME)
    if embedding is None or not isinstance(embedding, torch.nn.Embedding):
        fail(f"Could not find PLE embedding module: {PLE_MODULE_NAME}")

    old_weight = embedding.weight
    if old_weight.device.type == "meta":
        fail("PLE embedding is on meta device after model load; cannot install FP8 data")
    if old_weight.device.type != "cpu":
        fail(
            "Expected the 102.4 GB PLE embedding to remain on CPU, but it is on "
            f"{old_weight.device}. Adjust device_map/max_memory before retrying."
        )

    expected_shape = tuple(old_weight.shape)
    print(
        "Replacing BF16 PLE embedding with official FP8 shards: "
        f"shape={expected_shape} device={old_weight.device}"
    )
    fp8_weight = torch.empty(
        expected_shape,
        dtype=torch.float8_e4m3fn,
        device=old_weight.device,
    )

    with CheckpointReader(fp8_reference) as reader:
        shard_names = sorted(
            (
                name
                for name in reader.names()
                if name.startswith(f"{PLE_MODULE_NAME}.shard_")
                and name.endswith(".weight")
            ),
            key=ple_shard_number,
        )
        if len(shard_names) != EXPECTED_PLE_SHARDS:
            fail(
                f"Expected {EXPECTED_PLE_SHARDS} PLE shards, "
                f"found {len(shard_names)}"
            )

        row_offset = 0
        for ordinal, name in enumerate(shard_names, start=1):
            shard = reader.tensor(name)
            if shard.dtype != torch.float8_e4m3fn:
                fail(f"PLE reference shard has wrong dtype: {name} ({shard.dtype})")
            row_end = row_offset + shard.shape[0]
            if row_end > expected_shape[0] or shard.shape[1] != expected_shape[1]:
                fail(f"PLE shard shape does not fit target: {name} {tuple(shard.shape)}")
            fp8_weight[row_offset:row_end].copy_(shard)
            row_offset = row_end
            if ordinal % 16 == 0 or ordinal == len(shard_names):
                print(f"  loaded PLE shards: {ordinal}/{len(shard_names)}")

        if row_offset != expected_shape[0]:
            fail(
                f"PLE row count mismatch: copied {row_offset}, "
                f"expected {expected_shape[0]}"
            )
        scale = reader.tensor(PLE_SCALE_NAME)
        if scale.dtype != torch.bfloat16 or tuple(scale.shape) != (1,):
            fail(
                f"Unexpected PLE scale dtype/shape: {scale.dtype} {tuple(scale.shape)}"
            )

    embedding.weight = torch.nn.Parameter(fp8_weight, requires_grad=False)

    text_config = model.config.get_text_config()
    text_config.ple_embedding_dtype = "float8_e4m3fn"
    # The nested language-model config normally aliases get_text_config(), but
    # set it explicitly in case a future Transformers release copies configs.
    model.model.language_model.config.ple_embedding_dtype = "float8_e4m3fn"

    del old_weight
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def copy_missing_support_files(source_dir: Path, output_dir: Path) -> None:
    weight_names = {
        "model.safetensors",
        "model.safetensors.index.json",
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
        "config.json",
    }
    for source in source_dir.iterdir():
        is_numbered_weight_shard = re.fullmatch(
            r"model-\d{5}-of-\d{5}\.safetensors", source.name
        )
        if source.name in weight_names or is_numbered_weight_shard:
            continue
        destination = output_dir / source.name
        if destination.exists():
            continue
        if source.is_file():
            shutil.copy2(source, destination)
        elif source.is_dir() and source.name != ".cache":
            shutil.copytree(source, destination)


def ensure_mtp_is_preserved(source_dir: Path, output_dir: Path) -> None:
    from compressed_tensors.utils import save_mtp_tensors_to_checkpoint

    output_names = checkpoint_weight_map(output_dir)
    if any(name.startswith(MTP_PREFIX) for name in output_names):
        print("MTP tensors are already present in the llmcompressor output")
    else:
        print("Copying original BF16 MTP tensors into the quantized checkpoint")
        save_mtp_tensors_to_checkpoint(str(source_dir), str(output_dir))

    config_path = output_dir / "config.json"
    config = read_json(config_path)
    text_config = config.setdefault("text_config", {})
    text_config["ple_embedding_dtype"] = "float8_e4m3fn"
    # Do not retain a compatibility alias if a caller added one externally.
    text_config.pop("num_mtp_layers", None)

    quant_config = config.get("quantization_config")
    if not isinstance(quant_config, dict):
        fail(f"Missing quantization_config in {config_path}")
    ignore = quant_config.setdefault("ignore", [])
    if not any(
        isinstance(item, str) and item.startswith("re:^mtp") for item in ignore
    ):
        ignore.append(MTP_IGNORE_PATTERN)
    write_json(config_path, config)


def ensure_ple_scale_is_canonical(
    output_dir: Path, fp8_reference: Path
) -> None:
    """Install the PLE scalar under the name expected by SGLang.

    Transformers' inverse one-to-many PLE conversion can rename an attached
    ``ngram_embedding.weight_scale`` buffer to ``shard_0.weight_scale``. Keep
    the large shard file untouched, remove that stale key from the index, and
    add the two-byte official scalar in a dedicated safetensors file.
    """

    from safetensors import safe_open
    from safetensors.torch import save_file

    index_path = output_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        fail(f"Expected sharded checkpoint index: {index_path}")
    index = read_json(index_path)
    weight_map = index.get("weight_map", {})

    stale_scale_names = [
        name
        for name in weight_map
        if name.startswith(f"{PLE_MODULE_NAME}.shard_")
        and name.endswith(".weight_scale")
    ]

    # SGLang enumerates tensor keys from every shard rather than trusting only
    # the index. Remove stale aliases physically from their shard files too.
    stale_locations: dict[Path, set[str]] = {}
    for shard_path in sorted(output_dir.glob("*.safetensors")):
        with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
            stale_in_file = {
                name
                for name in handle.keys()
                if name.startswith(f"{PLE_MODULE_NAME}.shard_")
                and name.endswith(".weight_scale")
            }
        if stale_in_file:
            stale_locations[shard_path] = stale_in_file

    for shard_path, names_to_remove in stale_locations.items():
        temporary = shard_path.with_name(f".{shard_path.name}.rewrite")
        if temporary.exists():
            fail(f"Stale PLE rewrite temporary already exists: {temporary}")
        with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata()
            retained = {
                name: handle.get_tensor(name)
                for name in handle.keys()
                if name not in names_to_remove
            }
            save_file(retained, temporary, metadata=metadata)
        with safe_open(str(temporary), framework="pt", device="cpu") as handle:
            remaining = set(handle.keys())
            if remaining & names_to_remove:
                fail(f"Failed to remove stale PLE scale keys from {shard_path}")
        os.replace(temporary, shard_path)
        print(
            f"Removed {len(names_to_remove)} stale PLE scale alias(es) "
            f"from {shard_path.name}"
        )

    with CheckpointReader(fp8_reference) as reference:
        scale = reference.tensor(PLE_SCALE_NAME).clone()
    scale_filename = "model_ple_scale.safetensors"
    save_file({PLE_SCALE_NAME: scale}, output_dir / scale_filename, metadata={"format": "pt"})

    for name in stale_scale_names:
        weight_map.pop(name, None)
    weight_map[PLE_SCALE_NAME] = scale_filename
    index["weight_map"] = weight_map
    # Replacing a scalar with the same scalar leaves logical tensor bytes
    # unchanged. Physical file bytes include safetensors headers and are not
    # what Transformers records in metadata.total_size.
    write_json(index_path, index)
    print(
        f"Installed canonical PLE scale {PLE_SCALE_NAME}; "
        f"removed {sum(map(len, stale_locations.values()))} physical alias(es) "
        f"and {len(stale_scale_names)} index alias(es)"
    )


def restore_sglang_deployment_config(
    source_dir: Path, output_dir: Path, transformers_version: str
) -> None:
    """Restore legacy checkpoint aliases required by this SGLang checkout.

    Transformers 5.16 correctly normalizes the 12 QSA layers to
    ``qwen_sparse_attention``. SGLang commit 540d564c19 implements QSA but its
    Qwen4-Exp decoder map still accepts the checkpoint-facing
    ``full_attention`` alias only, so retain that serialization spelling.
    """

    output_config_path = output_dir / "config.json"
    generated = read_json(output_config_path)
    quantization_config = generated.get("quantization_config")
    if not isinstance(quantization_config, dict):
        fail(f"Missing quantization_config in {output_config_path}")

    restored = read_json(source_dir / "config.json")
    restored["quantization_config"] = quantization_config
    restored["transformers_version"] = transformers_version
    restored.setdefault("text_config", {})["ple_embedding_dtype"] = (
        "float8_e4m3fn"
    )
    write_json(output_config_path, restored)
    print("Restored source config aliases for SGLang QSA compatibility")


def selected_weight_kind(name: str) -> str | None:
    if ROUTED_EXPERT_WEIGHT_RE.match(name):
        return "routed_expert"
    if SHARED_EXPERT_WEIGHT_RE.match(name):
        return "shared_expert"
    if GDN_WEIGHT_RE.match(name):
        return "gdn"
    if SPARSE_ATTN_WEIGHT_RE.match(name):
        return "qwen_sparse_attention"
    return None


def audit_saved_checkpoint(
    output_dir: Path,
    source_dir: Path,
    fp8_reference: Path,
    verify_values: bool,
) -> dict:
    config = read_json(output_dir / "config.json")
    source_config = read_json(source_dir / "config.json")
    quant_config = config.get("quantization_config", {})
    if quant_config.get("quant_method") != "compressed-tensors":
        fail(f"Unexpected quant_method: {quant_config.get('quant_method')!r}")
    if quant_config.get("format") != "float-quantized":
        fail(f"Unexpected quantization format: {quant_config.get('format')!r}")
    if config.get("text_config", {}).get("ple_embedding_dtype") != "float8_e4m3fn":
        fail("text_config.ple_embedding_dtype is not float8_e4m3fn")
    if config.get("text_config", {}).get("layer_types") != source_config.get(
        "text_config", {}
    ).get("layer_types"):
        fail("Saved text_config.layer_types differs from the SGLang-compatible source")
    if config.get("vision_config", {}).get("model_type") != source_config.get(
        "vision_config", {}
    ).get("model_type"):
        fail("Saved vision_config.model_type differs from the source checkpoint")
    ignore = quant_config.get("ignore") or []
    if not any(
        isinstance(item, str) and item.startswith("re:^mtp") for item in ignore
    ):
        fail("Saved quantization_config does not exclude the BF16 MTP subtree")

    counts = {
        "routed_expert": 0,
        "shared_expert": 0,
        "gdn": 0,
        "qwen_sparse_attention": 0,
    }
    scale_counts = {key: 0 for key in counts}
    forbidden_scale_fragments = [
        ".mlp.gate.weight_scale",
        ".mlp.shared_expert_gate.weight_scale",
        ".linear_attn.in_proj_a.weight_scale",
        ".linear_attn.in_proj_b.weight_scale",
        ".self_attn.indexer.index_qk_proj.weight_scale",
        "hyper_connection",
        "model.visual",
        "lm_head.weight_scale",
    ]

    with (
        CheckpointReader(output_dir) as output,
        CheckpointReader(source_dir) as source,
        CheckpointReader(fp8_reference) as reference,
    ):
        output_names = output.names()
        source_names = source.names()

        for name in output_names:
            kind = selected_weight_kind(name)
            if kind is not None:
                dtype, _ = output.slice_info(name)
                if dtype != "F8_E4M3":
                    fail(f"Selected weight is not FP8 E4M3: {name} ({dtype})")
                counts[kind] += 1
                continue

            if name.endswith(".weight_scale"):
                weight_name = name[: -len("_scale")]
                kind = selected_weight_kind(weight_name)
                if kind is not None:
                    dtype, shape = output.slice_info(name)
                    if dtype not in {"BF16", "F32"} or len(shape) != 2 or shape[1] != 1:
                        fail(
                            f"Invalid PTPC scale {name}: dtype={dtype}, shape={shape}"
                        )
                    scale_counts[kind] += 1

        expected_counts = {
            "routed_expert": EXPECTED_ROUTED_EXPERT_LINEARS,
            "shared_expert": EXPECTED_SHARED_EXPERT_LINEARS,
            "gdn": EXPECTED_GDN_LINEARS,
            "qwen_sparse_attention": EXPECTED_SPARSE_ATTN_LINEARS,
        }
        if counts != expected_counts:
            fail(f"Saved FP8 weight counts are wrong: {counts}, expected {expected_counts}")
        if scale_counts != expected_counts:
            fail(
                f"Saved PTPC scale counts are wrong: {scale_counts}, "
                f"expected {expected_counts}"
            )

        unexpected_scales = [
            name
            for name in output_names
            if name.endswith(".weight_scale")
            and name != PLE_SCALE_NAME
            and (
                name.startswith(MTP_PREFIX)
                or any(fragment in name for fragment in forbidden_scale_fragments)
                or ".ple." in name
            )
        ]
        if unexpected_scales:
            fail(
                "Excluded modules contain quantization scales: "
                + ", ".join(sorted(unexpected_scales)[:20])
            )

        ple_shards = sorted(
            (
                name
                for name in output_names
                if name.startswith(f"{PLE_MODULE_NAME}.shard_")
                and name.endswith(".weight")
            ),
            key=ple_shard_number,
        )
        if len(ple_shards) != EXPECTED_PLE_SHARDS:
            fail(
                f"Expected {EXPECTED_PLE_SHARDS} output PLE shards, "
                f"found {len(ple_shards)}"
            )
        if f"{PLE_MODULE_NAME}.weight" in output_names:
            fail("Output contains an unsplit PLE embedding tensor")
        for name in ple_shards:
            dtype, shape = output.slice_info(name)
            ref_dtype, ref_shape = reference.slice_info(name)
            if dtype != "F8_E4M3" or (dtype, shape) != (ref_dtype, ref_shape):
                fail(
                    f"Output PLE shard differs structurally from reference: {name} "
                    f"output={(dtype, shape)} reference={(ref_dtype, ref_shape)}"
                )
        if PLE_SCALE_NAME not in output_names:
            fail(f"Output PLE scale is missing: {PLE_SCALE_NAME}")
        output_scale_info = output.slice_info(PLE_SCALE_NAME)
        reference_scale_info = reference.slice_info(PLE_SCALE_NAME)
        if output_scale_info != reference_scale_info or output_scale_info != (
            "BF16",
            (1,),
        ):
            fail(
                "Output PLE scale differs structurally from the official reference: "
                f"output={output_scale_info}, reference={reference_scale_info}"
            )

        source_mtp = sorted(name for name in source_names if name.startswith(MTP_PREFIX))
        output_mtp = sorted(name for name in output_names if name.startswith(MTP_PREFIX))
        if len(source_mtp) != EXPECTED_MTP_TENSORS:
            fail(
                f"Expected {EXPECTED_MTP_TENSORS} source MTP tensors, "
                f"found {len(source_mtp)}"
            )
        if output_mtp != source_mtp:
            missing = sorted(set(source_mtp) - set(output_mtp))
            extra = sorted(set(output_mtp) - set(source_mtp))
            fail(f"MTP tensor set mismatch; missing={missing[:20]}, extra={extra[:20]}")
        for name in source_mtp:
            if output.slice_info(name) != source.slice_info(name):
                fail(f"MTP dtype/shape mismatch: {name}")

        if verify_values:
            print("Verifying copied PLE tensors bit-for-bit")
            for index, name in enumerate([*ple_shards, PLE_SCALE_NAME], start=1):
                if not torch_equal(output.tensor(name), reference.tensor(name)):
                    fail(f"PLE tensor differs from official FP8 reference: {name}")
                if index % 16 == 0 or index == len(ple_shards) + 1:
                    print(f"  verified PLE tensors: {index}/{len(ple_shards) + 1}")

            print("Verifying copied MTP tensors bit-for-bit")
            for index, name in enumerate(source_mtp, start=1):
                if not torch_equal(output.tensor(name), source.tensor(name)):
                    fail(f"MTP tensor differs from BF16 source: {name}")
                print(f"  verified MTP tensors: {index}/{len(source_mtp)}", end="\r")
            print()

            preserved_common = sorted(
                name
                for name in source_names & output_names
                if not name.startswith(MTP_PREFIX)
                and not name.startswith(PLE_TENSOR_PREFIX)
                and selected_weight_kind(name) is None
            )
            print(
                "Verifying all other common non-target tensors bit-for-bit: "
                f"{len(preserved_common)} tensors"
            )
            for index, name in enumerate(preserved_common, start=1):
                if output.slice_info(name) != source.slice_info(name):
                    fail(f"Preserved tensor dtype/shape differs from source: {name}")
                if not torch_equal(output.tensor(name), source.tensor(name)):
                    fail(f"Preserved tensor differs from BF16 source: {name}")
                if index % 100 == 0 or index == len(preserved_common):
                    print(
                        f"  verified preserved tensors: "
                        f"{index}/{len(preserved_common)}"
                    )

    result = {
        "quantized_linear_weights": sum(counts.values()),
        "quantized_linear_scales": sum(scale_counts.values()),
        "ple_fp8_shards": EXPECTED_PLE_SHARDS,
        "mtp_bf16_tensors": len(source_mtp),
        "value_verification": verify_values,
    }
    print("Saved checkpoint audit passed:")
    print(json.dumps(result, indent=2))
    return result


def torch_equal(left, right) -> bool:
    import torch

    return left.dtype == right.dtype and left.shape == right.shape and torch.equal(
        left, right
    )


def prepare_output_paths(output_dir: Path, minimum_free_gib: int) -> Path:
    output_dir = output_dir.resolve()
    parent = output_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    work_dir = parent / f".{output_dir.name}.llmcompressor-work"

    if output_dir.exists():
        fail(f"Output already exists; refusing to overwrite: {output_dir}")
    if work_dir.exists():
        fail(
            f"Work directory already exists, probably from an interrupted run: {work_dir}"
        )

    free_gib = shutil.disk_usage(parent).free / (1024**3)
    if free_gib < minimum_free_gib:
        fail(
            f"Only {free_gib:.1f} GiB is free on {parent}; "
            f"at least {minimum_free_gib} GiB is required"
        )
    return work_dir


def work_directory_for(output_dir: Path) -> Path:
    output_dir = output_dir.resolve()
    return output_dir.parent / f".{output_dir.name}.llmcompressor-work"


def finalize_existing_work(
    args: argparse.Namespace, versions: dict[str, str]
) -> None:
    output_dir = args.output.resolve()
    work_dir = work_directory_for(output_dir)
    if output_dir.exists():
        fail(f"Output already exists; refusing to overwrite: {output_dir}")
    if not work_dir.is_dir():
        fail(f"Existing work directory was not found: {work_dir}")

    ensure_mtp_is_preserved(args.model, work_dir)
    ensure_ple_scale_is_canonical(work_dir, args.fp8_reference)
    restore_sglang_deployment_config(
        args.model, work_dir, versions["transformers"]
    )
    copy_missing_support_files(args.model, work_dir)
    audit = audit_saved_checkpoint(
        work_dir,
        args.model,
        args.fp8_reference,
        verify_values=not args.skip_value_verification,
    )
    manifest = {
        "source_model": str(args.model.resolve()),
        "official_fp8_reference": str(args.fp8_reference.resolve()),
        "output_model": str(output_dir),
        "versions": versions,
        "scheme": "FP8_DYNAMIC",
        "targets": ["Linear"],
        "ignore": LAYERS_TO_IGNORE,
        "ple": {
            "source": str(args.fp8_reference.resolve()),
            "dtype": "float8_e4m3fn",
            "shards": EXPECTED_PLE_SHARDS,
        },
        "mtp": {
            "source": str(args.model.resolve()),
            "dtype": "bfloat16",
            "quantized": False,
        },
        "audit": audit,
    }
    write_json(work_dir / "ptpc_quantization_manifest.json", manifest)
    work_dir.rename(output_dir)
    print(f"Quantization complete: {output_dir}")


def quantize(args: argparse.Namespace, versions: dict[str, str]) -> None:
    import torch
    from transformers import AutoProcessor, Qwen4ExpForConditionalGeneration

    from llmcompressor import oneshot
    from llmcompressor.modeling.moe.linearize import load_quantizable_moe
    from llmcompressor.modifiers.quantization import QuantizationModifier

    if torch.version.hip is None:
        fail("This script expects a ROCm PyTorch build")
    if not torch.cuda.is_available():
        fail("No ROCm GPU is visible to PyTorch")
    if torch.cuda.device_count() < REQUIRED_GPU_COUNT:
        fail(
            f"Expected {REQUIRED_GPU_COUNT} visible MI308X GPUs, "
            f"found {torch.cuda.device_count()}"
        )
    for index in range(REQUIRED_GPU_COUNT):
        arch = torch.cuda.get_device_properties(index).gcnArchName.split(":", 1)[0]
        if arch != EXPECTED_GPU_ARCH:
            fail(f"GPU {index} is {arch}; expected {EXPECTED_GPU_ARCH}")

    output_dir = args.output.resolve()
    work_dir = prepare_output_paths(output_dir, args.min_free_disk_gib)
    print(f"Final output: {output_dir}")
    print(f"Work output:  {work_dir}")

    max_memory: dict[int | str, str] = {
        index: f"{args.gpu_max_memory_gib}GiB"
        for index in range(REQUIRED_GPU_COUNT)
    }
    max_memory["cpu"] = f"{args.cpu_max_memory_gib}GiB"

    print("Loading processor")
    processor = AutoProcessor.from_pretrained(
        args.model,
        local_files_only=True,
        use_fast=False,
    )

    print("Loading Qwen4-Exp and linearizing routed experts")
    with load_quantizable_moe(Qwen4ExpForConditionalGeneration):
        model = Qwen4ExpForConditionalGeneration.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            device_map="auto",
            max_memory=max_memory,
            low_cpu_mem_usage=True,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
        )
    model.eval()
    audit_model_structure(model)

    # This replacement is performed after model loading and before oneshot. The
    # data-free recipe never runs a forward pass, so Transformers does not need
    # an FP8-aware PLE forward. On save, the Qwen4 conversion mapping splits the
    # full embedding back into the checkpoint's 128 shard_N tensors.
    replace_ple_embedding_with_official_fp8(model, args.fp8_reference)
    add_partial_forward_compatibility(model)

    recipe = QuantizationModifier(
        targets="Linear",
        scheme="FP8_DYNAMIC",
        ignore=LAYERS_TO_IGNORE,
    )

    print("Starting data-free FP8 PTPC quantization")
    oneshot(
        model=model,
        processor=processor,
        recipe=recipe,
        dataset=None,
        pipeline="datafree",
        output_dir=str(work_dir),
        save_compressed=True,
        tie_word_embeddings=False,
        clear_sparse_session=True,
    )

    del model
    del processor
    gc.collect()
    torch.cuda.empty_cache()

    finalize_existing_work(args, versions)


def main() -> int:
    args = parse_args()
    args.model = args.model.resolve()
    args.fp8_reference = args.fp8_reference.resolve()
    args.output = args.output.resolve()

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    versions = check_versions(args.allow_untested_versions)
    print("Package versions:")
    for package, version in versions.items():
        print(f"  {package}: {version}")

    validate_model_inputs(args.model, args.fp8_reference)
    if args.finalize_existing_work:
        finalize_existing_work(args, versions)
        return 0
    run_meta_preflight(args.model)
    if args.preflight_only:
        print("Preflight passed; no model weights were loaded and no output was written")
        return 0

    quantize(args, versions)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
