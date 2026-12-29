"""Convert an ONNX model to a TensorRT engine.

Usage::

    python -m autotimm.flow.tensorrt_convert --onnx model.onnx --output model.engine
    # or
    autotimm-flow tensorrt-convert --onnx model.onnx --output model.engine
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def convert(
    onnx_path: str,
    engine_path: str,
    workspace_gb: int = 1,
    max_batch_size: int = 8,
) -> str:
    """Convert ONNX model to TensorRT engine. Returns the output path."""
    if max_batch_size < 1:
        raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")

    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx_path):
        errors = []
        for i in range(parser.num_errors):
            errors.append(str(parser.get_error(i)))
        raise RuntimeError("ONNX parsing failed:\n" + "\n".join(errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)

    # Attach an IOptimizationProfile whenever any input has dynamic dimensions (-1)
    dynamic_inputs = [
        network.get_input(i)
        for i in range(network.num_inputs)
        if any(dim == -1 for dim in network.get_input(i).shape)
    ]
    if dynamic_inputs:
        profile = builder.create_optimization_profile()
        for inp in dynamic_inputs:
            min_shape: list[int] = []
            opt_shape: list[int] = []
            max_shape: list[int] = []
            for axis, dim in enumerate(inp.shape):
                if dim != -1:
                    min_shape.append(dim)
                    opt_shape.append(dim)
                    max_shape.append(dim)
                elif axis == 0:
                    min_shape.append(1)
                    opt_shape.append(1)
                    max_shape.append(max_batch_size)
                else:
                    min_shape.append(64)
                    opt_shape.append(224)
                    max_shape.append(1024)
            profile.set_shape(
                inp.name, tuple(min_shape), tuple(opt_shape), tuple(max_shape)
            )
        config.add_optimization_profile(profile)

    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError(
            "TensorRT engine build failed (build_serialized_network returned None). "
            "Check the TensorRT log output for details."
        )

    out_path = Path(engine_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(engine)

    return engine_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert ONNX to TensorRT engine")
    parser.add_argument("--onnx", required=True, help="Path to ONNX model")
    parser.add_argument("--output", required=True, help="Output .engine path")
    parser.add_argument(
        "--workspace-gb",
        type=int,
        default=1,
        help="Workspace memory in GB (default: 1)",
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=8,
        help="Maximum batch size for dynamic input profiles (default: 8)",
    )
    args = parser.parse_args()

    try:
        path = convert(args.onnx, args.output, args.workspace_gb, args.max_batch_size)
        print(path)
    except Exception as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
