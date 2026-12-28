import argparse
import json
import time
from pathlib import Path

import torch


if __package__:
    from .models import FeatureEncoder
    from .models.checkpoint import load_encoder
else:
    from models import FeatureEncoder
    from models.checkpoint import load_encoder


def benchmark_eager(module, sample, device, warmup_iters, timing_iters):
    if device.type == "cuda":
        for _ in range(warmup_iters):
            with torch.no_grad():
                _ = module(sample)
        torch.cuda.synchronize()
    else:
        for _ in range(warmup_iters):
            with torch.no_grad():
                _ = module(sample)

    start_time = time.perf_counter()
    for _ in range(timing_iters):
        with torch.no_grad():
            _ = module(sample)
    if device.type == "cuda":
        torch.cuda.synchronize()
    total_time_s = time.perf_counter() - start_time
    avg_latency_ms = (total_time_s / timing_iters) * 1000.0
    throughput = timing_iters / total_time_s if total_time_s > 0 else 0.0
    return float(avg_latency_ms), float(throughput)


@torch.no_grad()
def benchmark_cuda_graph(module, sample, warmup_iters, timing_iters):
    if not sample.is_cuda:
        raise ValueError("CUDA-graph benchmarking requires a CUDA device")

    static_input = sample.clone()
    warmup_stream = torch.cuda.Stream()
    warmup_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup_stream):
        for _ in range(warmup_iters):
            with torch.no_grad():
                _ = module(static_input)
    torch.cuda.current_stream().wait_stream(warmup_stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_output = module(static_input)

    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()

    start_time = time.perf_counter()
    for _ in range(timing_iters):
        graph.replay()
    torch.cuda.synchronize()
    total_time_s = time.perf_counter() - start_time
    avg_latency_ms = (total_time_s / timing_iters) * 1000.0
    throughput = timing_iters / total_time_s if total_time_s > 0 else 0.0
    return float(avg_latency_ms), float(throughput), static_output.shape


def encoder_macs(encoder):
    """Count matrix and convolution MACs per sample, excluding elementwise ops."""
    width = encoder.cls_token.shape[-1]
    patches = next(iter(encoder.patch_embeds.values())).num_patches
    total = patches * sum(
        layer.proj.weight.numel() for layer in encoder.patch_embeds.values()
    )
    if encoder.fusion_type == "concat":
        total += patches * encoder.fusion_proj.weight.numel()

    def block_cost(tokens):
        # Four attention projections, QK and AV products, and two MLP layers.
        return 12 * tokens * width**2 + 2 * tokens**2 * width

    total += sum(
        len(blocks) for blocks in encoder.modality_blocks.values()
    ) * block_cost(patches)
    shared_patches = (
        patches * len(encoder.patch_embeds)
        if encoder.fusion_type == "token"
        else patches
    )
    return total + len(encoder.shared_blocks) * block_cost(shared_patches + 1)


def main(args):
    device = torch.device(args.device)

    if args.checkpoint:
        wrapper, config = load_encoder(args.checkpoint, device)
        args.s = config["s"]
        args.k = config.get("k")
        args.cw = config.get("cw", config.get("weight"))
    else:
        wrapper = (
            FeatureEncoder(
                args.s,
                embed_dim=args.embed_dim,
                depth=args.depth,
                num_heads=args.num_heads,
                fusion_type=args.fusion_type,
            )
            .to(device)
            .eval()
        )

    params = sum(p.numel() for p in wrapper.parameters())
    trainable_params = sum(p.numel() for p in wrapper.parameters() if p.requires_grad)

    sample = torch.randn(1, 6, args.input_size, args.input_size, device=device)

    macs = encoder_macs(wrapper)

    eager_latency_ms, eager_throughput = benchmark_eager(
        wrapper, sample, device, args.warmup_iters, args.timing_iters
    )

    cuda_graph_latency_ms = None
    cuda_graph_throughput = None
    if device.type == "cuda" and args.cuda_graph:
        cuda_graph_latency_ms, cuda_graph_throughput, _ = benchmark_cuda_graph(
            wrapper, sample, args.warmup_iters, args.timing_iters
        )

    results = {
        "checkpoint": args.checkpoint,
        "device": str(device),
        "input_shape": [1, 6, args.input_size, args.input_size],
        "shared_layers": args.s,
        "contrastive_last_k": args.k,
        "contrastive_weight": args.cw,
        "parameters": int(params),
        "trainable_parameters": int(trainable_params),
        "macs": float(macs),
        "flops_estimate": float(macs * 2.0),
        "warmup_iters": args.warmup_iters,
        "timing_iters": args.timing_iters,
        "eager_latency_ms": eager_latency_ms,
        "eager_throughput_samples_per_sec": eager_throughput,
        "cuda_graph_enabled": bool(device.type == "cuda" and args.cuda_graph),
        "cuda_graph_latency_ms": cuda_graph_latency_ms,
        "cuda_graph_throughput_samples_per_sec": cuda_graph_throughput,
        "cuda_graph_speedup": (
            eager_latency_ms / cuda_graph_latency_ms
            if cuda_graph_latency_ms and cuda_graph_latency_ms > 0
            else None
        ),
    }

    print(json.dumps(results, indent=2))

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Benchmark IQ-CMAE encoder inference")
    parser.add_argument(
        "--checkpoint", default="", type=str, help="Optional checkpoint path"
    )
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--input_size", choices=[224], default=224, type=int)
    parser.add_argument("--embed_dim", default=192, type=int)
    parser.add_argument("--depth", default=12, type=int)
    parser.add_argument("--num_heads", default=3, type=int)
    parser.add_argument("--s", default=9, type=int, help="Shared layers")
    parser.add_argument("--k", default=4, type=int, help="Contrastive last k layers")
    parser.add_argument("--cw", default=2.5, type=float, help="Contrastive weight")
    parser.add_argument("--fusion_type", default="concat", type=str)
    parser.add_argument("--warmup_iters", default=20, type=int)
    parser.add_argument("--timing_iters", default=100, type=int)
    parser.add_argument(
        "--cuda_graph",
        action="store_true",
        help="Also benchmark CUDA graph replay latency",
    )
    parser.add_argument(
        "--output", default="", type=str, help="Optional JSON output path"
    )
    main(parser.parse_args())
