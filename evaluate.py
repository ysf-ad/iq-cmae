"""Evaluate the frozen student encoder from a full IQ-CMAE checkpoint."""

import argparse
import json
import os
from pathlib import Path
import time
import torch
from torch.utils.data import DataLoader
from iq_cmae.models.checkpoint import load_encoder
from iq_cmae.data.raw import BANDS, raw_dataset
from iq_cmae.probe import score


def _sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def measure_encoder_latency(
    model, sample_batch, device, warmup_iters=20, timing_iters=100, use_cuda_graph=False
):
    """
    Measure encoder latency on a fixed sample batch.
    Returns a dict with eager timing, and optionally CUDA-graph timing on GPU.
    """
    model.eval()
    sample_batch = sample_batch.to(device)

    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = model(sample_batch)
        _sync_device(device)

        start = time.perf_counter()
        for _ in range(timing_iters):
            _ = model(sample_batch)
        _sync_device(device)
        eager_total = time.perf_counter() - start

    batch_size = int(sample_batch.shape[0])
    eager_ms_per_batch = (eager_total / timing_iters) * 1000.0
    eager_ms_per_sample = eager_ms_per_batch / batch_size
    eager_samples_per_sec = (
        (timing_iters * batch_size) / eager_total if eager_total > 0 else 0.0
    )

    results = {
        "batch_size": batch_size,
        "warmup_iters": int(warmup_iters),
        "timing_iters": int(timing_iters),
        "eager_ms_per_batch": float(eager_ms_per_batch),
        "eager_ms_per_sample": float(eager_ms_per_sample),
        "eager_samples_per_sec": float(eager_samples_per_sec),
        "cuda_graph_enabled": bool(use_cuda_graph and device.type == "cuda"),
        "cuda_graph_ms_per_batch": None,
        "cuda_graph_ms_per_sample": None,
        "cuda_graph_samples_per_sec": None,
        "cuda_graph_speedup": None,
        "max_abs_diff": None,
    }

    if use_cuda_graph and device.type == "cuda":
        static_input = sample_batch.clone()
        warm_stream = torch.cuda.Stream()
        warm_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm_stream):
            for _ in range(warmup_iters):
                _ = model(static_input)
        torch.cuda.current_stream().wait_stream(warm_stream)
        _sync_device(device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_latent = model(static_input)

        with torch.no_grad():
            eager_latent = model(sample_batch)
        graph.replay()
        _sync_device(device)

        max_abs_diff = float((eager_latent - static_latent).abs().max().item())

        start = time.perf_counter()
        for _ in range(timing_iters):
            graph.replay()
        _sync_device(device)
        graph_total = time.perf_counter() - start

        graph_ms_per_batch = (graph_total / timing_iters) * 1000.0
        graph_ms_per_sample = graph_ms_per_batch / batch_size
        graph_samples_per_sec = (
            (timing_iters * batch_size) / graph_total if graph_total > 0 else 0.0
        )

        results.update(
            {
                "cuda_graph_ms_per_batch": float(graph_ms_per_batch),
                "cuda_graph_ms_per_sample": float(graph_ms_per_sample),
                "cuda_graph_samples_per_sec": float(graph_samples_per_sec),
                "cuda_graph_speedup": float(eager_ms_per_batch / graph_ms_per_batch)
                if graph_ms_per_batch > 0
                else None,
                "max_abs_diff": max_abs_diff,
            }
        )

    return results


@torch.no_grad()
def raw_features(model, args):
    support, classes = raw_dataset(args, "eval_train")
    test, _ = raw_dataset(args, "eval_test", classes)
    batches = []
    labels = []
    for split in (support, test):
        for batch in DataLoader(
            split, batch_size=args.batch_size, num_workers=args.num_workers
        ):
            batches.append(model(batch["image"].to(args.device)).cpu())
            labels.extend(batch["label"].tolist())
    return torch.cat(batches), labels, len(support)


def main():
    parser = argparse.ArgumentParser("IQ-CMAE Evaluation")
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--data_path", default=None, type=str)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu", type=str
    )
    parser.add_argument(
        "--shots", default=10, type=int, help="Shots per class (-1 for full)"
    )

    # Model Args (Must match training)
    parser.add_argument("--s", default=None, type=int, help="Shared layers")
    parser.add_argument("--k", default=None, type=int, help="Contrastive last k")
    parser.add_argument("--fusion_type", default=None, type=str)
    parser.add_argument(
        "--embed_dim", default=None, type=int, help="Embedding dimension"
    )
    parser.add_argument("--depth", default=None, type=int, help="Encoder depth")
    parser.add_argument(
        "--num_heads", default=None, type=int, help="Number of attention heads"
    )
    parser.add_argument(
        "--bandwidth",
        default=None,
        type=str,
        help='Specific bandwidth to evaluate (e.g. "5 GHz Bandwidth")',
    )
    parser.add_argument(
        "--measure_latency",
        action="store_true",
        help="Measure encoder latency before feature extraction",
    )
    parser.add_argument(
        "--use_cuda_graph",
        action="store_true",
        help="Also benchmark CUDA graph replay latency (CUDA only)",
    )
    parser.add_argument(
        "--latency_warmup_iters",
        default=20,
        type=int,
        help="Warmup iterations for latency measurement",
    )
    parser.add_argument(
        "--latency_timing_iters",
        default=100,
        type=int,
        help="Timing iterations for latency measurement",
    )
    parser.add_argument(
        "--latency_out",
        default="",
        type=str,
        help="Optional JSON path for latency results",
    )

    parser.add_argument("--dataset_type", choices=["ne_data_raw", "italysig"])
    parser.add_argument("--subset_ratio", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--cache_dir")
    args = parser.parse_args()
    if (
        not 0 < args.subset_ratio <= 1
        or min(args.latency_timing_iters, args.batch_size) < 1
    ):
        parser.error("Invalid subset, batch size or timing count")
    torch.set_num_threads(1)
    device = torch.device(args.device)
    if device.type == "cpu":
        os.environ["CAPC_FORCE_CPU"] = "1"
    model, cfg = load_encoder(
        args.checkpoint,
        device,
        **{
            k: vars(args)[k]
            for k in ("s", "k", "fusion_type", "embed_dim", "depth", "num_heads")
        },
    )
    args.dataset_type = args.dataset_type or cfg["dataset_type"]
    args.data_path = args.data_path or cfg["data_path"]
    args.seed = cfg.get("seed", 42)
    args.modality_mask = cfg.get("modality_mask", "all")
    args.bandwidths = (
        [args.bandwidth] if args.bandwidth else cfg.get("bandwidths", BANDS)
    )
    if args.measure_latency:
        timing = measure_encoder_latency(
            model,
            torch.zeros(1, 6, 224, 224),
            device,
            args.latency_warmup_iters,
            args.latency_timing_iters,
            args.use_cuda_graph,
        )
        print(json.dumps(timing))
        if args.latency_out:
            dest = Path(args.latency_out)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(timing, indent=2))
    features, labels, support_size = raw_features(model, args)
    draws = score(features, labels, shots=args.shots, support_size=support_size)
    print(f"Test Accuracy: {sum(draws) / len(draws):.2f}%")
    print(
        json.dumps(
            dict(
                classes=len(set(labels)),
                mean_pct=sum(draws) / len(draws),
                draws=draws,
            )
        )
    )


if __name__ == "__main__":
    main()
