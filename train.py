"""Pretrain IQ-CMAE on raw signals."""

import argparse
import torch
from iq_cmae.data.raw import BANDS
from iq_cmae.training import train


def get_args_parser():
    parser = argparse.ArgumentParser("IQ-CMAE Training")

    parser.add_argument(
        "--recipe",
        choices=["feature", "queue", "token", "token-fixed"],
        default="feature",
        help="Training recipe (default: feature). Explicit numeric settings override recipe defaults.",
    )
    # Primary Hyperparameters
    parser.add_argument(
        "--cw", default=2.5, type=float, help="Contrastive weight (lambda)"
    )
    parser.add_argument(
        "--k",
        default=4,
        type=int,
        help="Last K transformer blocks receiving contrastive gradients (0 allows all gradients)",
    )
    parser.add_argument(
        "--s",
        default=9,
        type=int,
        help="Shared encoder blocks (12=early, 9=mid, 0=late)",
    )

    # Training Config
    parser.add_argument(
        "--batch_size", default=None, type=int, help="Batch size per GPU"
    )
    parser.add_argument("--epochs", default=None, type=int)
    parser.add_argument("--warmup_epochs", default=None, type=int)
    rates = parser.add_mutually_exclusive_group()
    rates.add_argument(
        "--lr", default=None, type=float, help="absolute AdamW learning rate"
    )
    rates.add_argument(
        "--blr", type=float, help="Base learning rate scaled by batch_size / 256"
    )
    parser.add_argument("--weight_decay", default=0.05, type=float)

    # Model Config
    parser.add_argument(
        "--input_size", choices=[224], default=224, type=int, help="images input size"
    )
    parser.add_argument(
        "--embed_dim", default=192, type=int, help="Embedding dimension"
    )
    parser.add_argument("--depth", default=12, type=int, help="Encoder depth")
    parser.add_argument(
        "--num_heads", default=3, type=int, help="Number of attention heads"
    )
    parser.add_argument(
        "--mask_ratio",
        default=0.75,
        type=float,
        help="Masking ratio (percentage of removed patches).",
    )
    parser.add_argument(
        "--fusion_type",
        default="concat",
        type=str,
        help="Fusion type for Mid-Fusion (concat, mean, add)",
    )

    # Data Config
    parser.add_argument(
        "--dataset_type",
        choices=["ne_data_raw", "italysig"],
        default="ne_data_raw",
        type=str,
        help="Raw Orange or ItalySig",
    )
    parser.add_argument(
        "--data_path", default="data/ne-data", type=str, help="dataset path"
    )
    parser.add_argument(
        "--output_dir",
        default="./outputs/train_run",
        help="path where to save, empty for no saving",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="device to use for training / testing",
    )
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument(
        "--pin_mem",
        action="store_true",
        help="Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.",
    )
    parser.add_argument("--no_pin_mem", action="store_false", dest="pin_mem", help="")
    parser.set_defaults(pin_mem=True)

    # Noise Config
    parser.add_argument(
        "--noise_std",
        default=0.6,
        type=float,
        help="Teacher noise relative to each IQ trace standard deviation",
    )
    parser.add_argument(
        "--teacher_noise_snr_db",
        default=None,
        type=float,
        help="SNR dB for teacher noise (overrides noise_std)",
    )
    parser.add_argument(
        "--student_noise_std",
        default=0.0,
        type=float,
        help="Standard deviation of noise for student",
    )
    parser.add_argument(
        "--student_noise_snr_db",
        default=None,
        type=float,
        help="SNR dB for student noise",
    )
    parser.add_argument(
        "--subset_ratio",
        default=1.0,
        type=float,
        help="Ratio of data to use (for fast debugging/verification)",
    )
    parser.add_argument("--bandwidths", nargs="+", default=BANDS)
    parser.add_argument(
        "--modality_mask",
        default="all",
        type=str,
        choices=["all", "constellation", "gaf", "spectrogram"],
    )
    parser.add_argument("--cache_dir", default=None, type=str, help="Cache directory")

    parser.add_argument(
        "--save_every",
        type=int,
        default=1,
        help="Numbered checkpoint interval, 0 for final only",
    )
    return parser


def parse_args(argv=None):
    parser = get_args_parser()
    args = parser.parse_args(argv)
    token = args.recipe.startswith("token")
    fixed = args.recipe == "token-fixed"
    if token and args.fusion_type != "concat":
        parser.error("Token recipes require --fusion_type concat")
    if args.batch_size is None:
        args.batch_size = 64 if token else 32
    if args.epochs is None:
        args.epochs = 50 if token else 30
    if args.lr is None:
        args.lr = 1e-4 if fixed else 1.5e-4
    if args.warmup_epochs is None:
        args.warmup_epochs = 0 if fixed else 10
    if args.recipe != "queue" and args.cw and args.batch_size < 2:
        parser.error("In-batch negatives require a batch size of at least two")
    if args.blr is not None:
        args.lr = args.blr * args.batch_size / 256
    if len(set(b.replace(" ", "") for b in args.bandwidths)) != len(args.bandwidths):
        parser.error("Duplicate bandwidths")
    if (
        min(args.epochs, args.batch_size, args.lr) <= 0
        or min(args.warmup_epochs, args.save_every, args.num_workers) < 0
        or not 0 < args.subset_ratio <= 1
    ):
        parser.error("Invalid training settings")
    return args


if __name__ == "__main__":
    train(parse_args())
