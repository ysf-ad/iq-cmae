"""Shared raw signal sources and disjoint support/test partitions."""

from collections import defaultdict
import random
from torch.utils.data import ConcatDataset
from .italysig_raw_dataset import ItalySigRawDataset
from .ne_data_raw_dataset import NEDataRawDataset

BANDS = ["5 GHz Bandwidth", "10 GHz Bandwidth", "20 GHz Bandwidth"]


def raw_dataset(args, split, class_map=None):
    train = split == "train"
    options = dict(
        data_root=args.data_path,
        modality_mask=args.modality_mask,
        cache_dir=args.cache_dir,
        seed=args.seed,
    )
    if train:
        options.update(
            teacher_noise_std=args.noise_std,
            teacher_noise_snr_db=args.teacher_noise_snr_db,
            student_noise_std=args.student_noise_std,
            student_noise_snr_db=args.student_noise_snr_db,
        )
    if args.dataset_type == "italysig":
        ds = ItalySigRawDataset(**options)
        groups = defaultdict(list)
        for sample in ds.samples:
            groups[sample["modulation"]].append(sample)
        selected = []
        for label, group in sorted(groups.items()):
            random.Random(f"{args.seed}:{label}").shuffle(group)
            n = len(group)
            if n < 3:
                raise ValueError(f"Need at least three recordings for {label}")
            h = max(1, round(n * 0.15))
            part = {
                "train": group[2 * h :],
                "eval_train": group[:h],
                "eval_test": group[h : 2 * h],
            }[split]
            selected.extend(part[: max(1, int(len(part) * args.subset_ratio))])
        ds.samples = selected
        datasets = [ds]
    else:
        datasets = [
            NEDataRawDataset(
                **options,
                bandwidth=b,
                voltage_split=split,
                label_mode="fine_grained",
                subset_ratio=args.subset_ratio,
            )
            for b in args.bandwidths
        ]
    if not datasets or not all(len(ds) for ds in datasets):
        raise ValueError(
            f"Empty {split} split. Check --data_path, bandwidths and recordings per class."
        )
    labels = sorted(set().union(*(ds.class_to_idx for ds in datasets)))
    if class_map is None:
        class_map = {label: i for i, label in enumerate(labels)}
    if set(labels) != set(class_map):
        raise ValueError("Support and test classes differ")
    for ds in datasets:
        ds.class_to_idx = class_map
    return ConcatDataset(datasets), class_map
