"""ItalySig recordings with the same six-channel transforms as Orange."""

import json
from pathlib import Path
import numpy as np
from .discovery import compute_noise_seed
from .ne_data_raw_dataset import NEDataRawDataset


class ItalySigRawDataset(NEDataRawDataset):
    def __init__(self, data_root, image_size=224, **options):
        super().__init__(data_root, bandwidth=None, image_size=image_size, **options)

    def _discover_samples(self, file_list, limit, split, ratio, seed, excluded):
        root = Path(self.data_root)
        samples = []
        for path in sorted(root.rglob("*.sigmf-data")):
            relative = path.relative_to(root)
            if len(relative.parts) < 2:
                raise ValueError("Expected one directory per ItalySig class")
            samples.append(
                dict(
                    file_path=str(path),
                    modulation=relative.parts[0],
                    noise_seed=compute_noise_seed(relative.as_posix()),
                )
            )
        if ratio < 1:
            idx = np.random.default_rng(seed).choice(
                len(samples), size=int(len(samples) * ratio), replace=False
            )
            samples = [samples[i] for i in idx]
        return samples

    def _load_sigmf_file(self, file_path):
        meta_path = Path(file_path).with_suffix(".sigmf-meta")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        datatype = meta.get("global", {}).get("core:datatype", "cf32_le")
        if datatype not in ("ci16_le", "cf32_le"):
            raise ValueError(f"Unsupported ItalySig datatype {datatype}")
        dtype = "<i2" if datatype == "ci16_le" else "<f4"
        iq = np.fromfile(file_path, dtype=dtype).reshape(-1, 2).T.astype(np.float32)
        capture = (meta.get("captures") or [{}])[0]
        iq *= float(capture.get("capture_details:acq_scale_factor", 1))
        return iq, {"sample_count": iq.shape[1]}
