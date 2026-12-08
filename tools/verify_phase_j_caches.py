from pathlib import Path
import numpy as np

root = Path("data/cache_preds")
for path in sorted(root.glob("head_b_qwen3b_rgbd_*.npz")):
    with np.load(path, allow_pickle=False) as data:
        summary = {key: (data[key].shape, str(data[key].dtype)) for key in data.files}
    print(f"{path.name}\t{summary}")
