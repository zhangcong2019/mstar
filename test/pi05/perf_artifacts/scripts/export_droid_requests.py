"""Export a fixed set of DROID requests so mstar and openpi are fed identical input.

Defaults now point at durable in-repo paths rather than /tmp, which gets wiped.
Run from the mstar repo root with PYTHONPATH=/home/cong/repo/mstar.
"""

import argparse
import json
import os

from benchmark.dataset import DROIDDataset

REPO = "/home/cong/repo/mstar"
DEFAULT_IMAGE_CACHE = os.path.join(REPO, "mstar-benchmark-cache")
DEFAULT_OUT = os.path.join(REPO, "test/pi05/perf_artifacts/data/droid_requests_30.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-cache", default=DEFAULT_IMAGE_CACHE)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--num-requests", type=int, default=30)
    ap.add_argument("--hf-cache", default="/home/cong/.cache/huggingface")
    args = ap.parse_args()

    dataset = DROIDDataset(
        local_file_dir=args.image_cache,
        num_requests=args.num_requests,
        task="pi05",
        cache_dir=args.hf_cache,
    )
    requests = []
    for item in dataset.get_requests():
        requests.append(
            {
                "prompt": item.prompt,
                "image_path": item.image_path,
                "extra_image_paths": item.extra_image_paths,
                "model_kwargs": item.model_kwargs,
            }
        )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(requests, f, indent=2)
    print(f"wrote {len(requests)} requests to {args.out}")


if __name__ == "__main__":
    main()
