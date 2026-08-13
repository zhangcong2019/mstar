import argparse
import json
import os
import statistics
import time

import numpy as np
from PIL import Image


def load_image_uint8(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def build_obs(req: dict) -> dict:
    state = np.asarray(req.get("model_kwargs", {}).get("robot_state", []), dtype=np.float32)
    if state.size < 8:
        state = np.pad(state, (0, 8 - state.size))
    obs = {
        "observation/exterior_image_1_left": load_image_uint8(req["image_path"]),
        "observation/wrist_image_left": load_image_uint8(req["extra_image_paths"][0] if req["extra_image_paths"] else req["image_path"]),
        "observation/joint_position": state[:7].astype(np.float32),
        "observation/gripper_position": state[7:8].astype(np.float32),
        "prompt": req.get("prompt") or "manipulate the object",
    }
    if len(req.get("extra_image_paths", [])) > 1:
        obs["observation/exterior_image_2_left"] = load_image_uint8(req["extra_image_paths"][1])
    return obs


def percentile(values, p):
    return float(np.quantile(np.asarray(values, dtype=np.float64), p / 100.0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--requests-json",
        default="/home/cong/repo/mstar/test/pi05/perf_artifacts/data/droid_requests_30.json",
    )
    parser.add_argument("--config", default="pi05_droid")
    parser.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_droid")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-warmup", type=int, default=10)
    parser.add_argument("--output-dir", default="./openpi_pi05_3img_nocompile")
    args = parser.parse_args()

    from openpi.policies import policy_config
    from openpi.shared import download
    from openpi.training import config as openpi_config

    os.makedirs(args.output_dir, exist_ok=True)
    with open(args.requests_json) as f:
        requests = json.load(f)

    config = openpi_config.get_config(args.config)
    ckpt_dir = download.maybe_download(args.checkpoint)
    policy = policy_config.create_trained_policy(config, ckpt_dir, pytorch_device=args.device)

    warmup_obs = build_obs(requests[0])
    for _ in range(args.num_warmup):
        policy.infer(warmup_obs)

    per_request = []
    wall_start = time.monotonic()
    for i, req in enumerate(requests):
        obs = build_obs(req)
        t0 = time.perf_counter()
        result = policy.infer(obs)
        jct_ms = (time.perf_counter() - t0) * 1000.0
        internal_ms = float(result.get("policy_timing", {}).get("infer_ms", 0.0))
        actions = np.asarray(result["actions"])
        np.save(os.path.join(args.output_dir, f"req_{i:02d}_actions.npy"), actions)
        record = {
            "request_id": i,
            "jct_ms": jct_ms,
            "openpi_internal_infer_ms": internal_ms,
            "n_actions": int(actions.shape[0]),
            "action_dim": int(actions.shape[1]) if actions.ndim >= 2 else 0,
            "finite": bool(np.isfinite(actions).all()),
        }
        per_request.append(record)
        print(
            f"req {i:02d}: jct={jct_ms:.1f} ms internal={internal_ms:.1f} ms shape={actions.shape} finite={record['finite']}",
            flush=True,
        )

    wall_time = time.monotonic() - wall_start
    jcts = [r["jct_ms"] for r in per_request]
    internal = [r["openpi_internal_infer_ms"] for r in per_request]
    total_actions = sum(r["n_actions"] for r in per_request)
    result = {
        "system": "openpi",
        "model": "pi05",
        "openpi_config": args.config,
        "checkpoint": args.checkpoint,
        "num_requests": len(requests),
        "num_warmup": args.num_warmup,
        "completed": len(per_request),
        "failed": 0,
        "jct_mean_ms": statistics.mean(jcts),
        "jct_median_ms": statistics.median(jcts),
        "jct_std_ms": statistics.stdev(jcts) if len(jcts) > 1 else 0.0,
        "jct_p90_ms": percentile(jcts, 90),
        "jct_p95_ms": percentile(jcts, 95),
        "jct_p99_ms": percentile(jcts, 99),
        "openpi_internal_mean_ms": statistics.mean(internal),
        "actions_per_sec": total_actions / (sum(jcts) / 1000.0),
        "request_throughput": len(per_request) / wall_time if wall_time else 0.0,
        "per_request": per_request,
    }
    out_json = os.path.join(args.output_dir, "results.json")
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)
    print("=== summary ===")
    print(json.dumps({k: v for k, v in result.items() if k != "per_request"}, indent=2))
    print(f"results_json={out_json}")


if __name__ == "__main__":
    main()
