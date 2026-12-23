import json
import warnings

import numpy as np
import torch

from args import parameter_parser
from train import train


def pick_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def main():
    warnings.filterwarnings("ignore")
    args = parameter_parser()
    if not args.data:
        raise SystemExit("--data is required")
    device = pick_device(args.device)

    results = []
    for i in range(args.n_repeated):
        seed = args.seed + i
        split_seed = seed if args.vary_split else args.shuffle_seed
        print(f"\n===== Run {i + 1}/{args.n_repeated} "
              f"(seed={seed}, split_seed={split_seed}) =====")
        res = train(args, device, seed, split_seed)
        res.update({"run": i, "seed": seed, "split_seed": split_seed})
        results.append(res)
        print(f"ACC={res['acc']:.4f} AUC={res['auc']:.4f} F1={res['f1']:.4f} "
              f"SPE={res['spe']:.4f} SEN={res['sen']:.4f} "
              f"(best val {res['best_val_acc']:.4f} @ epoch {res['best_epoch']}, "
              f"{res['seconds']:.1f}s)")

    keys = ["acc", "auc", "f1", "spe", "sen"]
    summary = {}
    print(f"\n=== {args.dataset}: mean +/- std over {args.n_repeated} runs ===")
    for k in keys:
        vals = np.array([r[k] for r in results], dtype=float)
        summary[k] = [float(np.nanmean(vals)), float(np.nanstd(vals))]
        print(f"{k.upper():4s} {summary[k][0]:.4f} +/- {summary[k][1]:.4f}")

    out = {"dataset": args.dataset, "args": vars(args),
           "runs": results, "summary": summary}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2, ensure_ascii=False)
        print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
