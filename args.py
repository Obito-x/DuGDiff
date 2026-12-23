import argparse


def parameter_parser():
    p = argparse.ArgumentParser(
        description="DuGDiff: Dual-View Graph Diffusion for rs-fMRI-based Brain Connectomes"
                    "(corrected implementation)")

    # data ------------------------------------------------------------
    p.add_argument("--data", type=str, default="",
                   help="path to the .npy dict with time series and labels")
    p.add_argument("--dataset", type=str, default="ADNI")
    p.add_argument("--timeseries-key", type=str, default="timeseries",
                   help="dict key of the time-series array (ADHD file uses 'timeseires')")
    p.add_argument("--label-key", type=str, default="label")
    p.add_argument("--roi", type=int, default=0,
                   help="keep the first N ROIs; 0 = keep all")
    p.add_argument("--max-frames", type=int, default=90,
                   help="keep the first N time points; 0 = use the longest scan")
    p.add_argument("--ts-node-axis", choices=["time", "roi"], default="time",
                   help="node axis of the time-series view. 'time' reproduces the "
                        "published ADNI runs (requires #frames == #ROIs); 'roi' "
                        "makes ROIs the nodes of both views and is needed to run "
                        "all 190 ROIs of the ADHD file")
    p.add_argument("--device", type=str, default="auto",
                   help="auto | cpu | cuda | cuda:0 ...")

    # model -----------------------------------------------------------
    p.add_argument("--hidden-channels", type=int, default=64)
    p.add_argument("--alpha", type=float, default=0.01,
                   help="residual weight of the attention update")
    p.add_argument("--layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.5)

    # optimisation ----------------------------------------------------
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--num-epoch", type=int, default=100)
    p.add_argument("--clip", type=float, default=1.0,
                   help="gradient-norm clip; 0 disables")
    p.add_argument("--n-repeated", type=int, default=5)
    p.add_argument("--seed", type=int, default=123,
                   help="base seed; run i uses seed + i")
    p.add_argument("--shuffle-seed", type=int, default=2,
                   help="split seed; with --vary-split each run uses seed + i instead")

    # protocol --------------------------------------------------------
    p.add_argument("--train-ratio", type=float, default=0.7)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--vary-split", action="store_true",
                   help="draw a new train/val/test split for every run")
    p.add_argument("--use-common-feature-removal", action="store_true",
                   help="enable SVD-guided feature dropping (the paper's full model)")
    p.add_argument("--n-remove-features", type=int, default=5,
                   help="number of feature dimensions dropped from each view")

    # output ----------------------------------------------------------
    p.add_argument("--out", type=str, default="", help="optional JSON result file")
    return p.parse_args()
