"""M8.8 command line with explicit, immutable input paths."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .contracts import M88Config,ARMS
from .runner import evaluate,make_submission


def main():
    parser=argparse.ArgumentParser("WildSpeech M8.8 PHONO-FUSION")
    parser.add_argument("--data-root",required=True)
    parser.add_argument("--phase0-root",required=True)
    parser.add_argument("--m86-root",required=True)
    parser.add_argument("--cache-root",required=True)
    parser.add_argument("--output-root",required=True)
    parser.add_argument("--mode",choices=("SMOKE","SCREEN","FULL"),default="SCREEN")
    parser.add_argument("--arms",nargs="*",default=None)
    parser.add_argument("--train-device",choices=("cpu","cuda"),default="cpu",
                        help="Run Ridge item-teacher and outcome solves on CUDA; fail if GPU unavailable")
    parser.add_argument("--allow-unreviewed-child",action="store_true",
                        help="EXPLORATORY only; disables scientific promotion")
    parser.add_argument("--submit-arm",default="",help="FULL-promoted arm only")
    args=parser.parse_args()
    arms=(tuple(args.arms) if args.arms else
          (ARMS if args.mode=="FULL" else
           ("C0","E1","E2","E3","E4","E5","E7")))
    conf=M88Config(mode=args.mode,arms=tuple(arms),
                   allow_unreviewed_child=args.allow_unreviewed_child,
                   training_device=args.train_device)
    dirs=dict(data_root=args.data_root,phase0_root=args.phase0_root,
              m86_root=args.m86_root,cache_root=args.cache_root,
              output_root=args.output_root)
    if args.submit_arm:
        p=make_submission(**dirs,arm=args.submit_arm,config=conf)
        print("Verified submission created:",p)
    else:
        r=evaluate(**dirs,config=conf)
        from .gpu_ridge import training_report
        print(json.dumps({"mode":r["mode"],"output":r["output"],
                          "metrics":r["metrics"],"training":training_report()},indent=2))

if __name__=="__main__":main()
