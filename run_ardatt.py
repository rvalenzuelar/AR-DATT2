#!/usr/bin/env python
"""
    AR-DATT -- run one experiment described by a YAML configuration file.

    Usage
    -----
        python run_ardatt.py config_california.yml
        python run_ardatt.py config_chile.yml --dry-run
        python run_ardatt.py config_chile.yml --set detection.ivt_threshold=300
        python run_ardatt.py config_chile.yml --set detection.ivt_threshold=300 \
                                              --set run.label=Chile_th300

    Everything about the experiment lives in the YAML file; nothing needs to be
    changed in this script. A threshold sweep is a shell loop:

        for t in 200 250 300; do
            python run_ardatt.py config_chile.yml \
                --set detection.ivt_threshold=$t --set run.label=Chile_th$t
        done
"""
import argparse
import sys

from ar_datt_run import load_config, run_ardatt, setup_logging


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Run an AR-DATT experiment from a YAML config file.")
    p.add_argument("config", nargs="?", default="config.yml",
                   help="YAML configuration file (default: config.yml)")
    p.add_argument("--set", dest="overrides", action="append", metavar="section.key=value",
                   help="override one configuration value; may be repeated")
    p.add_argument("--dry-run", action="store_true",
                   help="validate the configuration, print it, and process only the first time step")
    p.add_argument("--no-plots", action="store_true", help="skip the PNG maps")
    p.add_argument("-q", "--quiet", action="store_true", help="only warnings and errors")
    args = p.parse_args(argv)

    setup_logging(verbose=not args.quiet)
    try:
        cfg = load_config(args.config, args.overrides)
    except (FileNotFoundError, ValueError) as err:
        print(f"\nConfiguration error:\n{err}\n", file=sys.stderr)
        return 2

    if args.no_plots:
        cfg.plot.make_plots = False
    if args.dry_run:
        print("\n--- configuration actually used ---")
        print(cfg.describe())
        print("--- processing the first time step only ---\n")

    result = run_ardatt(cfg, write_outputs=not args.dry_run,
                        max_steps=1 if args.dry_run else None)
    print(f"\n{len(result.tracker.tracks)} track(s), "
          f"{len(result.per_step)} object detection(s).")
    for path in result.files[-4:]:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
