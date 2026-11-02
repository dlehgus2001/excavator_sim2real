"""Material router; the original brick smoke implementation stays untouched."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--material',choices=('brick',),default='brick')
    args,rest=parser.parse_known_args(argv)
    from sim_isaac.smoke_brick_box import main as smoke
    return smoke(rest)


if __name__=='__main__': sys.exit(main())
