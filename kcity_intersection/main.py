"""호환용 진입점: `python -m kcity_intersection.main ...` == `python -m scenario_generation.main ...`"""
import sys

from scenario_generation.main import build_parser, main  # noqa: F401

if __name__ == "__main__":
    sys.exit(main())
