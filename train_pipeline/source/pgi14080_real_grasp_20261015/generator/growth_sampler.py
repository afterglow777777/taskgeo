"""Production entry point for the connected implicit-solid growth pipeline.

The former point-cloud concatenation helpers live in
``legacy_growth_sampler.py`` for audit reproduction only. Keeping this module
as a narrow wrapper prevents production runs from accidentally selecting the
legacy generator.
"""

from inverse_pipeline import main


if __name__ == "__main__":
    raise SystemExit(main())
