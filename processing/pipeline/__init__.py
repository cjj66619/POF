# -*- coding: utf-8 -*-
"""Offline gait-phase pipeline: raw FSR+IMU+POF -> labelled 100 Hz merged.csv.

See ``processing/pipeline/README.md``. Entry point: ``run_pipeline.py``.
The modules use plain (non-package) imports and add their own directory to
``sys.path``, so run them as scripts via ``run_pipeline.py`` rather than relying
on package-relative imports.
"""
