# -*- coding: utf-8 -*-
"""Central path configuration for the POF insole + IMU gait-phase project.

All scripts resolve their data / result locations from here, so the whole
project folder can be moved between machines (or renamed) without editing any
code. If your layout ever changes, edit ONLY the paths in this file.

PROJECT_ROOT is the folder that contains this config.py.
"""
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ---- data ----
DATA_DIR      = os.path.join(PROJECT_ROOT, "data")
RAW_DIR       = os.path.join(DATA_DIR, "raw")
FSR_RAW       = os.path.join(RAW_DIR, "fsr")     # FSR .csv / .txt (gold-standard labels)
IMU_RAW       = os.path.join(RAW_DIR, "imu")     # Movella DOT exports
POF_RAW       = os.path.join(RAW_DIR, "pof")     # POF intensity CSVs extracted from video
VIDEO_RAW     = os.path.join(RAW_DIR, "video")   # raw smartphone videos of the POF end-faces
SESSIONS_RAW  = os.path.join(RAW_DIR, "sessions")  # one subfolder per recording (FSR+IMU[+POF])
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")    # aligned / feature / label datasets
CALIB_DIR     = os.path.join(DATA_DIR, "calibration")  # POF calibration videos + summary

# ---- results ----
RESULTS_DIR   = os.path.join(PROJECT_ROOT, "results")
FIGURES_DIR   = os.path.join(RESULTS_DIR, "figures")

# Per-session labelled outputs (each has merged.csv @100Hz with phase_idx labels).
# These are the inputs to the gait-phase classifier in processing/recognition/.
SESSIONS_DIR  = os.path.join(RESULTS_DIR, "POF_processed_20sessions")

# Curated, ordered, training-ready dataset built by the one-click pipeline
# (processing/pipeline/).  Approved sessions live here as numbered subfolders
# ``NN_<label>/merged.csv`` (directly readable by recognition/dataset.py); the
# review inbox + manifest + REVIEW.html also live under here.
STAGE_DIR     = os.path.join(DATA_DIR, "_stage_crop")

# ---- recognition (gait-phase classifier) ----
RECOGNITION_DIR = os.path.join(PROJECT_ROOT, "processing", "recognition")
WINDOWS_DIR     = os.path.join(PROCESSED_DIR, "windows")   # cached windowed dataset
MODELS_DIR      = os.path.join(RECOGNITION_DIR, "checkpoints")  # saved model weights

# Make sure the standard output directories exist (safe / idempotent).
for _d in (FSR_RAW, IMU_RAW, POF_RAW, VIDEO_RAW, SESSIONS_RAW, PROCESSED_DIR, CALIB_DIR,
           FIGURES_DIR, WINDOWS_DIR, MODELS_DIR):
    os.makedirs(_d, exist_ok=True)
