# Finding (CORRECTED): FSR labels are NOT late — the "POF leads 0.2 s" was a metric artifact

Trials: walk2 / walk3 / walk5 (walk1/walk4 dropped — FSR right-heel unreliable).
Clock: all modalities aligned by the start 3-stomp single-anchor offset (FSR = reference).
FSR 6-phase = project's true contralateral 4-bit FSM (LR/MST/TS/PSW/ISW/MTSW), Otsu thresholds.

## What we tested
User hypothesis: the Otsu threshold is too high, so "contact" (LR onset) fires late.
Fix attempted: replace Otsu midpoint with a low baseline-departure (onset) threshold.

## Result: threshold is NOT the cause
The FSR L_heel signal rises NEAR-VERTICALLY at heel-strike (≈30 ms from baseline to
peak). Otsu on-threshold (~8500) and a low onset threshold (~4000) therefore give the
SAME heel-strike time to within a few ms. Lowering the threshold does not move LR onset
and it corrupted stride segmentation. Reverted to Otsu.

## What the "POF leads ~0.2 s" actually was
The POF heel intensity is a slowly-varying signal: it ramps gradually through swing and
then drops into a SHARP, DEEP trough at heel-strike. The earlier "POF onset" metric was a
low threshold crossed on the gradual pre-trough ramp, so it landed ~0.2 s early. That is a
measurement artifact, not an early contact.

The correct POF contact feature is the sharp deep trough (intensity minimum = max
pressure). It coincides with the FSR L_heel rise:

    t_FSR_heelstrike  -  t_POF_heel_min  =  -21, -16, -41 ms   (walk5; median -21 ms)

Independent check: IMU shank impact at first clean strides
    walk3 stride1  FSR=5.117 s  IMU_impact=5.119 s  (-2 ms)
    walk3 stride3  FSR=8.003 s  IMU_impact=7.994 s  (+9 ms)
=> FSR heel-strike = true mechanical initial contact.

## Conclusion
There is no real FSR/POF timing error and no label error. Alignment (stomp residual
2.3-2.9 ms IMU↔FSR) and the FSR 6-phase labels are valid. LR onset sits at the POF heel
trough (within ~20 ms); the POF intensity REBOUNDS through stance afterwards, which is why
LR visually looked like it "started at the rebound". No algorithm change needed.
The 5-panel figures and *_merged.csv (walk2/3/5) stand as-is.
