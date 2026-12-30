# Turn review

[Archive review and coverage](archive-turns.md) · Open all runs (`internal-docs/artifacts/turns/v1/review.html`)

Interactive phone review (`internal-docs/artifacts/turns/review.html`) · Phone arcs (`internal-docs/artifacts/turns/phone_arcs.csv`) · Phone summary (`internal-docs/artifacts/turns/phone_summary.csv`) · Validation comparison (`internal-docs/artifacts/turns/validation_arcs.csv`)

Run python -m signals.turns --slopes. Uses only original phone measurements for the interactive review. Slopes comparison uses validation only. Run indices for Slopes follow masking.tracks, starting at zero. Phone runs start at 1. CSV point indices start at zero in the indicated stream. Slopes time is relative to the first fix.

Arc boundaries occur when wrapped bearing increments change sign. Exactly straight steps split arcs. Intervals outside 0.8–1.2 s, speeds outside 5–45 m/s, invalid compass bearings and ambiguous 180° jumps interrupt continuity. No smoothing, minimum swing or confidence cutoff. Noisy traverses can fragment. Open boundaries are visible and excluded from run consistency summaries.

Integrated curvature gives signed swing. Distance uses trapezoidal integration of GPS speed. Effective horizontal radius = length / absolute swing in radians. Radius is unstable near zero swing. Speed loss is signed and includes gravity and terrain effects. Within-arc CV is distance-weighted standard deviation of curvature divided by its absolute mean, undefined with only one interval. Across bounded arcs report median and median absolute deviation for duration, effective radius and speed loss. These are descriptive and mix different skiing styles.

Phone evidence divides absolute swing by the quadrature sum of endpoint bearing accuracy estimates. Independence, accuracy calibration and selection of extrema limit its interpretation. Slopes has no verified equivalent field so evidence is blank. The separate maximum inferred heading risk and count flag estimated points including shared endpoints.

Phone runs yielded 323 candidates, 302 bounded. Run 2 #27 is the 3.13° correction inside a longer sweep, retained at evidence 0.34. The full preceding arc begins at about 98 s, so it measures 38.01° rather than the 21.09° from the cropped 100 s view. Run 2 #16 is the long 185.65° left arc. Validation produced 1,613 measured-only candidates and 2,855 assisted, 1,639 touching reconstructed points. Increased coverage changes segmentation. Counts cannot establish accuracy. Review once with the skier before moving to terrain.
