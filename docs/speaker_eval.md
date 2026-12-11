# Speaker Verification Threshold Evaluation

- Generated: `2026-12-10 02:25:57 UTC`
- Owner clips (`C:\Users\DELL\Desktop\Swiby\data\eval\me`): **10**
- Other-speaker clips (`C:\Users\DELL\Desktop\Swiby\data\eval\others`): **10**
- Enrolled voiceprint clip spread: `mean=0.7505`, `std=0.1152`

## Score Distributions

| Group | Count | Min | P10 | Median (P50) | Mean | Std | P90 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Owner (`me`) | 10 | 0.5740 | 0.5893 | 0.6684 | 0.6594 | 0.0528 | 0.7230 | 0.7433 |
| Others (`others`) | 10 | 0.0200 | 0.0267 | 0.0812 | 0.0779 | 0.0399 | 0.1276 | 0.1434 |

## Threshold Sweep (0.20 to 0.80, step 0.05)

| Threshold | FAR (Others Accepted) | FRR (Owner Rejected) | |FAR - FRR| |
| ---: | ---: | ---: | ---: |
| 0.20 | 0.00% | 0.00% | 0.00% |
| 0.25 | 0.00% | 0.00% | 0.00% |
| 0.30 | 0.00% | 0.00% | 0.00% |
| 0.35 | 0.00% | 0.00% | 0.00% |
| 0.40 **(EER)** | 0.00% | 0.00% | 0.00% |
| 0.45 | 0.00% | 0.00% | 0.00% |
| 0.50 | 0.00% | 0.00% | 0.00% |
| 0.55 | 0.00% | 0.00% | 0.00% |
| 0.60 | 0.00% | 20.00% | 20.00% |
| 0.65 | 0.00% | 40.00% | 40.00% |
| 0.70 | 0.00% | 80.00% | 80.00% |
| 0.75 | 0.00% | 100.00% | 100.00% |
| 0.80 | 0.00% | 100.00% | 100.00% |

## Recommendation

- **Equal Error Rate (EER)**: `0.00%` at threshold **`0.40`**
- Recommended `security.speaker_threshold`: **`0.40`**
- Recommended `security.speaker_high_threshold`: **`0.55`**

Update `config/settings.yaml` with these evaluated values rather than guessing.
