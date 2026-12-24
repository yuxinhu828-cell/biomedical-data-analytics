# Data dictionary and integrity checks

The workflow expects CSV headers matching the archived notebook. No units, coding scheme, scale anchors or collection definitions are assumed beyond the field names; verify against the source documentation.

| Field | Expected representation | Meaning inferred from header |
|---|---|---|
| age | Numeric | Age |
| sleep_quality_index | Numeric | Sleep quality index |
| brain_fog_level | Numeric | Brain fog level |
| physical_pain_score | Numeric | Pain score |
| stress_level | Numeric | Stress level |
| depression_phq9_score | Numeric | PHQ-9 score (verify scoring convention) |
| fatigue_severity_scale_score | Numeric | Fatigue severity score |
| pem_duration_hours | Numeric | Post-exertional malaise duration, hours |
| hours_of_sleep_per_night | Numeric | Sleep duration, hours |
| pem_present | Numeric | PEM presence; expected binary 0/1 |
| gender | Categorical | Recorded gender |
| work_status | Categorical | Work status |
| social_activity_level | Categorical | Social activity level |
| exercise_frequency | Categorical | Exercise frequency |
| meditation_or_mindfulness | Categorical | Meditation/mindfulness |
| diagnosis | Target | Exactly Both, Depression or ME/CFS |

### Audit output

- Dataset dimensions and SHA-256 fingerprint; extra column count (extra columns are excluded from modeling).
- Missing values and missingness fraction per required field; blank strings are treated as missing.
- Counts of invalid numeric values (including infinities), missing/unsupported labels, fully missing features and class support.
- Potential range anomalies: negative age/durations, PHQ-9 outside 0–27, sleep duration outside 0–24, nonbinary PEM. These are review flags, not automatic outlier corrections. Verify source coding before use.
- Duplicate feature vectors (including records with different labels); duplicate full records based on modeled features and target.

No identifier or record-level values are written. A clean audit is a structural check, not confirmation that labels are clinically valid, that records are independent, or that data are representative. Review flags and provenance before training. Repeated participants require a grouped split after obtaining a reliable group identifier; this implementation assumes independent observations.
