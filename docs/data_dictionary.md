# Data dictionary and integrity checks

The workflow expects the original coursework CSV schema. No units, coding scheme, scale anchors or collection definitions are assumed beyond the field names; verify against the source documentation.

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

- Dataset dimensions and extra column count (extra columns are excluded from modeling). The source fingerprint is written to a separate private provenance file, never the public report.
- Missing values and missingness fraction per required field; blank strings are treated as missing.
- Counts of invalid numeric values (including infinities), missing/unsupported labels, fully missing features and class support.
- Potential range anomalies: negative age/durations, PHQ-9 outside 0–27, sleep duration outside 0–24, nonbinary PEM. These are review flags, not automatic outlier corrections. Verify source coding before use.
- Duplicate feature vectors (including records with different labels); duplicate full records based on modeled features and target.

The preprocessing pipeline fits numeric median and scaling statistics within training folds; missing/unseen categorical values have explicit encoded levels. No identifier or record-level values are written. A clean audit is a structural check, not confirmation that labels are clinically valid, that records are independent, or that data are representative. Review flags and provenance before training. Repeated participants require a grouped split after obtaining a reliable group identifier; this implementation assumes independent observations.

### Potential target overlap

The executed sensitivity experiment excludes brain fog level, PHQ-9, fatigue severity, PEM presence and PEM duration because these symptom fields may overlap with the construction of the recorded labels. The actual source definitions and collection process are unverified; this is a sensitivity check rather than proof of label leakage.

