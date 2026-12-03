# CareerCompass Intent Classifier Evaluation

Evaluated strictly on held-out `test_phrases` from `data/intents.json` (never used during training).

## Summary

- **Total Held-Out Test Phrases:** 96
- **Correct Predictions:** 95
- **Overall Accuracy:** 98.96% (0.9896)
- **Confidence Threshold:** 0.35

## Per-Intent Precision & Recall

| Intent | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| `greeting` | 1.00 | 1.00 | 1.00 | 6 |
| `goodbye` | 1.00 | 1.00 | 1.00 | 6 |
| `thanks` | 1.00 | 1.00 | 1.00 | 6 |
| `help` | 1.00 | 1.00 | 1.00 | 6 |
| `list_fields` | 1.00 | 1.00 | 1.00 | 6 |
| `career_info` | 1.00 | 0.83 | 0.91 | 6 |
| `skill_gap` | 1.00 | 1.00 | 1.00 | 6 |
| `roadmap` | 1.00 | 1.00 | 1.00 | 6 |
| `salary` | 1.00 | 1.00 | 1.00 | 6 |
| `certifications` | 1.00 | 1.00 | 1.00 | 6 |
| `higher_study` | 1.00 | 1.00 | 1.00 | 6 |
| `abroad_scope` | 1.00 | 1.00 | 1.00 | 6 |
| `freelancing` | 1.00 | 1.00 | 1.00 | 6 |
| `compare_careers` | 1.00 | 1.00 | 1.00 | 6 |
| `career_quiz` | 1.00 | 1.00 | 1.00 | 6 |
| `mock_interview` | 1.00 | 1.00 | 1.00 | 6 |

## Confusion Matrix

Rows = Actual Intent, Columns = Predicted Intent

| Actual \ Predicted | `greeting` | `goodbye` | `thanks` | `help` | `list_fields` | `career_info` | `skill_gap` | `roadmap` | `salary` | `certifications` | `higher_study` | `abroad_scope` | `freelancing` | `compare_careers` | `career_quiz` | `mock_interview` | `unknown` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `greeting` | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `goodbye` | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `thanks` | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `help` | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `list_fields` | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `career_info` | 0 | 0 | 0 | 0 | 0 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| `skill_gap` | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `roadmap` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `salary` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `certifications` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `higher_study` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 0 |
| `abroad_scope` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 | 0 |
| `freelancing` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 | 0 |
| `compare_careers` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 0 | 0 |
| `career_quiz` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 0 |
| `mock_interview` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 0 |
| `unknown` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Misclassified Held-Out Phrases

- **Phrase:** `what is the job of a physiotherapist` | **Expected:** `career_info` | **Predicted:** `unknown` (conf: 0.29, top_3: [('career_info', 0.2887), ('abroad_scope', 0.2229), ('help', 0.1065)])
