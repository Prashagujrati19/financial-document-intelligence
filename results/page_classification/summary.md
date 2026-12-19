Mean ± sd over seeds; the bootstrap 95% CI is for the first seed.

| Model | Params | Macro-F1 | 95% CI (seed 0) | Accuracy | Macro PR-AUC | ECE | Macro-F1, titles removed |
|---|---|---|---|---|---|---|---|
| logreg | — | 0.918 | 0.854–0.962 | 0.989 | 0.995 | 0.034 | 0.891 |
| mlp | 1.0M | 0.967 ± 0.007 | 0.917–0.993 | 0.994 | 0.999 | 0.003 | 0.912 |
| mlp_no_class_weights | 1.0M | 0.982 ± 0.015 | 0.997–0.999 | 0.996 | 1.000 | 0.006 | 0.981 |
| mlp_no_dropout | 1.0M | 0.972 ± 0.016 | 0.880–0.997 | 0.994 | 1.000 | 0.005 | 0.944 |
| mlp_vocab_2k | 0.3M | 0.977 ± 0.016 | 0.947–0.993 | 0.994 | 0.998 | 0.005 | 0.921 |
| mlp_wide_512_128 | 4.2M | 0.985 ± 0.009 | 0.939–0.999 | 0.995 | 1.000 | 0.003 | 0.966 |
| distilbert | 67.0M | 0.995 ± 0.003 | 0.996–0.999 | 0.994 | 0.994 | 0.006 | 0.644 |
| distilbert_no_oversampling | 67.0M | 0.684 ± 0.181 | 0.410–0.503 | 0.986 | 0.845 | 0.007 | 0.390 |

Per-class F1 on the test reports (first seed):

| Model | balance_sheet | profit_loss | cash_flow | notes | other |
|---|---|---|---|---|---|
| logreg | 0.889 | 0.783 | 0.941 | 0.984 | 0.994 |
| mlp | 1.000 | 0.857 | 0.970 | 0.992 | 0.997 |
| mlp_no_class_weights | 1.000 | 1.000 | 1.000 | 0.993 | 0.997 |
| mlp_no_dropout | 1.000 | 0.800 | 0.970 | 0.987 | 0.995 |
| mlp_vocab_2k | 1.000 | 1.000 | 0.889 | 0.989 | 0.997 |
| mlp_wide_512_128 | 1.000 | 0.900 | 1.000 | 0.993 | 0.998 |
| distilbert | 1.000 | 1.000 | 1.000 | 0.991 | 0.996 |
| distilbert_no_oversampling | 0.000 | 0.000 | 0.308 | 0.982 | 0.991 |

McNemar tests (exact, first seed):

| Comparison | Only first correct | Only second correct | p |
|---|---|---|---|
| logreg vs mlp | 0 | 11 | 0.000977 |
| logreg vs distilbert | 11 | 23 | 0.0576 |
| mlp vs distilbert | 11 | 12 | 1 |
