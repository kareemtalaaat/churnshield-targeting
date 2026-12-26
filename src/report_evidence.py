import json
import platform

import pandas as pd

from src.config import COST_FN, COST_FP, N_FOLDS, OUT, SEED, TEST_SIZE, VAL_SIZE
from src.data import FEATURES, GROUP, TARGET
from src.generate_data import CHURN_RULE


def write(df, train, val, test, calibration, split_check, selection):
    groups = []
    for column in [GROUP, "plan_type", "contract"]:
        for name, group in df.groupby(column):
            groups.append({"column": column, "group": name, "n": len(group),
                           "churn_rate": group[TARGET].mean()})
    pd.DataFrame(groups).to_csv(OUT / "data_groups.csv", index=False)
    proxy = df.assign(is_prepaid=df["plan_type"] == "prepaid").groupby(GROUP)["is_prepaid"]
    proxy.agg(["size", "mean"]).reset_index().to_csv(OUT / "age_proxy.csv", index=False)
    context = {
        "seed": SEED, "rows": len(df), "churn_rate": float(df[TARGET].mean()),
        "train_rows": len(train), "validation_rows": len(val), "test_rows": len(test),
        "test_fraction": TEST_SIZE, "validation_fraction": VAL_SIZE, "folds": N_FOLDS,
        "cost_fn": COST_FN, "cost_fp": COST_FP, "features": FEATURES,
        "churn_rule": CHURN_RULE, "split_check": split_check,
        "python": platform.python_version(),
        "platform": platform.system(),
        "calibration": {key: calibration[key] for key in
                        ["brier_uncalibrated", "brier_isotonic", "brier_base_rate",
                         "use_calibration", "fit_rows", "check_rows"]},
        "selection": selection,
    }
    (OUT / "report_context.json").write_text(json.dumps(context, indent=2) + "\n", encoding="utf-8")
