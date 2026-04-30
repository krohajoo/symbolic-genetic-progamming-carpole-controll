import numpy as np
import pandas as pd


def deg_to_rad(deg):
    return deg * np.pi / 180.0

def summarize_results(results):
    """Convert episode-level evaluation results into tabular summaries.

    Expects the result structure returned by Evaluator.run. Returns one
    DataFrame with episode-level metrics and one grouped summary DataFrame
    with success rates, mean costs, mean state excursions, and failure counts.
    """
    rows = []

    for block in results:
        theta_label = block["theta_deg"]

        for ep in block["episodes"]:
            rows.append({
                "theta_deg": theta_label,
                "success": bool(ep["success"]),
                "fail_reason": ep["fail_reason"],
                "t_settle": ep["t_settle"],
                "J_state": ep["J_state"],
                "J_u": ep["J_u"],
                "max_abs_x": ep["max_abs_x"],
                "max_abs_theta": ep["max_abs_theta"],
            })

    df = pd.DataFrame(rows)

    summary = df.groupby("theta_deg", sort=False).agg(
        N=("success", "size"),
        successes=("success", "sum"),
        success_rate=("success", "mean"),
        J_state_mean=("J_state", "mean"),
        J_u_mean=("J_u", "mean"),
        max_abs_x_mean=("max_abs_x", "mean"),
        max_abs_theta_mean=("max_abs_theta", "mean"),
    ).reset_index()

    summary["failures"] = summary["N"] - summary["successes"]
    summary["failure_rate"] = 1.0 - summary["success_rate"]

    fail_counts = (
        df.groupby(["theta_deg", "fail_reason"], sort=False)
          .size()
          .unstack(fill_value=0)
          .reset_index()
    )

    success_counts = (
        df.groupby("theta_deg", sort=False)["success"]
          .sum()
          .rename("success_true")
          .reset_index()
    )

    summary = summary.merge(success_counts, on="theta_deg", how="left")
    summary = summary.merge(fail_counts, on="theta_deg", how="left")

    base_cols = [
        "theta_deg", "N", "successes", "failures",
        "success_rate", "failure_rate",
        "J_state_mean", "J_u_mean",
        "max_abs_x_mean", "max_abs_theta_mean"
    ]

    other_cols = [c for c in summary.columns if c not in base_cols]
    summary = summary[base_cols + other_cols]

    return df, summary