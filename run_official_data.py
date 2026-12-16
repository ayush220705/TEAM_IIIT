import os
import sys
import pandas as pd
from train_flexible import train_and_evaluate, generate_s5_submission


def main():
    team_id = sys.argv[1] if len(sys.argv) > 1 else "TEAM_IIIT"
    train_path = sys.argv[2] if len(sys.argv) > 2 else "rooftop_solar_monthly.parquet"
    test_path = sys.argv[3] if len(sys.argv) > 3 else None

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Dataset not found: {train_path}")

    print(f"=== 1. Training Hybrid Two-Stage Hurdle Model on {train_path} ===")
    train_and_evaluate(train_path, model_out="solar_quantile_model.joblib")

    if test_path and os.path.exists(test_path):
        target_test = test_path
    else:
        df = pd.read_parquet(train_path)
        null_df = df[df["tot_sol_gen_units_kwh"].isna()]
        if len(null_df) > 0:
            null_df.to_parquet("_temp_test.parquet", index=False)
            target_test = "_temp_test.parquet"
            print(f"Detected {len(null_df)} unlabeled test rows inside {train_path}.")
        else:
            target_test = train_path
            print(f"No separate test file passed; running dry-run prediction on {train_path}.")

    print(f"\n=== 2. Generating {team_id}_S5_predictions.csv ===")
    out_csv = generate_s5_submission(target_test, team_id=team_id, model_path="solar_quantile_model.joblib")

    if os.path.exists("_temp_test.parquet"):
        os.remove("_temp_test.parquet")

    # Audit generated CSV
    sub = pd.read_csv(out_csv, keep_default_na=False)
    print(f"\n=== 3. Submission Audit ({out_csv}) ===")
    print("Columns:", list(sub.columns))
    print("Row count:", len(sub))
    print("Empty dates preserved:", int((sub["pstng_date_new"] == "").sum()))
    print("Invalid/NaN predictions:", int(pd.to_numeric(sub["pred_solar_gen_kwh"], errors="coerce").isna().sum()))


if __name__ == "__main__":
    main()