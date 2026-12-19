import pandas as pd

df = pd.read_csv("results/restoration_metrics_all.csv")
df["plan"] = df["plan"].fillna("none")
df["gain"] = df.psnr_after - df.psnr_before

print("Rows per method and class:")
print(df.groupby(["method", "true_class"]).size().unstack(fill_value=0))

rule = df[df.method == "rule"]
print("\nPlans and mean PSNR gain (rule method):")
print(rule.groupby(["true_class", "plan"])["gain"].agg(["count", "mean"]).round(3))

print("\nShare of images with no restoration (plan = none):")
share = (rule.assign(none=rule.plan == "none")
             .groupby("true_class")["none"].mean().round(2))
print(share)