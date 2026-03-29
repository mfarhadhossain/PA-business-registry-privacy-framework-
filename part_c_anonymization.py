"""
Part C: Anonymization Implementation & Adversarial Evaluation
IST 597 - Assignment 1
PA Registered Business Names dataset (synthetic, 300 records, 26 columns)
"""

import pandas as pd
import numpy as np

df = pd.read_excel("../Dataset.xlsx", sheet_name="PA_Registered_Business_Names")
print(f"Loaded dataset: {df.shape[0]} records, {df.shape[1]} columns\n")


# Column classification

# Direct identifiers: name or directly identify the owner
direct_ids = [
    "Owner_Full_Name",
    "Owner_SSN_Masked",
    "Owner_Phone",
    "Owner_Email",
    "EIN",
]

# Quasi-identifiers: not identifying alone, but identifying in combination
quasi_ids = [
    "Owner_Date_of_Birth",
    "ZIP_Code",
    "County",
    "Number_of_Employees",
    "Annual_Revenue_USD",
]

sensitive_cols = ["Tax_Lien_Flag"]

business_fields = [col for col in df.columns
                   if col not in direct_ids + quasi_ids + sensitive_cols]

print("=== Column Classification ===")
print(f"Direct identifiers ({len(direct_ids)}):  {direct_ids}")
print(f"Quasi-identifiers ({len(quasi_ids)}):    {quasi_ids}")
print(f"Sensitive attributes ({len(sensitive_cols)}): {sensitive_cols}")
print(f"Business fields kept ({len(business_fields)}): {business_fields}\n")


# Pre-anonymization re-identification risk
# Using exact DOB + ZIP as the strongest pair of identifying fields
raw_qi_groups = df.groupby(["Owner_Date_of_Birth", "ZIP_Code"]).size()
pre_unique = (raw_qi_groups == 1).sum()
pre_risk = pre_unique / len(df)

print("=== Pre-Anonymization Re-identification Risk ===")
print(f"QIs used: Owner_Date_of_Birth + ZIP_Code")
print(f"Total records: {len(df)}")
print(f"Equivalence classes: {len(raw_qi_groups)}")
print(f"Singleton records (k=1): {pre_unique}")
print(f"Re-identification risk: {pre_risk:.1%}\n")


# Generalization functions

def generalize_dob(dob_str):
    year = pd.to_datetime(dob_str).year
    return str((year // 10) * 10) + "s"


def generalize_zip(zip_code):
    return str(int(zip_code))[:3] + "**"


def generalize_employees(n):
    if n <= 10:
        return "1-10"
    elif n <= 50:
        return "11-50"
    elif n <= 200:
        return "51-200"
    else:
        return "201+"


def generalize_revenue(r):
    if r < 100_000:
        return "<$100K"
    elif r < 500_000:
        return "$100K-$500K"
    elif r < 2_000_000:
        return "$500K-$2M"
    elif r < 10_000_000:
        return "$2M-$10M"
    else:
        return "$10M+"


# Build generalized dataset (direct identifiers removed, QIs generalized)
gen = df.drop(columns=direct_ids).copy()

gen["Owner_DOB_Decade"] = df["Owner_Date_of_Birth"].apply(generalize_dob)
gen["ZIP_Prefix"]       = df["ZIP_Code"].apply(generalize_zip)
gen["Employee_Bracket"] = df["Number_of_Employees"].apply(generalize_employees)
gen["Revenue_Bracket"]  = df["Annual_Revenue_USD"].apply(generalize_revenue)

# Drop original QI columns now that generalized versions exist
# County is kept as-is since it is already a coarse location field
gen = gen.drop(columns=["Owner_Date_of_Birth", "ZIP_Code",
                        "Number_of_Employees", "Annual_Revenue_USD"])

print(f"Generalized dataset: {gen.shape[0]} records, {gen.shape[1]} columns")
print(f"Columns removed (direct IDs): {direct_ids}")
print(f"Columns generalized: Owner_DOB_Decade, ZIP_Prefix, Employee_Bracket, Revenue_Bracket\n")


# K-anonymity check
# All five generalized QI fields are in the released file, so k-anonymity
# needs to be evaluated across all of them, not just a subset.
qi_cols = ["County", "Owner_DOB_Decade", "ZIP_Prefix", "Employee_Bracket", "Revenue_Bracket"]

group_sizes = gen.groupby(qi_cols).size()
gen["_group_k"] = gen.groupby(qi_cols)["State_Business_ID"].transform("count")

print("=== K-Anonymity Check (all 5 generalized QIs) ===")
print(f"QIs: {qi_cols}")
print(f"Number of equivalence classes: {len(group_sizes)}")
print(f"Min group size (k): {group_sizes.min()}")
print(f"Max group size: {group_sizes.max()}")
print(f"Group size distribution: {dict(pd.Series(group_sizes.values).value_counts().sort_index())}")

for k_target in [2, 3, 5]:
    keep_n = (gen["_group_k"] >= k_target).sum()
    supp_n = (gen["_group_k"] < k_target).sum()
    print(f"  k>={k_target}: retain {keep_n} records ({keep_n/len(gen):.0%}), "
          f"suppress {supp_n} ({supp_n/len(gen):.0%})")

print()


# Apply suppression
# k=5 would require suppressing every record; k=3 is the highest usable threshold
k_threshold = 3

k_anon_dataset = gen[gen["_group_k"] >= k_threshold].drop(columns=["_group_k"]).copy()
suppressed     = gen[gen["_group_k"] <  k_threshold].drop(columns=["_group_k"]).copy()

print(f"=== K={k_threshold} Anonymous Dataset (all 5 QIs) ===")
print(f"Note: k=5 across all 5 QIs requires 100% suppression (every record is unique).")
print(f"      k=3 is the highest threshold that retains any records.")
print(f"Records retained:  {len(k_anon_dataset)} ({len(k_anon_dataset)/len(df):.0%})")
print(f"Records suppressed: {len(suppressed)} ({len(suppressed)/len(df):.0%})")
if len(k_anon_dataset) > 0:
    print(f"All remaining groups satisfy k>={k_threshold}: "
          f"{(k_anon_dataset.groupby(qi_cols).size() >= k_threshold).all()}")
print()


# L-diversity check (sensitive attribute: Tax_Lien_Flag, l=2)
l_dist = gen.groupby(qi_cols)["Tax_Lien_Flag"].nunique()
l2_pass = (l_dist >= 2).sum()
l2_fail = (l_dist < 2).sum()

if len(k_anon_dataset) > 0:
    l_kanon = k_anon_dataset.groupby(qi_cols)["Tax_Lien_Flag"].nunique()
    l2_kanon_pass = (l_kanon >= 2).sum()
else:
    l2_kanon_pass = 0

print("=== L-Diversity Check (l=2, sensitive=Tax_Lien_Flag) ===")
print(f"Tax_Lien_Flag=Yes records: {(df['Tax_Lien_Flag'] == 'Yes').sum()} / {len(df)}")
print(f"All groups (all 5 QIs): {l2_pass} pass l=2, {l2_fail} fail l=2")
print(f"Of k>={k_threshold} groups: {l2_kanon_pass} of {max(len(k_anon_dataset.groupby(qi_cols)), 1)} pass l=2")
print(f"Note: Groups without any Tax_Lien=Yes record cannot satisfy l=2.\n"
      f"      With only {(df['Tax_Lien_Flag']=='Yes').sum()} positive records across "
      f"{len(group_sizes)} groups, full l=2 coverage is not achievable.\n")


# Information loss (generalization ratio)
def gen_ratio(orig_series, gen_series):
    n_before = orig_series.nunique()
    n_after  = gen_series.nunique()
    ratio    = 1.0 - (n_after / n_before)
    return n_before, n_after, ratio


print("=== Information Loss (Generalization Ratio) ===")
print(f"{'Field':<28} {'Unique before':>14} {'Unique after':>13} {'Info loss':>10}")
print("-" * 67)

pairs = [
    ("Owner_Date_of_Birth", "Owner_DOB_Decade"),
    ("ZIP_Code",            "ZIP_Prefix"),
    ("Number_of_Employees", "Employee_Bracket"),
    ("Annual_Revenue_USD",  "Revenue_Bracket"),
]
loss_values = []
for orig_col, gen_col in pairs:
    nb, na, ratio = gen_ratio(df[orig_col], gen[gen_col])
    loss_values.append(ratio)
    print(f"{orig_col:<28} {nb:>14} {na:>13} {ratio:>9.1%}")

print("-" * 67)
print(f"{'Mean across QI fields':<28} {'':>14} {'':>13} {np.mean(loss_values):>9.1%}")
print(f"\nDirect identifiers fully suppressed: {len(direct_ids)} columns removed\n")


# Adversarial re-identification attack simulation
# Scenario: attacker downloads the generalized file and cross-references
# it against PA voter registration records (county + birth decade).

print("=== Adversarial Re-identification Attack ===")
print("Attack scenario: voter registration file provides county + birth decade.\n")

raw_groups = df.groupby(["Owner_Date_of_Birth", "ZIP_Code"]).size()
pre_attackable = (raw_groups == 1).sum()
print(f"[Pre-anonymization] Using raw DOB + ZIP:")
print(f"  Singleton records (immediately re-identifiable): {pre_attackable}/300 = {pre_attackable/300:.1%}")

voter_qi = ["County", "Owner_DOB_Decade"]
voter_groups = gen.groupby(voter_qi).size()
post_attackable = (voter_groups == 1).sum()

gen_groups = gen.groupby(qi_cols).size()
full_qi_singletons = (gen_groups == 1).sum()

print(f"\n[After generalization only] Voter registration attack (County + DOB decade):")
print(f"  Equivalence classes: {len(voter_groups)}")
print(f"  Singleton groups (k=1): {post_attackable} → {post_attackable}/300 = {post_attackable/300:.1%}")
print(f"\n[Full 5-QI re-identification risk in released dataset]:")
print(f"  Equivalence classes: {len(gen_groups)}")
print(f"  Singleton records: {full_qi_singletons} → {full_qi_singletons}/300 = {full_qi_singletons/300:.1%}")

retained = len(k_anon_dataset)
print(f"\n[After k={k_threshold} suppression (all 5 QIs)]")
print(f"  Records retained: {retained} ({retained/300:.1%})")
print(f"  Records suppressed: {len(suppressed)} ({len(suppressed)/300:.1%})")
print(f"  Note: k=5 across all 5 QIs requires suppressing every record (0 retained).")
print(f"        k=3 is the best achievable threshold with a non-empty released set.\n")

print("Risk reduction summary:")
print(f"  Raw data (exact DOB+ZIP):                   {pre_attackable/300:.1%} re-identifiable")
print(f"  Voter attack (decade+county, 2 QIs):        {post_attackable/300:.1%} re-identifiable")
print(f"  Full 5-QI risk in released dataset:         {full_qi_singletons/300:.1%} singleton records")
print(f"  After k=3 suppression (all 5 QIs):         {len(k_anon_dataset)} records retained ({len(k_anon_dataset)/300:.1%})")


# Save output files
gen_full = gen.drop(columns=["_group_k"], errors="ignore")
gen_full.to_csv("output_generalized.csv", index=False)
k_anon_dataset.to_csv("output_k3_anonymous.csv", index=False)

print(f"\nSaved: output_generalized.csv, output_k3_anonymous.csv")
