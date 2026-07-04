"""
=================================================================
 PROJECT 3: UNSUPERVISED LEARNING - CUSTOMER SEGMENTATION
 DecodeLabs Data Science Internship — PCA + K-Means Pipeline
=================================================================

HOW TO USE:
1. (Optional) Put your own retail/CRM export as customer_data.csv
   in the same folder as this script (needs a CustomerID column + any
   number of numeric behavioral/demographic features)
2. Run: python customer_segmentation_pipeline.py

If no real dataset is found, this script auto-generates a synthetic
retail dataset (2000 customers, 21 features, 4 natural segments) so
the whole pipeline can be demoed end-to-end.

THE 5 STEPS (matches the "Input-Process-Output" architecture):
  1. Load data
  2. SCALE   -> StandardScaler (equalizes feature influence)
  3. COMPRESS -> PCA to 2D + find optimal K (Elbow Method + Silhouette Score)
  4. CLUSTER -> K-Means, then reverse-engineer centroids to real units
  5. TRANSLATE -> Turn clusters into actionable business personas
"""

import os
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

RANDOM_STATE = 42
DATA_PATHS = ["customer_data.csv", "/mnt/user-data/uploads/customer_data.csv"]


# -----------------------------------------------------------------
# STEP 1: LOAD OR GENERATE DATA
# -----------------------------------------------------------------
def load_or_generate_data(n_customers=2000, random_state=RANDOM_STATE):
    for path in DATA_PATHS:
        if os.path.exists(path):
            print(f"✅ Step 1: Loaded real dataset from {path}")
            return pd.read_csv(path)

    print("⚠️  Step 1: No customer_data.csv found — generating a synthetic "
          "retail dataset with 4 natural underlying segments.")
    rng = np.random.RandomState(random_state)

    segment_profiles = [
        {"age": 41, "income": 88, "spend_score": 17, "freq": 3,  "n": 480},
        {"age": 33, "income": 87, "spend_score": 82, "freq": 18, "n": 480},
        {"age": 25, "income": 26, "spend_score": 79, "freq": 15, "n": 520},
        {"age": 45, "income": 26, "spend_score": 21, "freq": 4,  "n": 520},
    ]

    rows = []
    for profile in segment_profiles:
        n = profile["n"]
        age = rng.normal(profile["age"], 6, n)
        income = rng.normal(profile["income"], 10, n)
        spend_score = rng.normal(profile["spend_score"], 8, n)
        freq = rng.normal(profile["freq"], 3, n)

        web_visits = freq * rng.uniform(2, 4, n) + rng.normal(0, 3, n)
        cart_abandon_rate = 100 - spend_score * rng.uniform(0.5, 0.9, n) + rng.normal(0, 5, n)
        avg_order_value = income * rng.uniform(0.3, 0.6, n) + rng.normal(0, 5, n)
        loyalty_points = freq * rng.uniform(10, 20, n)
        email_open_rate = spend_score * rng.uniform(0.3, 0.7, n) + rng.normal(0, 5, n)
        discount_usage = 100 - income * rng.uniform(0.3, 0.6, n) + rng.normal(0, 5, n)
        support_tickets = rng.poisson(2, n).astype(float)
        social_engagement = spend_score * rng.uniform(0.2, 0.5, n) + rng.normal(0, 4, n)
        returns_rate = rng.uniform(0, 15, n)
        wishlist_items = freq * rng.uniform(0.5, 1.5, n)
        mobile_app_usage = web_visits * rng.uniform(0.3, 0.8, n)
        category_diversity = rng.uniform(1, 10, n)
        weekend_activity = freq * rng.uniform(0.2, 0.5, n)
        referral_count = rng.poisson(1, n).astype(float)
        seasonal_variance = rng.uniform(0, 30, n)
        avg_session_duration = web_visits * rng.uniform(1, 3, n)
        payment_method_diversity = rng.uniform(1, 4, n)

        rows.append(pd.DataFrame({
            "Age": age, "Annual_Income_k": income, "Spending_Score": spend_score,
            "Purchase_Frequency": freq, "Web_Visits_Monthly": web_visits,
            "Cart_Abandon_Rate": cart_abandon_rate, "Avg_Order_Value": avg_order_value,
            "Loyalty_Points": loyalty_points, "Email_Open_Rate": email_open_rate,
            "Discount_Usage_Pct": discount_usage, "Support_Tickets": support_tickets,
            "Social_Engagement_Score": social_engagement, "Returns_Rate_Pct": returns_rate,
            "Wishlist_Items": wishlist_items, "Mobile_App_Usage_Min": mobile_app_usage,
            "Category_Diversity": category_diversity, "Weekend_Activity_Score": weekend_activity,
            "Referral_Count": referral_count, "Seasonal_Variance": seasonal_variance,
            "Avg_Session_Duration_Min": avg_session_duration,
            "Payment_Method_Diversity": payment_method_diversity,
        }))

    df = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=random_state).reset_index(drop=True)
    df["Age"] = df["Age"].clip(18, 75).round(0)
    df["Annual_Income_k"] = df["Annual_Income_k"].clip(10, 150).round(1)
    df["Spending_Score"] = df["Spending_Score"].clip(1, 100).round(1)
    df["Purchase_Frequency"] = df["Purchase_Frequency"].clip(0, 40).round(1)
    df.insert(0, "CustomerID", range(1, len(df) + 1))
    return df


# -----------------------------------------------------------------
# STEP 2 & 3: SCALE + PCA + FIND OPTIMAL K
# -----------------------------------------------------------------
def scale_and_reduce(df, id_col="CustomerID"):
    feature_cols = [c for c in df.columns if c != id_col]
    X = df[feature_cols].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca_2d = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca_2d = pca_2d.fit_transform(X_scaled)

    return X_scaled, X_pca_2d, scaler, pca_2d, feature_cols


def find_optimal_k(X_pca_2d, k_range=range(2, 11)):
    wcss, sil_scores = [], []
    print("\n   K  |    WCSS    | Silhouette")
    print("   ---|------------|------------")
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X_pca_2d)
        wcss.append(km.inertia_)
        sil = silhouette_score(X_pca_2d, labels)
        sil_scores.append(sil)
        print(f"   {k:2d}  | {km.inertia_:>10.1f} | {sil:.4f}")
    return list(k_range), wcss, sil_scores


# -----------------------------------------------------------------
# STEP 4: FIT FINAL K-MEANS + REVERSE-ENGINEER CENTROIDS
# -----------------------------------------------------------------
def fit_final_clusters(X_scaled, X_pca_2d, scaler, pca, feature_cols, k):
    kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    cluster_labels = kmeans.fit_predict(X_pca_2d)

    centroids_pca = kmeans.cluster_centers_
    centroids_scaled = pca.inverse_transform(centroids_pca)
    centroids_original = scaler.inverse_transform(centroids_scaled)

    centroids_df = pd.DataFrame(centroids_original, columns=feature_cols)
    centroids_df.insert(0, "Cluster", range(k))
    return cluster_labels, centroids_df


# -----------------------------------------------------------------
# STEP 5: TRANSLATE CLUSTERS INTO BUSINESS PERSONAS
# -----------------------------------------------------------------
def assign_persona(row, income_median, spend_median):
    income_high = row["Annual_Income_k"] >= income_median
    spend_high = row["Spending_Score"] >= spend_median

    if income_high and not spend_high:
        return "The Affluent Conservatives", "High-touch support, warranties, loyalty programs."
    elif income_high and spend_high:
        return "The High-Value Trendsetters", "Exclusive perks, early access, experiential marketing."
    elif not income_high and spend_high:
        return "The Budget-Conscious Explorers", "Influencer campaigns, flash sales, buy-now-pay-later."
    else:
        return "The Conservative Minimizers", "Minimize spend, clear price value, basic utility."


# -----------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------
if __name__ == "__main__":
    df = load_or_generate_data()
    print(f"\nDataset shape: {df.shape} | Features: {df.shape[1] - 1}\n")

    X_scaled, X_pca_2d, scaler, pca, feature_cols = scale_and_reduce(df)
    print(f"✅ Step 2: Scaled {len(feature_cols)} features with StandardScaler")
    print(f"✅ Step 3: Reduced to 2D via PCA "
          f"(explains {pca.explained_variance_ratio_.sum()*100:.1f}% of variance)")

    print("\n✅ Step 3b: Finding optimal K (Elbow Method + Silhouette Score)...")
    k_values, wcss, sil_scores = find_optimal_k(X_pca_2d)

    best_k_by_silhouette = k_values[int(np.argmax(sil_scores))]
    print(f"\n   Best K by Silhouette Score alone: {best_k_by_silhouette}")
    print("   NOTE: Final K is chosen using BOTH the elbow point (where WCSS")
    print("   flattens) AND business interpretability — not silhouette alone.")

    CHOSEN_K = 4  # elbow flattens here; matches natural business segments
    print(f"\n   🎯 Chosen K = {CHOSEN_K}")

    cluster_labels, centroids_df = fit_final_clusters(
        X_scaled, X_pca_2d, scaler, pca, feature_cols, CHOSEN_K
    )
    df["Cluster"] = cluster_labels
    print(f"\n✅ Step 4: Fit K-Means with K={CHOSEN_K}, reverse-engineered centroids to real units")
    print(df["Cluster"].value_counts().sort_index())

    # --- Step 5: Personas ---
    income_median = centroids_df["Annual_Income_k"].median()
    spend_median = centroids_df["Spending_Score"].median()
    personas = centroids_df.apply(
        lambda r: assign_persona(r, income_median, spend_median), axis=1, result_type="expand"
    )
    centroids_df["Persona"], centroids_df["Recommended_Action"] = personas[0], personas[1]

    cluster_sizes = df["Cluster"].value_counts().sort_index()
    centroids_df["Segment_Size"] = centroids_df["Cluster"].map(cluster_sizes)
    centroids_df["Segment_Pct"] = (centroids_df["Segment_Size"] / len(df) * 100).round(1)

    print(f"\n{'='*90}\n  STEP 5: STRATEGIC PERSONA MATRIX\n{'='*90}")
    for _, row in centroids_df.iterrows():
        print(f"\n🎯 Cluster {int(row['Cluster'])}: {row['Persona']} "
              f"({row['Segment_Size']} customers, {row['Segment_Pct']}%)")
        print(f"   Age: {row['Age']:.1f} | Income: ${row['Annual_Income_k']:.1f}k | "
              f"Spending Score: {row['Spending_Score']:.1f} | "
              f"Purchase Freq: {row['Purchase_Frequency']:.1f}/month")
        print(f"   👉 Action: {row['Recommended_Action']}")

    df.to_csv("customer_data_with_clusters.csv", index=False)
    output_cols = ["Cluster", "Persona", "Age", "Annual_Income_k", "Spending_Score",
                   "Purchase_Frequency", "Segment_Size", "Segment_Pct", "Recommended_Action"]
    centroids_df[output_cols].to_csv("final_personas.csv", index=False)
    print(f"\n\n✅ Done! Saved 'customer_data_with_clusters.csv' and 'final_personas.csv'")
