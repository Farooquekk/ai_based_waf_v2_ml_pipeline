import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# load correlation matrix
df_corr = pd.read_csv("04_preprocessing/feature_correlation.csv", index_col=0)

# select key representative features for readability
key_cols = [
    "url_length", "query_length", "path_entropy", "query_entropy",
    "body_length", "body_entropy", "content_length",
    "total_sql_score", "total_xss_score", "total_cmd_score",
    "total_modern_threat_score", "user_agent_suspicious", "any_attack_indicator"
]
sub_corr = df_corr.loc[key_cols, key_cols]

plt.figure(figsize=(10, 8))
sns.heatmap(sub_corr, annot=True, fmt=".2f", cmap="coolwarm", cbar=True, linewidths=0.5)
plt.title("Key Feature Correlation Matrix", fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig("04_preprocessing/feature_correlation_heatmap.png", dpi=300)
plt.close()