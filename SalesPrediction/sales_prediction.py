import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection  import train_test_split, cross_val_score
from sklearn.preprocessing    import StandardScaler
from sklearn.linear_model     import LinearRegression
from sklearn.tree             import DecisionTreeRegressor
from sklearn.ensemble         import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics          import mean_absolute_error, mean_squared_error, r2_score

DATASET_PATH = "dataset/Advertising.csv"
OUTPUT_DIR = "output"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Starting Sales Prediction Analysis...")

df = pd.read_csv(DATASET_PATH)

# Strip extra spaces from column names
df.columns = df.columns.str.strip()

# Drop unnamed index column if present
if 'Unnamed: 0' in df.columns:
    df.drop('Unnamed: 0', axis=1, inplace=True)

print(f"Dataset Loaded: {df.shape[0]} rows, {df.shape[1]} columns")

print("\nGenerating visualizations...")

# 1. Budget vs Sales Scatter
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Advertising Budget vs Sales — All Channels',
             fontsize=14, fontweight='bold')

channels = ['TV', 'Radio', 'Newspaper']
colors   = ['#185FA5', '#4CAF50', '#FF5722']

for ax, col, color in zip(axes, channels, colors):
    ax.scatter(df[col], df['Sales'], alpha=0.5, color=color, s=30)
    # Trend line
    z = np.polyfit(df[col], df['Sales'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df[col].min(), df[col].max(), 100)
    ax.plot(x_line, p(x_line), 'r--', linewidth=2, label='Trend')
    r = df[col].corr(df['Sales'])
    ax.set_title(f'{col} Budget  (r = {r:.3f})', fontsize=11)
    ax.set_xlabel(f'{col} Budget ($K)', fontsize=10)
    ax.set_ylabel('Sales ($K)', fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'sales_budget_vs_sales.png'), dpi=150, bbox_inches='tight')
plt.close()

# 2. Sales Distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Sales Distribution', fontsize=13, fontweight='bold')

# Histogram
axes[0].hist(df['Sales'], bins=25, color='#185FA5',
             edgecolor='white', alpha=0.85)
axes[0].axvline(df['Sales'].mean(), color='red', linestyle='--',
                linewidth=2, label=f"Mean: {df['Sales'].mean():.2f}K")
axes[0].axvline(df['Sales'].median(), color='orange', linestyle='--',
                linewidth=2, label=f"Median: {df['Sales'].median():.2f}K")
axes[0].set_title('Sales Distribution')
axes[0].set_xlabel('Sales ($K)')
axes[0].set_ylabel('Count')
axes[0].legend()
axes[0].grid(axis='y', alpha=0.3)

# Box plot for all 4 columns
axes[1].boxplot([df['TV'], df['Radio'], df['Newspaper'], df['Sales']],
                labels=['TV', 'Radio', 'Newspaper', 'Sales'],
                patch_artist=True,
                boxprops=dict(facecolor='#B5D4F4', color='#185FA5'),
                medianprops=dict(color='red', linewidth=2))
axes[1].set_title('Budget & Sales — Box Plot')
axes[1].set_ylabel('Value ($K)')
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'sales_distribution.png'), dpi=150, bbox_inches='tight')
plt.close()

# 3. Pairplot
fig = plt.figure(figsize=(10, 8))
pd.plotting.scatter_matrix(df, alpha=0.4, figsize=(10, 8),
                            diagonal='hist',
                            color='#185FA5')
plt.suptitle('Pairplot — All Features', fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'sales_pairplot.png'), dpi=150, bbox_inches='tight')
plt.close()

# 4. Correlation Heatmap
fig, ax = plt.subplots(figsize=(7, 5))
corr = df.corr()
sns.heatmap(corr, annot=True, fmt='.3f', cmap='RdYlGn',
            linewidths=0.5, square=True, ax=ax,
            annot_kws={'size': 12})
ax.set_title('Correlation Heatmap\n(TV & Radio most correlated with Sales)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'sales_correlation.png'), dpi=150, bbox_inches='tight')
plt.close()

# --- Data Preprocessing ---
X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print("\nTraining models...")

models = {
    'Linear Regression' : LinearRegression(),
    'Decision Tree'     : DecisionTreeRegressor(max_depth=5, random_state=42),
    'Random Forest'     : RandomForestRegressor(n_estimators=100,
                                                 random_state=42),
    'Gradient Boosting' : GradientBoostingRegressor(n_estimators=100,
                                                     random_state=42,
                                                     learning_rate=0.1)
}

results = {}

for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    results[name] = {
        'model': model, 'predictions': y_pred,
        'MAE': mae, 'RMSE': rmse, 'R2': r2
    }
    print(f"{name:<20} | R2: {r2:.4f} | RMSE: {rmse:.3f}")

# --- Best Model Evaluation ---

best_name = max(results, key=lambda k: results[k]['R2'])
best      = results[best_name]
y_pred_b  = best['predictions']

print(f"\nBest Model: {best_name} (R2 = {best['R2']:.4f})")

# 5. Actual vs Predicted
plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred_b, alpha=0.6, color='#185FA5', s=40)
lim = [min(y_test.min(), y_pred_b.min()) - 1,
       max(y_test.max(), y_pred_b.max()) + 1]
plt.plot(lim, lim, 'r--', linewidth=2, label='Perfect Prediction')
plt.xlabel('Actual Sales ($K)', fontsize=12)
plt.ylabel('Predicted Sales ($K)', fontsize=12)
plt.title(f'Actual vs Predicted Sales\n{best_name}',
          fontsize=13, fontweight='bold')
plt.annotate(
    f'R² = {best["R2"]:.4f}\nMAE = {best["MAE"]:.3f}K',
    xy=(0.05, 0.87), xycoords='axes fraction', fontsize=11,
    bbox=dict(boxstyle='round,pad=0.4',
              facecolor='#E6F1FB', edgecolor='#185FA5')
)
plt.legend(fontsize=10)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'sales_actual_vs_predicted.png'), dpi=150, bbox_inches='tight')
plt.close()

# 6. Model Comparison
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Model Performance Comparison', fontsize=13, fontweight='bold')

names    = list(results.keys())
r2_vals  = [results[n]['R2']  for n in names]
mae_vals = [results[n]['MAE'] for n in names]
clrs     = ['#FF5722', '#4CAF50', '#185FA5', '#9C27B0']

bars = axes[0].bar(names, r2_vals, color=clrs, edgecolor='white', width=0.55)
for bar, v in zip(bars, r2_vals):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.005,
                 f'{v:.4f}', ha='center', fontsize=10, fontweight='bold')
axes[0].set_ylim(0, 1.1)
axes[0].set_ylabel('R² Score')
axes[0].set_title('R² Score (Higher = Better)')
axes[0].grid(axis='y', alpha=0.3)
axes[0].tick_params(axis='x', rotation=15)

bars2 = axes[1].bar(names, mae_vals, color=clrs, edgecolor='white', width=0.55)
for bar, v in zip(bars2, mae_vals):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.02,
                 f'{v:.3f}K', ha='center', fontsize=10, fontweight='bold')
axes[1].set_ylabel('MAE ($K)')
axes[1].set_title('MAE — Mean Absolute Error (Lower = Better)')
axes[1].grid(axis='y', alpha=0.3)
axes[1].tick_params(axis='x', rotation=15)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'sales_model_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()

# 7. Feature Importance
rf = results['Random Forest']['model']
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values()

plt.figure(figsize=(7, 4))
clrs_imp = ['#B5D4F4' if v < imp.max()*0.6 else '#185FA5' for v in imp]
imp.plot(kind='barh', color=clrs_imp, edgecolor='white')
for i, v in enumerate(imp):
    plt.text(v + 0.002, i, f'{v:.3f}', va='center', fontsize=10)
plt.title('Feature Importance — Which Budget Drives Sales Most?',
          fontsize=12, fontweight='bold')
plt.xlabel('Importance Score')
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'sales_feature_importance.png'), dpi=150, bbox_inches='tight')
plt.close()

# --- Business Insights & Prediction ---
print("\nKey Insights:")
print(f"- TV Budget shows the strongest correlation with Sales (r = {df['TV'].corr(df['Sales']):.3f})")
print(f"- Average prediction error is around ${best['MAE']:.2f}K.")

new = pd.DataFrame({'TV': [200.0], 'Radio': [30.0], 'Newspaper': [10.0]})
new_sc   = scaler.transform(new)
pred_val = best['model'].predict(new_sc)[0]

print("\nPredicting New Campaign ($200K TV, $30K Radio, $10K Newspaper):")
print(f"Predicted Sales : ${pred_val:.2f}K")
print(f"\nAnalysis complete. All visualizations have been saved to: {OUTPUT_DIR}")