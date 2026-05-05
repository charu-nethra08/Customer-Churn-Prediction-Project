# ============================================
# COMPLETE PREDICTIVE MODELING PIPELINE
# Customer Churn Prediction Example
# ============================================

# ============================================
# 1. IMPORT ALL REQUIRED LIBRARIES
# ============================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Scikit-learn imports
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_curve, roc_auc_score, classification_report,
                             precision_recall_curve, average_precision_score)

# Set random seed for reproducibility
np.random.seed(42)

# Set plot style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================
# 2. CREATE REALISTIC SYNTHETIC DATASET
# ============================================
print("="*80)
print("STEP 1: GENERATING CUSTOMER CHURN DATASET")
print("="*80)

# Number of customers
n_customers = 5000

# Generate customer data
np.random.seed(42)

dataset = {
    # Demographics
    'customer_id': range(1, n_customers + 1),
    'age': np.random.choice(range(18, 80), n_customers),
    'gender': np.random.choice(['Male', 'Female'], n_customers, p=[0.48, 0.52]),
    'income': np.random.normal(60000, 25000, n_customers).astype(int),
    'education': np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], 
                                   n_customers, p=[0.30, 0.45, 0.15, 0.10]),
    
    # Account Information
    'tenure_months': np.random.exponential(24, n_customers).astype(int),
    'monthly_charges': np.random.uniform(20, 120, n_customers),
    'total_charges': np.random.uniform(200, 8000, n_customers),
    'contract_type': np.random.choice(['Month-to-month', 'One year', 'Two year'], 
                                       n_customers, p=[0.55, 0.25, 0.20]),
    'paperless_billing': np.random.choice(['Yes', 'No'], n_customers, p=[0.65, 0.35]),
    'payment_method': np.random.choice(['Electronic check', 'Mailed check', 
                                         'Bank transfer', 'Credit card'], 
                                       n_customers, p=[0.40, 0.20, 0.20, 0.20]),
    
    # Services Used
    'internet_service': np.random.choice(['DSL', 'Fiber optic', 'No'], 
                                         n_customers, p=[0.40, 0.45, 0.15]),
    'online_security': np.random.choice(['Yes', 'No', 'No internet service'], 
                                         n_customers, p=[0.35, 0.50, 0.15]),
    'online_backup': np.random.choice(['Yes', 'No', 'No internet service'], 
                                       n_customers, p=[0.40, 0.45, 0.15]),
    'device_protection': np.random.choice(['Yes', 'No', 'No internet service'], 
                                           n_customers, p=[0.35, 0.50, 0.15]),
    'tech_support': np.random.choice(['Yes', 'No', 'No internet service'], 
                                      n_customers, p=[0.30, 0.55, 0.15]),
    'streaming_tv': np.random.choice(['Yes', 'No', 'No internet service'], 
                                      n_customers, p=[0.45, 0.40, 0.15]),
    'streaming_movies': np.random.choice(['Yes', 'No', 'No internet service'], 
                                          n_customers, p=[0.45, 0.40, 0.15]),
    
    # Customer Behavior
    'num_complaints': np.random.poisson(0.5, n_customers),
    'avg_monthly_gb_download': np.random.exponential(50, n_customers).astype(int),
    'satisfaction_score': np.random.choice(range(1, 6), n_customers, p=[0.15, 0.15, 0.25, 0.25, 0.20]),
}

# Create DataFrame
df = pd.DataFrame(dataset)

# Calculate churn probability based on realistic patterns
def calculate_churn_probability(row):
    probability = 0.0
    
    # Contract type (strongest factor)
    if row['contract_type'] == 'Month-to-month':
        probability += 0.35
    elif row['contract_type'] == 'One year':
        probability += 0.10
    else:  # Two year
        probability += 0.02
    
    # Tenure (longer tenure = less churn)
    if row['tenure_months'] < 6:
        probability += 0.25
    elif row['tenure_months'] < 12:
        probability += 0.15
    elif row['tenure_months'] < 24:
        probability += 0.08
    else:
        probability += 0.02
    
    # Satisfaction score
    if row['satisfaction_score'] <= 2:
        probability += 0.25
    elif row['satisfaction_score'] == 3:
        probability += 0.10
    else:
        probability -= 0.05
    
    # Complaints
    if row['num_complaints'] >= 2:
        probability += 0.20
    elif row['num_complaints'] == 1:
        probability += 0.10
    
    # Monthly charges (high charges = higher churn)
    if row['monthly_charges'] > 100:
        probability += 0.10
    elif row['monthly_charges'] < 40:
        probability -= 0.05
    
    # Internet service type
    if row['internet_service'] == 'Fiber optic':
        probability += 0.10
    elif row['internet_service'] == 'No':
        probability -= 0.10
    
    # Tech support
    if row['tech_support'] == 'Yes':
        probability -= 0.15
    
    # Online security
    if row['online_security'] == 'Yes':
        probability -= 0.10
    
    # Payment method
    if row['payment_method'] == 'Electronic check':
        probability += 0.10
    
    # Ensure probability is between 0 and 1
    probability = max(0, min(1, probability + np.random.normal(0, 0.05)))
    
    return probability

# Apply churn probability calculation
df['churn_probability'] = df.apply(calculate_churn_probability, axis=1)

# Generate churn label (1 = churned, 0 = stayed)
df['churn'] = (np.random.random(n_customers) < df['churn_probability']).astype(int)

# Drop the intermediate probability column
df = df.drop('churn_probability', axis=1)

# Display dataset info
print(f"\nDataset Shape: {df.shape}")
print(f"Number of Features: {df.shape[1] - 2}")  # Excluding customer_id and churn
print(f"Target Variable (Churn Rate): {df['churn'].mean()*100:.2f}%")

print("\nFirst 5 rows of dataset:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nTarget Distribution:")
print(df['churn'].value_counts())
print(f"Stay: {df['churn'].value_counts()[0]} customers")
print(f"Churn: {df['churn'].value_counts()[1]} customers")

# ============================================
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================
print("\n" + "="*80)
print("STEP 2: EXPLORATORY DATA ANALYSIS")
print("="*80)

# Basic statistics
print("\nNumerical Features Statistics:")
print(df.describe())

# Churn rate by categorical variables
print("\nChurn Rate by Contract Type:")
print(df.groupby('contract_type')['churn'].mean().sort_values(ascending=False))

print("\nChurn Rate by Internet Service:")
print(df.groupby('internet_service')['churn'].mean().sort_values(ascending=False))

# Visualization 1: Churn Distribution
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# 1. Churn count
churn_counts = df['churn'].value_counts()
axes[0, 0].bar(['Stayed', 'Churned'], churn_counts.values, color=['green', 'red'], edgecolor='black')
axes[0, 0].set_title('Customer Churn Distribution', fontsize=12, fontweight='bold')
axes[0, 0].set_ylabel('Number of Customers')
for i, v in enumerate(churn_counts.values):
    axes[0, 0].text(i, v + 50, str(v), ha='center', fontweight='bold')

# 2. Churn by contract type
contract_churn = df.groupby('contract_type')['churn'].mean() * 100
contract_churn.plot(kind='bar', ax=axes[0, 1], color='skyblue', edgecolor='black')
axes[0, 1].set_title('Churn Rate by Contract Type', fontsize=12, fontweight='bold')
axes[0, 1].set_ylabel('Churn Rate (%)')
axes[0, 1].set_xlabel('Contract Type')
for i, v in enumerate(contract_churn):
    axes[0, 1].text(i, v + 1, f'{v:.1f}%', ha='center')

# 3. Churn by tenure
tenure_bins = pd.cut(df['tenure_months'], bins=[0, 6, 12, 24, 60, 120])
tenure_churn = df.groupby(tenure_bins)['churn'].mean() * 100
tenure_churn.plot(kind='bar', ax=axes[0, 2], color='lightcoral', edgecolor='black')
axes[0, 2].set_title('Churn Rate by Tenure', fontsize=12, fontweight='bold')
axes[0, 2].set_ylabel('Churn Rate (%)')
axes[0, 2].set_xlabel('Tenure (months)')
axes[0, 2].tick_params(axis='x', rotation=45)

# 4. Churn by satisfaction score
sat_churn = df.groupby('satisfaction_score')['churn'].mean() * 100
sat_churn.plot(kind='bar', ax=axes[1, 0], color='lightgreen', edgecolor='black')
axes[1, 0].set_title('Churn Rate by Satisfaction Score', fontsize=12, fontweight='bold')
axes[1, 0].set_ylabel('Churn Rate (%)')
axes[1, 0].set_xlabel('Satisfaction Score (1-5)')

# 5. Monthly charges distribution by churn
df[df['churn']==0]['monthly_charges'].hist(ax=axes[1, 1], alpha=0.7, label='Stayed', bins=30, color='green')
df[df['churn']==1]['monthly_charges'].hist(ax=axes[1, 1], alpha=0.7, label='Churned', bins=30, color='red')
axes[1, 1].set_title('Monthly Charges Distribution', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('Monthly Charges ($)')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].legend()

# 6. Age distribution by churn
df[df['churn']==0]['age'].hist(ax=axes[1, 2], alpha=0.7, label='Stayed', bins=30, color='green')
df[df['churn']==1]['age'].hist(ax=axes[1, 2], alpha=0.7, label='Churned', bins=30, color='red')
axes[1, 2].set_title('Age Distribution', fontsize=12, fontweight='bold')
axes[1, 2].set_xlabel('Age')
axes[1, 2].set_ylabel('Frequency')
axes[1, 2].legend()

plt.suptitle('Exploratory Data Analysis - Customer Churn Patterns', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# ============================================
# 4. DATA PREPROCESSING
# ============================================
print("\n" + "="*80)
print("STEP 3: DATA PREPROCESSING")
print("="*80)

# Remove customer_id column
df_processed = df.drop('customer_id', axis=1)

# Separate features and target
X = df_processed.drop('churn', axis=1)
y = df_processed['churn']

# Identify categorical and numerical columns
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

print(f"Categorical Features: {categorical_cols}")
print(f"Numerical Features: {numerical_cols}")

# Encode categorical variables
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le
    print(f"Encoded {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Scale numerical features
scaler = StandardScaler()
X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

print("\nData preprocessing complete!")
print(f"Final feature shape: {X.shape}")

# ============================================
# 5. TRAIN-TEST SPLIT
# ============================================
print("\n" + "="*80)
print("STEP 4: TRAIN-TEST SPLIT")
print("="*80)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set size: {X_train.shape[0]} samples")
print(f"Test set size: {X_test.shape[0]} samples")
print(f"Training churn rate: {y_train.mean()*100:.2f}%")
print(f"Test churn rate: {y_test.mean()*100:.2f}%")

# ============================================
# 6. MODEL TRAINING AND COMPARISON
# ============================================
print("\n" + "="*80)
print("STEP 5: MODEL TRAINING AND COMPARISON")
print("="*80)

# Initialize models
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=5, class_weight='balanced'),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100, class_weight='balanced'),
    'Gradient Boosting': GradientBoostingClassifier(random_state=42, n_estimators=100)
}

# Store results
results = {}
predictions = {}
probabilities = {}

for name, model in models.items():
    print(f"\n--- Training {name} ---")
    
    # Train model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    predictions[name] = y_pred
    probabilities[name] = y_pred_proba
    
    # Calculate metrics
    results[name] = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'AUC-ROC': roc_auc_score(y_test, y_pred_proba)
    }
    
    print(f"Accuracy: {results[name]['Accuracy']:.4f}")
    print(f"Precision: {results[name]['Precision']:.4f}")
    print(f"Recall: {results[name]['Recall']:.4f}")
    print(f"F1-Score: {results[name]['F1-Score']:.4f}")
    print(f"AUC-ROC: {results[name]['AUC-ROC']:.4f}")

# ============================================
# 7. RESULTS COMPARISON TABLE
# ============================================
print("\n" + "="*80)
print("STEP 6: MODEL PERFORMANCE COMPARISON")
print("="*80)

results_df = pd.DataFrame(results).T
print("\nCOMPLETE MODEL COMPARISON:")
print(results_df.round(4))

# Find best model
best_model_name = results_df['F1-Score'].idxmax()
best_f1 = results_df.loc[best_model_name, 'F1-Score']
print(f"\n🏆 Best Model based on F1-Score: {best_model_name} (F1: {best_f1:.4f})")

# ============================================
# 8. CONFUSION MATRICES VISUALIZATION
# ============================================
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.ravel()

for idx, (name, y_pred) in enumerate(predictions.items()):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                xticklabels=['Stayed', 'Churned'],
                yticklabels=['Stayed', 'Churned'],
                cbar=False)
    axes[idx].set_title(f'{name}', fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Predicted', fontsize=10)
    axes[idx].set_ylabel('Actual', fontsize=10)
    
    # Add percentage annotations
    total = np.sum(cm)
    for i in range(2):
        for j in range(2):
            pct = cm[i, j] / total * 100
            axes[idx].text(j + 0.7, i + 0.2, f'({pct:.1f}%)', 
                          ha='center', va='center', fontsize=9, color='black')

plt.suptitle('Confusion Matrices - All Models', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# ============================================
# 9. ROC CURVES COMPARISON
# ============================================
plt.figure(figsize=(10, 8))

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
for idx, (name, y_pred_proba) in enumerate(probabilities.items()):
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    auc = results[name]['AUC-ROC']
    plt.plot(fpr, tpr, color=colors[idx], lw=2, 
             label=f'{name} (AUC = {auc:.3f})')

# Diagonal line
plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier (AUC = 0.5)')

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12, fontweight='bold')
plt.ylabel('True Positive Rate (Sensitivity)', fontsize=12, fontweight='bold')
plt.title('ROC Curves - Model Performance Comparison', fontsize=14, fontweight='bold')
plt.legend(loc="lower right", fontsize=10)
plt.grid(alpha=0.3)
plt.show()

# ============================================
# 10. PRECISION-RECALL CURVES
# ============================================
plt.figure(figsize=(10, 8))

for idx, (name, y_pred_proba) in enumerate(probabilities.items()):
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    ap_score = average_precision_score(y_test, y_pred_proba)
    plt.plot(recall, precision, color=colors[idx], lw=2,
             label=f'{name} (AP = {ap_score:.3f})')

plt.xlabel('Recall', fontsize=12, fontweight='bold')
plt.ylabel('Precision', fontsize=12, fontweight='bold')
plt.title('Precision-Recall Curves', fontsize=14, fontweight='bold')
plt.legend(loc="best", fontsize=10)
plt.grid(alpha=0.3)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.show()

# ============================================
# 11. FEATURE IMPORTANCE (Random Forest & Gradient Boosting)
# ============================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Random Forest Feature Importance
rf_model = models['Random Forest']
rf_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False).head(15)

axes[0].barh(range(len(rf_importance)), rf_importance['importance'][::-1], color='teal')
axes[0].set_yticks(range(len(rf_importance)))
axes[0].set_yticklabels(rf_importance['feature'][::-1])
axes[0].set_xlabel('Feature Importance', fontsize=11)
axes[0].set_title('Random Forest - Top 15 Features', fontsize=12, fontweight='bold')
axes[0].invert_yaxis()

# Gradient Boosting Feature Importance
gb_model = models['Gradient Boosting']
gb_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': gb_model.feature_importances_
}).sort_values('importance', ascending=False).head(15)

axes[1].barh(range(len(gb_importance)), gb_importance['importance'][::-1], color='orange')
axes[1].set_yticks(range(len(gb_importance)))
axes[1].set_yticklabels(gb_importance['feature'][::-1])
axes[1].set_xlabel('Feature Importance', fontsize=11)
axes[1].set_title('Gradient Boosting - Top 15 Features', fontsize=12, fontweight='bold')
axes[1].invert_yaxis()

plt.suptitle('Feature Importance Analysis', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# ============================================
# 12. HYPERPARAMETER TUNING (Random Forest)
# ============================================
print("\n" + "="*80)
print("STEP 7: HYPERPARAMETER TUNING")
print("="*80)

print("\nTuning Random Forest Hyperparameters...")

# Parameter grid
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 15, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2']
}

# Grid search with cross-validation
rf_base = RandomForestClassifier(random_state=42, class_weight='balanced')
grid_search = GridSearchCV(
    rf_base, param_grid, cv=5, scoring='roc_auc', 
    n_jobs=-1, verbose=0
)
grid_search.fit(X_train, y_train)

print(f"\nBest Parameters: {grid_search.best_params_}")
print(f"Best Cross-Validation AUC: {grid_search.best_score_:.4f}")

# Evaluate tuned model
best_rf = grid_search.best_estimator_
y_pred_best = best_rf.predict(X_test)
y_pred_proba_best = best_rf.predict_proba(X_test)[:, 1]

print(f"\nTuned Random Forest - Test Set Performance:")
print(f"Accuracy: {accuracy_score(y_test, y_pred_best):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_best):.4f}")
print(f"Recall: {recall_score(y_test, y_pred_best):.4f}")
print(f"F1-Score: {f1_score(y_test, y_pred_best):.4f}")
print(f"AUC-ROC: {roc_auc_score(y_test, y_pred_proba_best):.4f}")

# ============================================
# 13. CROSS-VALIDATION RESULTS
# ============================================
print("\n" + "="*80)
print("STEP 8: CROSS-VALIDATION (5-FOLD)")
print("="*80)

cv_results = {}
for name, model in models.items():
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')
    cv_results[name] = {
        'Mean F1': cv_scores.mean(),
        'Std Dev': cv_scores.std()
    }
    print(f"{name:20s}: Mean F1 = {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

# ============================================
# 14. DETAILED CLASSIFICATION REPORT
# ============================================
print("\n" + "="*80)
print("STEP 9: DETAILED CLASSIFICATION REPORT")
print("="*80)

print("\nBEST MODEL (Tuned Random Forest):")
print(classification_report(y_test, y_pred_best, 
                           target_names=['Stayed', 'Churned']))

# ============================================
# 15. BUSINESS METRICS & INSIGHTS
# ============================================
print("\n" + "="*80)
print("STEP 10: BUSINESS INSIGHTS & RECOMMENDATIONS")
print("="*80)

# Calculate business metrics
tn, fp, fn, tp = confusion_matrix(y_test, y_pred_best).ravel()

# Customer Lifetime Value (CLV) assumption
avg_clv = 2000  # Average customer lifetime value in dollars

# Cost of losing a customer (churn)
churn_cost = avg_clv

# Cost of retention campaign per customer
retention_cost = 50

# Savings from correct predictions
true_positives_saved = tp * churn_cost
false_positives_cost = fp * retention_cost
net_savings = true_positives_saved - false_positives_cost

print(f"Business Impact Analysis:")
print(f"-" * 50)
print(f"Total customers in test set: {len(y_test)}")
print(f"Correctly identified churn risks: {tp}")
print(f"False alerts (wasted retention offers): {fp}")
print(f"Missed churn opportunities: {fn}")
print(f"\nFinancial Impact:")
print(f"Potential savings from retained customers: ${true_positives_saved:,.0f}")
print(f"Cost of retention campaigns (false positives): ${false_positives_cost:,.0f}")
print(f"Net savings: ${net_savings:,.0f}")

# ============================================
# 16. PREDICTION FUNCTION FOR NEW CUSTOMERS
# ============================================
print("\n" + "="*80)
print("STEP 11: PREDICTION FUNCTION")
print("="*80)

def predict_churn(new_customer_data, model=best_rf, scaler=scaler, encoders=label_encoders):
    """
    Predict churn probability for new customers
    
    Parameters:
    new_customer_data: dict or DataFrame with customer information
    model: trained model (default is tuned Random Forest)
    
    Returns:
    churn_probability: float between 0 and 1
    churn_prediction: 'Churn' or 'Stay'
    """
    
    # Convert to DataFrame if dict
    if isinstance(new_customer_data, dict):
        new_df = pd.DataFrame([new_customer_data])
    else:
        new_df = new_customer_data.copy()
    
    # Remove customer_id if present
    if 'customer_id' in new_df.columns:
        new_df = new_df.drop('customer_id', axis=1)
    
    # Encode categorical variables
    for col in categorical_cols:
        if col in new_df.columns:
            le = encoders[col]
            # Handle unknown categories
            new_df[col] = new_df[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
            new_df[col] = le.transform(new_df[col])
    
    # Scale numerical features
    new_df[numerical_cols] = scaler.transform(new_df[numerical_cols])
    
    # Make prediction
    churn_prob = model.predict_proba(new_df)[0, 1]
    churn_pred = 'Churn' if churn_prob >= 0.5 else 'Stay'
    
    return {
        'churn_probability': churn_prob,
        'churn_prediction': churn_pred,
        'risk_level': 'High' if churn_prob > 0.7 else 'Medium' if churn_prob > 0.3 else 'Low'
    }

# Test prediction function
print("\nTesting prediction function with sample customer:")

sample_customer = {
    'age': 35,
    'gender': 'Male',
    'income': 55000,
    'education': 'Bachelor',
    'tenure_months': 3,
    'monthly_charges': 85.50,
    'total_charges': 256.50,
    'contract_type': 'Month-to-month',
    'paperless_billing': 'Yes',
    'payment_method': 'Electronic check',
    'internet_service': 'Fiber optic',
    'online_security': 'No',
    'online_backup': 'No',
    'device_protection': 'No',
    'tech_support': 'No',
    'streaming_tv': 'Yes',
    'streaming_movies': 'Yes',
    'num_complaints': 1,
    'avg_monthly_gb_download': 120,
    'satisfaction_score': 2
}

prediction_result = predict_churn(sample_customer)
print(f"\nChurn Probability: {prediction_result['churn_probability']:.2%}")
print(f"Prediction: {prediction_result['churn_prediction']}")
print(f"Risk Level: {prediction_result['risk_level']}")

# ============================================
# 17. SAVE MODEL FOR FUTURE USE (Optional)
# ============================================
print("\n" + "="*80)
print("STEP 12: SAVE MODEL (OPTIONAL)")
print("="*80)

import joblib

# Uncomment to save model and preprocessors
# joblib.dump(best_rf, 'churn_prediction_model.pkl')
# joblib.dump(scaler, 'feature_scaler.pkl')
# joblib.dump(label_encoders, 'label_encoders.pkl')
# print("Model and preprocessors saved successfully!")

print("\n" + "="*80)
print("🎉 PREDICTIVE MODELING PIPELINE COMPLETE!")
print("="*80)
print("\nKey Takeaways:")
print("✓ Generated realistic customer churn dataset with 5000 records")
print("✓ Built and compared 4 different ML models")
print("✓ Visualized performance using confusion matrices and ROC curves")
print("✓ Performed hyperparameter tuning to optimize Random Forest")
print("✓ Created prediction function for new customers")
print("✓ Calculated business impact and ROI metrics")