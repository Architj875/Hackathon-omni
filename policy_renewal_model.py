# Renew Plan Machine Learning Model (Binary Classification)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

# Data Loading
train_df = pd.read_csv('train.csv')
train_df.head(10)
train_df.shape
train_df.info
train_df.describe
test_df = pd.read_csv('test.csv')
test_df.head(10)
test_df.shape
test_df.info
test_df.describe

print(f"Training data shape: {train_df.shape}")
print(f"Test data shape: {test_df.shape}")
print(f"\nTarget distribution:\n{train_df['target'].value_counts()}")

# checking which type of distribution is in the overall data(Train)
for i in train_df.select_dtypes(include=['int64','float64']):
  sns.distplot(train_df[i])
  plt.show()

# (Test)
for i in test_df.select_dtypes(include=['int64','float64']):
  sns.distplot(test_df[i])
  plt.show()
# Checking Null Values
train_df.isnull().sum()
test_df.isnull().sum()
print("Number of null values in each column:\n", train_df.isnull().sum())
print("Number of null values in each column:\n", test_df.isnull().sum())

# Data Types (train)
print('Object Datatypes')
for i in train_df.select_dtypes(include=['object']):
  print(i)

print("\n" 'Numeric Datatypes')
for j in train_df.select_dtypes(include=['int64','float64']):
  print(j)

# (test)
print('Object Datatypes')
for i in test_df.select_dtypes(include=['object']):
  print(i)

print("\n" 'Numeric Datatypes')
for j in test_df.select_dtypes(include=['int64','float64']):
  print(j)

# Data Preprocessing
# Handle missing values (for training)
train_df['Count_3-6_months_late'].fillna(train_df['Count_3-6_months_late'].median(), inplace=True)
train_df['Count_6-12_months_late'].fillna(train_df['Count_6-12_months_late'].median(), inplace=True)
train_df['Count_more_than_12_months_late'].fillna(train_df['Count_more_than_12_months_late'].median(), inplace=True)
train_df['application_underwriting_score'].fillna(train_df['application_underwriting_score'].median(), inplace=True)
# (for Testing)
test_df['Count_3-6_months_late'].fillna(test_df['Count_3-6_months_late'].median(), inplace=True)
test_df['Count_6-12_months_late'].fillna(test_df['Count_6-12_months_late'].median(), inplace=True)
test_df['Count_more_than_12_months_late'].fillna(test_df['Count_more_than_12_months_late'].median(), inplace=True)
test_df['application_underwriting_score'].fillna(test_df['application_underwriting_score'].median(), inplace=True)

#verification of null values
print("Remaining null values after all imputation steps:")
print(train_df.isnull().sum())
print(test_df.isnull().sum())

# Select the relevant columns for correlation analysis
correlation_data = train_df[['Income', 'income', 'target']]

# Calculate the correlation matrix
correlation_matrix = correlation_data.corr()
plt.figure(figsize=(8, 6)) # heatmap
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix of Income, income, and Target')
plt.show()

# Dropping unnecessary columns
# Reason: 'Income' has higher correlation with target (0.0209 vs 0.0023)
columns_to_drop = ['unique_id', 'name', 'income'] #Dropping 'income' and keeping 'Income' (I) as it is more correlated.
train_df = train_df.drop(columns=columns_to_drop, errors='ignore')
test_ids = test_df['unique_id'].copy()
test_df = test_df.drop(columns=columns_to_drop, errors='ignore')

print(f"\nDropped 'income' column. Keeping 'Income' (higher correlation with target)")
print(f"Remaining columns: {train_df.shape[1]}")

# Outlier Detection using IQR
# (for Training dataset)
numeric_columns = train_df.select_dtypes(include=['int64', 'float64']).columns
Q1 = train_df[numeric_columns].quantile(0.25)
Q3 = train_df[numeric_columns].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# Visualize outliers using boxplot
outliers = {}
for column in numeric_columns:
    outliers[column] = train_df[(train_df[column] < lower_bound[column]) | (train_df[column] > upper_bound[column])]
    plt.figure(figsize=(8, 6))
    sns.boxplot(x=train_df[column])
    plt.title(f'Boxplot of {column}')
    plt.show()

# Handling outliers (for Training)
# Method : capping outliers
df_cap_outliers = train_df.copy()
for column in numeric_columns:
    if column != 'target':  # Exclude 'target' column from outlier capping
        df_cap_outliers[column] = np.where(df_cap_outliers[column] < lower_bound[column], lower_bound[column], df_cap_outliers[column])
        df_cap_outliers[column] = np.where(df_cap_outliers[column] > upper_bound[column], upper_bound[column], df_cap_outliers[column])

# Outlier Detection using IQR (for Testing dataset)
numeric_columns = test_df.select_dtypes(include=['int64', 'float64']).columns
Q1 = test_df[numeric_columns].quantile(0.25)
Q3 = test_df[numeric_columns].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# Visualize outliers using boxplot
outliers = {}
for column in numeric_columns:
    outliers[column] = test_df[(test_df[column] < lower_bound[column]) | (test_df[column] > upper_bound[column])]
    plt.figure(figsize=(8, 6))
    sns.boxplot(x=test_df[column])
    plt.title(f'Boxplot of {column}')
    plt.show()

# Handling outliers (for Testing)
# Method : capping outliers
df_cap_outliers = test_df.copy()
for column in numeric_columns:
    if column != 'target':  # Exclude 'target' column from outlier capping
        df_cap_outliers[column] = np.where(df_cap_outliers[column] < lower_bound[column], lower_bound[column], df_cap_outliers[column])

# Separate features and target
X = train_df.drop('target', axis=1)
y = train_df['target']

# Feature Engineering
# 1. Total late payments
X['total_late_payments'] = (X['Count_3-6_months_late'] +
                             X['Count_6-12_months_late'] +
                             X['Count_more_than_12_months_late'])
test_df['total_late_payments'] = (test_df['Count_3-6_months_late'] +
                                   test_df['Count_6-12_months_late'] +
                                   test_df['Count_more_than_12_months_late'])

# 2. Premium to income ratio
X['premium_income_ratio'] = X['premium'] / (X['Income'] + 1)
test_df['premium_income_ratio'] = test_df['premium'] / (test_df['Income'] + 1)

# 3. Payment rate (premiums paid per year of age)
X['payment_rate'] = X['no_of_premiums_paid'] / (X['age'] + 1)
test_df['payment_rate'] = test_df['no_of_premiums_paid'] / (test_df['age'] + 1)

print(f"Total features: {X.shape[1]}")

# Encode categorical variables
categorical_cols = X.select_dtypes(include=['object']).columns
print(f"\nEncoding {len(categorical_cols)} categorical columns")

label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    if col in test_df.columns:
        test_df[col] = le.transform(test_df[col].astype(str))
    label_encoders[col] = le

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
test_scaled = scaler.transform(test_df)

# Split data
X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training set: {X_train.shape}")
print(f"Validation set: {X_val.shape}")

# SMOTE to handle class imbalance (as we have a lot of 1's and few 0's)
print(f"Before SMOTE - Class 0: {sum(y_train == 0)}, Class 1: {sum(y_train == 1)}")

smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

print(f"After SMOTE - Class 0: {sum(y_train_balanced == 0)}, Class 1: {sum(y_train_balanced == 1)}")

# Train Models with Regularization
models = {
    'Logistic Regression': LogisticRegression(
        random_state=42,
        max_iter=1000,
        C=1.0,  # Regularization ki strength (inverse)
        penalty='l2'  # L2 regularization (Ridge)
    ),
    'Random Forest': RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        max_depth=15,  # Limiting tree depth to prevent overfitting
        min_samples_split=10,  # Minimum samples to split a node
        min_samples_leaf=4  # Minimum samples in leaf node
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=100,
        random_state=42,
        learning_rate=0.1,  # Shrinkage parameter
        max_depth=5,  # Limit tree depth
        min_samples_split=10,
        min_samples_leaf=4,
        subsample=0.8  # Use 80% of samples for each tree
    ),
}

results = {}

for name, model in models.items():
    print(f"\n {name}.")

    # Train on balanced data
    model.fit(X_train_balanced, y_train_balanced)

    # Cross-validation on original training data
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')

    # Predictions
    train_pred = model.predict(X_train_balanced)
    val_pred = model.predict(X_val)

    # Accuracy
    train_acc = accuracy_score(y_train_balanced, train_pred)
    val_acc = accuracy_score(y_val, val_pred)
    cv_mean = cv_scores.mean()

    # Calculate overfitting gap
    overfit_gap = train_acc - val_acc

    results[name] = {
        'model': model,
        'train_accuracy': train_acc,
        'val_accuracy': val_acc,
        'cv_score': cv_mean,
        'overfit_gap': overfit_gap
    }

    print(f"Training Accuracy: {train_acc:.4f}")
    print(f"Validation Accuracy: {val_acc:.4f}")
    print(f"Cross-Validation Score (5-fold): {cv_mean:.4f} (+/- {cv_scores.std():.4f})")
    print(f"Overfitting Gap: {overfit_gap:.4f} (Train - Val)")
    print(f"\nClassification Report (Validation):")
    print(classification_report(y_val, val_pred))
    print(f"Confusion Matrix:")
    print(confusion_matrix(y_val, val_pred))

# Model Comparison
print("\n Model Comparison")
print("=" * 50)
comparison_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Train Accuracy': [results[m]['train_accuracy'] for m in results.keys()],
    'Validation Accuracy': [results[m]['val_accuracy'] for m in results.keys()],
    'CV Score (5-fold)': [results[m]['cv_score'] for m in results.keys()],
    'Overfit Gap': [results[m]['overfit_gap'] for m in results.keys()]
})
comparison_df = comparison_df.sort_values('Validation Accuracy', ascending=False)
print(comparison_df.to_string(index=False))

# Selecting best model
best_model_name = comparison_df.iloc[0]['Model']
best_model = results[best_model_name]['model']
print(f"\nBest Model: {best_model_name}")
print(f"Validation Accuracy: {results[best_model_name]['val_accuracy']:.4f}")
print(f"Cross-Validation Score: {results[best_model_name]['cv_score']:.4f}")
print(f"Overfitting Gap: {results[best_model_name]['overfit_gap']:.4f}")
# Predictions on test set
test_predictions = best_model.predict(test_scaled)

print(f"Predictions made: {len(test_predictions)}")
print(f"Predicted renewals (1): {sum(test_predictions)}")
print(f"Predicted non-renewals (0): {len(test_predictions) - sum(test_predictions)}")

# Create submission file
submission = pd.DataFrame({
    'unique_id': test_ids,
    'target': test_predictions
})

submission.to_csv('submission.csv', index=False)
print("Submission file saved as 'submission.csv'")
print(f"\nFirst 10 predictions:")
print(submission.head(10))

print("\n" + "=" * 50)
print("SUMMARY")
print("=" * 50)
print(f"Best Model: {best_model_name}")
print(f"Validation Accuracy: {results[best_model_name]['val_accuracy']:.4f}")
print(f"Cross-Validation Score: {results[best_model_name]['cv_score']:.4f}")
print(f"Overfitting Gap: {results[best_model_name]['overfit_gap']:.4f}")