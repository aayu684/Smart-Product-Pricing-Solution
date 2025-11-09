# Filename: 10_local_validation.py
import pandas as pd
import numpy as np
import re
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from scipy.sparse import hstack

# --- 1. Define the Official SMAPE Metric ---
def smape_score(y_true, y_pred):
    """Calculates the Symmetric Mean Absolute Percentage Error (SMAPE)."""
    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    return np.mean(numerator / denominator) * 100

print("🚀 Running Local Validation for the Advanced Text Model...")

# --- 2. Load Data ---
full_train_df = pd.read_csv('dataset/train.csv', engine='python')

# --- 3. Create a Local Validation Split ---
# We split the data BEFORE any feature engineering
# 80% will be for training, 20% for our local test (validation)
train_subset_df, validation_df = train_test_split(
    full_train_df, test_size=0.2, random_state=42
)
print(f"Original data: {len(full_train_df)}, Training subset: {len(train_subset_df)}, Validation set: {len(validation_df)}")

# --- 4. Feature Engineering ---
# Apply all our advanced feature engineering steps
# IMPORTANT: We only fit encoders and vectorizers on the training SUBSET

# Outlier removal on the training subset ONLY
q_low, q_high = train_subset_df['price'].quantile([0.01, 0.99])
train_subset_df = train_subset_df[(train_subset_df['price'] > q_low) & (train_subset_df['price'] < q_high)]

# Log transform
train_subset_df['log_price'] = np.log1p(train_subset_df['price'])

# Brand extraction
def extract_brand(text):
    try:
        return re.sub(r'[^a-z0-9]', '', str(text).lower().split()[0])
    except:
        return 'unknown'

for df in [train_subset_df, validation_df]:
    df['catalog_content_str'] = df['catalog_content'].astype(str).fillna('missing')
    df['brand'] = df['catalog_content_str'].apply(extract_brand)

# Label Encode the brand feature (fit on train, transform both)
le = LabelEncoder()
train_subset_df['brand_enc'] = le.fit_transform(train_subset_df['brand'])
validation_df['brand_enc'] = le.transform(validation_df['brand'])

# Improved TF-IDF (fit on train, transform both)
vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 3), stop_words='english', min_df=3)
X_train_text = vectorizer.fit_transform(train_subset_df['catalog_content_str'])
X_val_text = vectorizer.transform(validation_df['catalog_content_str'])

# --- 5. Combine Features & Train Model ---
X_train = hstack([X_train_text, train_subset_df[['brand_enc']].values]).tocsr()
y_train = train_subset_df['log_price']

X_val = hstack([X_val_text, validation_df[['brand_enc']].values]).tocsr()

params = {'objective': 'regression_l1', 'metric': 'rmse', 'random_state': 42,
          'learning_rate': 0.05, 'n_estimators': 2000, 'num_leaves': 64,
          'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 5,
          'min_data_in_leaf': 20, 'n_jobs': -1}
model = lgb.LGBMRegressor(**params)

print("Training model on the 80% subset...")
model.fit(X_train, y_train)

# --- 6. Predict on Validation Set and Calculate Score ---
print("Predicting on the 20% validation set...")
val_log_preds = model.predict(X_val)
val_preds = np.expm1(val_log_preds)

# Get the true prices from our validation set
y_true_val = validation_df['price'].values

local_score = smape_score(y_true_val, val_preds)

print("\n" + "="*50)
print(f"🏆 Your Local Validation SMAPE Score is: {local_score:.4f}")
print("="*50)