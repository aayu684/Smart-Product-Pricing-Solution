# Filename: 07_build_b4_model.py
import pandas as pd
import numpy as np
import re
import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
import os

print("🚀 Building the EfficientNet-B4 multimodal model locally...")

# --- File Paths ---
DATA_DIR = 'dataset/'
OUTPUT_DIR = 'output/'
EMBEDDINGS_FILE = os.path.join(OUTPUT_DIR, 'image_embeddings_b4.npz')

# --- 1. Load Data ---
print("Loading data and features...")
train_df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'), engine='python')
test_df = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'), engine='python')
image_embeddings = np.load(EMBEDDINGS_FILE, allow_pickle=True)
features_img = image_embeddings['features']
filenames_img = image_embeddings['filenames']
filename_to_idx = {filename: i for i, filename in enumerate(filenames_img)}

# --- 2. Feature Engineering & Alignment ---
print("Performing feature engineering...")
train_df['log_price'] = np.log1p(train_df['price'])
for df in [train_df, test_df]:
    df['catalog_content_str'] = df['catalog_content'].astype(str).fillna('missing')
    df['ipq'] = 1 # Simplified for this model

vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))
X_train_text = vectorizer.fit_transform(train_df['catalog_content_str'])
X_test_text = vectorizer.transform(test_df['catalog_content_str'])

X_train_img = np.zeros((len(train_df), features_img.shape[1]))
X_test_img = np.zeros((len(test_df), features_img.shape[1]))
for i, link in enumerate(train_df['image_link']):
    fn = os.path.basename(str(link))
    if fn in filename_to_idx: X_train_img[i] = features_img[filename_to_idx[fn]]
for i, link in enumerate(test_df['image_link']):
    fn = os.path.basename(str(link))
    if fn in filename_to_idx: X_test_img[i] = features_img[filename_to_idx[fn]]

# --- 3. Combine and Train ---
print("Training final B4 model...")
X_train_multimodal = hstack([X_train_text, train_df[['ipq']], X_train_img]).tocsr()
X_test_multimodal = hstack([X_test_text, test_df[['ipq']], X_test_img]).tocsr()
model = lgb.LGBMRegressor(random_state=42, n_estimators=1000, learning_rate=0.05, n_jobs=-1)
model.fit(X_train_multimodal, train_df['log_price'])

# --- 4. Generate Submission ---
predictions = np.expm1(model.predict(X_test_multimodal))
predictions[predictions < 0] = 0
submission_df = pd.DataFrame({'sample_id': test_df['sample_id'], 'price': predictions})
submission_df.to_csv(os.path.join(OUTPUT_DIR, 'submission_b4.csv'), index=False)
print("\n✅ B4 multimodal submission file created!")