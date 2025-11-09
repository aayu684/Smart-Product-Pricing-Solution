# Filename: 03_tuned_model.py
import pandas as pd
import numpy as np
import re
import lightgbm as lgb
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack

if __name__ == '__main__':
    start_time = time.time()

    # Steps 1-4 are identical to the previous script
    print("Loading data and engineering features...")
    train_df = pd.read_csv('dataset/train.csv', engine='python')
    test_df = pd.read_csv('dataset/test.csv', engine='python')
    train_df['log_price'] = np.log1p(train_df['price'])

    def extract_ipq(text):
        text = str(text).lower()
        match = re.search(r'pack of (\d+)|(\d+)\s*pack|(\d+)\s*count|ipq:\s*(\d+)', text)
        if match:
            for group in match.groups():
                if group: return int(group)
        return 1

    for df in [train_df, test_df]:
        df['catalog_content'] = df['catalog_content'].astype(str).fillna('missing')
        df['ipq'] = df['catalog_content'].apply(extract_ipq)

    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))
    X_train_text = vectorizer.fit_transform(train_df['catalog_content'])
    X_test_text = vectorizer.transform(test_df['catalog_content'])

    # --- Combine Features ---
    X_train_combined = hstack([X_train_text, train_df[['ipq']].values]).tocsr()
    X_test_combined = hstack([X_test_text, test_df[['ipq']].values]).tocsr()
    y_train = train_df['log_price']

    # --- Train TUNED Model ---
    print("Training TUNED LightGBM model...")

    # Using more optimized hyperparameters
    model = lgb.LGBMRegressor(
        random_state=42,
        n_estimators=1000,      # More trees
        learning_rate=0.05,     # Smaller learning rate for more robust learning
        num_leaves=31,          # A standard good value
        n_jobs=-1,              # Use all available CPU cores
        colsample_bytree=0.8,   # Use a subset of features for each tree
        subsample=0.8           # Use a subset of data for each tree
    )

    model.fit(X_train_combined, y_train)
    print("Tuned model training complete.")

    # --- Predict and Create Submission File ---
    print("Generating predictions...")
    log_predictions = model.predict(X_test_combined)
    predictions = np.expm1(log_predictions)
    predictions[predictions < 0] = 0

    submission_df = pd.DataFrame({'sample_id': test_df['sample_id'], 'price': predictions})
    output_path = 'output/test_out_tuned_model.csv'
    submission_df.to_csv(output_path, index=False)
    print(f"Submission file for tuned model created at: {output_path}")

    end_time = time.time()
    print(f"\n✅ All steps completed in {end_time - start_time:.2f} seconds.")