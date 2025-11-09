# Filename: 05_boosted_brand_model.py
import pandas as pd
import numpy as np
import re
import lightgbm as lgb
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack

if __name__ == '__main__':
    start_time = time.time()

    print("Loading data...")
    train_df = pd.read_csv('dataset/train.csv', engine='python')
    test_df = pd.read_csv('dataset/test.csv', engine='python')
    train_df['log_price'] = np.log1p(train_df['price'])

    # --- Feature Engineering ---
    print("Engineering 'ipq' and 'brand' features...")
    def extract_ipq(text):
        text = str(text).lower()
        match = re.search(r'pack of (\d+)|(\d+)\s*pack|(\d+)\s*count|ipq:\s*(\d+)', text)
        if match:
            for group in match.groups():
                if group: return int(group)
        return 1

    def extract_brand(text):
        try:
            first_word = str(text).split()[0]
            if len(first_word) > 2 and first_word.isalpha():
                return first_word.lower()
            return 'unknown'
        except IndexError:
            return 'unknown'

    for df in [train_df, test_df]:
        df['catalog_content_str'] = df['catalog_content'].astype(str).fillna('missing')
        df['ipq'] = df['catalog_content_str'].apply(extract_ipq)
        df['brand'] = df['catalog_content_str'].apply(extract_brand)

        # ** NEW: Create an "enriched" text feature by boosting the brand **
        df['enriched_content'] = df['brand'] + ' ' + df['brand'] + ' ' + df['catalog_content_str']

    # --- TF-IDF on the ENRICHED Content ---
    print("Creating TF-IDF features from ENRICHED text...")
    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', ngram_range=(1, 2))

    # Fit on the new 'enriched_content' column
    X_train_text = vectorizer.fit_transform(train_df['enriched_content'])
    X_test_text = vectorizer.transform(test_df['enriched_content'])

    # --- Combine Features and Train TUNED Model ---
    print("Combining features and training model...")
    X_train_combined = hstack([X_train_text, train_df[['ipq']].values]).tocsr()
    X_test_combined = hstack([X_test_text, test_df[['ipq']].values]).tocsr()
    y_train = train_df['log_price']

    model = lgb.LGBMRegressor(
        random_state=42, n_estimators=1000, learning_rate=0.05,
        num_leaves=31, n_jobs=-1, colsample_bytree=0.8, subsample=0.8
    )

    model.fit(X_train_combined, y_train)

    # --- Predict and Create Submission File ---
    print("Generating predictions...")
    log_predictions = model.predict(X_test_combined)
    predictions = np.expm1(log_predictions)
    predictions[predictions < 0] = 0

    submission_df = pd.DataFrame({'sample_id': test_df['sample_id'], 'price': predictions})
    output_path = 'output/test_out_boosted_brand_model.csv'
    submission_df.to_csv(output_path, index=False)
    print(f"Final submission file for today created at: {output_path}")

    end_time = time.time()
    print(f"\n✅ All steps completed in {end_time - start_time:.2f} seconds.")