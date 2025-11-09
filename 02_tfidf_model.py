import pandas as pd
import numpy as np
import re
import lightgbm as lgb
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack

if __name__ == '__main__':
    start_time = time.time()

    # --- 1. Load Data ---
    print("Step 1/6: Loading data...")
    train_df = pd.read_csv('dataset/train.csv', engine='python')
    test_df = pd.read_csv('dataset/test.csv', engine='python')
    print("Data loaded successfully.")

    # --- 2. Target Variable Transformation ---
    print("Step 2/6: Transforming target variable...")
    train_df['log_price'] = np.log1p(train_df['price'])

    # --- 3. Feature Engineering ---
    print("Step 3/6: Engineering 'ipq' feature...")
    def extract_ipq(text):
        text = str(text).lower()
        match = re.search(r'pack of (\d+)|(\d+)\s*pack|(\d+)\s*count|ipq:\s*(\d+)', text)
        if match:
            for group in match.groups():
                if group:
                    return int(group)
        return 1

    train_df['ipq'] = train_df['catalog_content'].apply(extract_ipq)
    test_df['ipq'] = test_df['catalog_content'].apply(extract_ipq)
    print("IPQ feature created.")

    # --- 4. TF-IDF Text Feature Extraction ---
    print("Step 4/6: Creating TF-IDF features from text...")

    # Ensure 'catalog_content' is string and handle missing values
    train_df['catalog_content'] = train_df['catalog_content'].astype(str).fillna('missing')
    test_df['catalog_content'] = test_df['catalog_content'].astype(str).fillna('missing')

    # Initialize the TF-IDF Vectorizer
    # We'll use the top 5000 words/phrases and consider word pairs (ngrams)
    vectorizer = TfidfVectorizer(
        max_features=5000, 
        stop_words='english', 
        ngram_range=(1, 2)
    )

    # Fit on training data and transform both train and test data
    X_train_text = vectorizer.fit_transform(train_df['catalog_content'])
    X_test_text = vectorizer.transform(test_df['catalog_content'])
    print(f"TF-IDF created with {X_train_text.shape[1]} features.")

    # --- 5. Combine Features and Train Model ---
    print("Step 5/6: Combining features and training model...")

    # Combine sparse TF-IDF features with our dense 'ipq' feature
    X_train_combined = hstack([X_train_text, train_df[['ipq']].values])
    X_test_combined = hstack([X_test_text, test_df[['ipq']].values])
    y_train = train_df['log_price']

    model = lgb.LGBMRegressor(random_state=42)
    model.fit(X_train_combined, y_train)
    print("Model training complete.")

    # --- 6. Predict and Create Submission File ---
    print("Step 6/6: Generating predictions...")
    log_predictions = model.predict(X_test_combined)
    predictions = np.expm1(log_predictions)
    predictions[predictions < 0] = 0

    submission_df = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': predictions
    })

    output_path = 'output/test_out_tfidf_model.csv'
    submission_df.to_csv(output_path, index=False)
    print(f"Submission file created at: {output_path}")
    print(submission_df.head())

    end_time = time.time()
    print(f"\n✅ All steps completed in {end_time - start_time:.2f} seconds.")