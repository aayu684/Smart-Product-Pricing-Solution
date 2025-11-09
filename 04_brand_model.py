# Filename: 04_brand_model.py
import pandas as pd
import numpy as np
import re
import lightgbm as lgb
import time

if __name__ == '__main__':
    start_time = time.time()

    print("Step 1/5: Loading data...")
    train_df = pd.read_csv('dataset/train.csv', engine='python')
    test_df = pd.read_csv('dataset/test.csv', engine='python')

    print("Step 2/5: Transforming target variable...")
    train_df['log_price'] = np.log1p(train_df['price'])

    # --- 3. Advanced Feature Engineering ---
    print("Step 3/5: Engineering 'ipq' and 'brand' features...")

    def extract_ipq(text):
        text = str(text).lower()
        match = re.search(r'pack of (\d+)|(\d+)\s*pack|(\d+)\s*count|ipq:\s*(\d+)', text)
        if match:
            for group in match.groups():
                if group: return int(group)
        return 1

    def extract_brand(text):
        # A simple heuristic: the first word is often the brand.
        # We'll also handle very short or non-alphanumeric first words.
        try:
            first_word = str(text).split()[0]
            if len(first_word) > 2 and first_word.isalpha():
                return first_word.lower()
            return 'unknown' # Default for generic/unclear brands
        except IndexError:
            return 'unknown'

    # Apply feature engineering to both dataframes
    for df in [train_df, test_df]:
        df['catalog_content_str'] = df['catalog_content'].astype(str).fillna('missing')
        df['ipq'] = df['catalog_content_str'].apply(extract_ipq)
        df['brand'] = df['catalog_content_str'].apply(extract_brand)
        # Convert brand to a categorical type, which LightGBM handles efficiently
        df['brand'] = pd.Categorical(df['brand'])

    # --- 4. Train Model on Structured Features ---
    print("Step 4/5: Training LightGBM on IPQ and Brand features...")

    # Our features are just the two columns we created
    features = ['ipq', 'brand']
    X_train = train_df[features]
    y_train = train_df['log_price']
    X_test = test_df[features]

    model = lgb.LGBMRegressor(random_state=42, n_estimators=1000, n_jobs=-1)

    # We explicitly tell LightGBM which feature is categorical
    model.fit(X_train, y_train, categorical_feature=['brand'])
    print("Model training complete.")

    # --- 5. Predict and Create Submission File ---
    print("Step 5/5: Generating predictions...")
    log_predictions = model.predict(X_test)
    predictions = np.expm1(log_predictions)
    predictions[predictions < 0] = 0

    submission_df = pd.DataFrame({'sample_id': test_df['sample_id'], 'price': predictions})
    output_path = 'output/test_out_brand_model.csv'
    submission_df.to_csv(output_path, index=False)
    print(f"Submission file created at: {output_path}")

    end_time = time.time()
    print(f"\n✅ All steps completed in {end_time - start_time:.2f} seconds.")