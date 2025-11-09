import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
import lightgbm as lgb
import time

# --- Main Execution Block ---
if __name__ == '__main__':
    start_time = time.time()

    # --- 1. Load Data ---
    print("Step 1/6: Loading data...")
    train_df = pd.read_csv('dataset/train.csv', engine='python')
    test_df = pd.read_csv('dataset/test.csv', engine='python')
    print("Data loaded successfully.")

    # --- 2. Analyze and Transform Target Variable ---
    print("Step 2/6: Analyzing target variable 'price'...")
    train_df['log_price'] = np.log1p(train_df['price'])

    # You can uncomment the lines below to see the plot
    # sns.histplot(train_df['log_price'], bins=50, kde=True)
    # plt.title('Log-Transformed Price Distribution')
    # plt.show()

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

    # --- 4. Train Model ---
    print("Step 4/6: Training IPQ-only LightGBM model...")
    X_train = train_df[['ipq']]
    y_train = train_df['log_price']
    X_test = test_df[['ipq']]

    model = lgb.LGBMRegressor(random_state=42)
    model.fit(X_train, y_train)
    print("Model training complete.")

    # --- 5. Predict and Create Submission File ---
    print("Step 5/6: Generating predictions...")
    log_predictions = model.predict(X_test)
    predictions = np.expm1(log_predictions)
    predictions[predictions < 0] = 0

    submission_df = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': predictions
    })

    output_path = 'output/test_out_ipq_baseline.csv'
    submission_df.to_csv(output_path, index=False)
    print(f"Submission file created at: {output_path}")
    print(submission_df.head())

    # --- 6. Finish ---
    end_time = time.time()
    print(f"\n✅ All steps completed in {end_time - start_time:.2f} seconds.")