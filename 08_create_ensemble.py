# Filename: 08_create_ensemble.py
import pandas as pd
import os

print("🚀 Creating the final 3-model super ensemble...")
OUTPUT_DIR = 'output/'

# --- Load the 3 best predictions ---
# Ensure these files are in your output/ folder!
df_text = pd.read_csv(os.path.join(OUTPUT_DIR, 'test_out_boosted_brand_model.csv')).sort_values('sample_id').reset_index(drop=True)
df_b0 = pd.read_csv(os.path.join(OUTPUT_DIR, 'submission.csv')).sort_values('sample_id').reset_index(drop=True)
df_b4 = pd.read_csv(os.path.join(OUTPUT_DIR, 'submission_b4.csv')).sort_values('sample_id').reset_index(drop=True)

# --- Blend the predictions ---
ensemble_price = (df_text['price'] + df_b0['price'] + df_b4['price']) / 3

df_ensemble = pd.DataFrame({'sample_id': df_b0['sample_id'], 'price': ensemble_price})
df_ensemble.to_csv(os.path.join(OUTPUT_DIR, 'super_ensemble_submission.csv'), index=False)

print("\n✅ Super ensemble submission file created successfully!")