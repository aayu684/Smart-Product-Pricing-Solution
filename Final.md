## 1. Executive Summary

Our solution for the **Smart Product Pricing Challenge** is a multimodal ensemble model developed through an iterative, multi-day process.

- **Day 1:** Built a strong text-only baseline using TF-IDF and LightGBM.  
- **Day 2:** Overcame cloud environment challenges to extract image features with EfficientNet-B0 and build a multimodal model.  
- **Final Solution:** A weighted ensemble of our best text-only and multimodal models.  
- **Public leaderboard (SMAPE):** **51.625**.

---

## 2. Methodology & Solution Strategy

- Task: Regression problem evaluated using **SMAPE**.  
- Target transformation: `log1p` applied to the price target.  
- Development approach: Iterative — start with text-only models, then add image features and build multimodal models.  
- Environment: Pivoted to cloud GPU (Kaggle / Colab) to handle image processing, navigate I/O bottlenecks and runtime limits.  
- Final strategy: Blend the best-performing models (ensemble) to improve robustness.

---

## 3. Best Model Architecture — 2-Model Ensemble

Our best-performing solution is a weighted ensemble of two models: a text-only model and a multimodal model.

### Text Pipeline
- `TfidfVectorizer` (max_features=5000, n-grams = 1–2)  
- `LGBMRegressor` (n_estimators=1000, learning_rate=0.05)

### Image Pipeline
- `EfficientNet-B0` used as a feature extractor to produce 1280-dimensional embeddings.

### Ensemble
- Weighted average of predictions:
  - Text-only model weight: **40%**
  - Multimodal model weight: **60%**

---

## 4. Experimental Results

The table below summarizes key experiments and leaderboard scores, showing progressive improvement.

| Model ID | Description                                 | SMAPE Score | Key Finding                                      |
|---------:|---------------------------------------------|------------:|--------------------------------------------------|
| Model 1  | IPQ-only Baseline                            | 72.290      | Baseline.                                        |
| Model 2  | TF-IDF (Default) + IPQ                       | 55.460      | Text is the most impactful feature.              |
| Model 3  | TF-IDF (Tuned)                               | 52.520      | Tuning provides significant gains.               |
| Model 6  | Multimodal (TF-IDF + EfficientNet-B0)        | 52.011      | Image features provide a solid improvement.      |
| Model 7  | Ensemble (Text-Model + Model 6)              | **51.625**  | Ensemble is the optimal strategy (Best Score).   |
| Model 8  | Multimodal (TF-IDF + EfficientNet-B4)        | 55.549      | More complex image model overfitted.             |
| Model 10 | Multimodal (SBERT + EfficientNet-B0)         | 57.224      | Advanced text embeddings were not effective.     |

---

## 5. Conclusion

- **Text features** were the most impactful.  
- **Image features** gave a solid incremental improvement.  
- A **robust ensemble** of well-tuned, simpler models outperformed more complex single models.  
- More complex architectures (e.g., larger EfficientNet or advanced embeddings) showed signs of **overfitting** on this dataset.

---

### Contents (for reviewers)
1. Executive Summary  
2. Methodology & Solution Strategy  
3. Best Model Architecture: 2-Model Ensemble  
4. Experimental Results  
5. Conclusion
