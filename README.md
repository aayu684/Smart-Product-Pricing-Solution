# Smart Product Pricing Solution

---

## 1. Project Overview

This repository presents our end-to-end machine learning solution for the Amazon ML Challenge 2025. The objective is to predict the optimal price of products based on multimodal data consisting of textual product descriptions and corresponding product images.

Our approach was structured in three phases:
- **Phase 1:** Establish a strong text-only baseline to capture linguistic pricing patterns.
- **Phase 2:** Integrate image embeddings to build a multimodal learning framework.
- **Phase 3:** Ensemble the best-performing models to minimize the error metric and improve generalization.


---

## 2. Problem Analysis

The challenge required modeling product price, with the dataset presenting several complexities: a right-skewed target distribution, multimodal inputs (text and images), and infrastructure constraints that influenced our pipeline design.

The evaluation metric is **Symmetric Mean Absolute Percentage Error (SMAPE)**, which penalizes relative errors symmetrically and is well-suited for pricing tasks with wide value ranges.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.latex?\color{white}\Large&space;\text{SMAPE}&space;=&space;\frac{100\%}{N}&space;\sum_{i=1}^N&space;\frac{|y_i&space;-&space;\hat{y}_i|}{(\frac{|y_i|&space;&plus;&space;|\hat{y}_i|}{2})}">
  <source media="(prefers-color-scheme: light)" srcset="https://latex.codecogs.com/svg.latex?\color{black}\Large&space;\text{SMAPE}&space;=&space;\frac{100\%}{N}&space;\sum_{i=1}^N&space;\frac{|y_i&space;-&space;\hat{y}_i|}{(\frac{|y_i|&space;&plus;&space;|\hat{y}_i|}{2})}">
  <img alt="SMAPE Formula" src="https://latex.codecogs.com/svg.latex?\color{black}\Large&space;\text{SMAPE}&space;=&space;\frac{100\%}{N}&space;\sum_{i=1}^N&space;\frac{|y_i&space;-&space;\hat{y}_i|}{(\frac{|y_i|&space;&plus;&space;|\hat{y}_i|}{2})}">
</picture>

To stabilize model training and align with the SMAPE objective, a **log1p-expm1 transformation** was applied to the target variable:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.latex?\color{white}\Large&space;y_{\text{train}}&space;=&space;\log(1&space;&plus;&space;y)&space;\quad\text{and}\quad\hat{y}_{\text{final}}&space;=&space;\exp(\hat{y}_{\text{pred}})&space;-&space;1">
  <source media="(prefers-color-scheme: light)" srcset="https://latex.codecogs.com/svg.latex?\color{black}\Large&space;y_{\text{train}}&space;=&space;\log(1&space;&plus;&space;y)&space;\quad\text{and}\quad\hat{y}_{\text{final}}&space;=&space;\exp(\hat{y}_{\text{pred}})&space;-&space;1">
  <img alt="Log Transform Formula" src="https://latex.codecogs.com/svg.latex?\color{black}\Large&space;y_{\text{train}}&space;=&space;\log(1&space;&plus;&space;y)&space;\quad\text{and}\quad\hat{y}_{\text{final}}&space;=&space;\exp(\hat{y}_{\text{pred}})&space;-&space;1">
</picture>

---

## 3. Solution Strategy

Our solution followed an iterative development process:
1.  **Text-Only Baseline:** We performed structured feature engineering on product descriptions (e.g., extracting Item Pack Quantity) and used TF-IDF vectorization to represent the text for a gradient boosting model.
2.  **Multimodal Learning:** We extracted image embeddings using a pre-trained CNN (`EfficientNet-B0`) and concatenated them with the textual features to create a unified multimodal representation.
3.  **Model Ensembling:** We combined the predictions from our best text-only and multimodal models using a weighted average, which reduced prediction variance and improved the final SMAPE score.

Due to local compute limitations, all intensive workloads were migrated to cloud platforms (Google Colab and Kaggle), where we implemented I/O optimizations like local disk caching and resumable scripts to manage resource constraints.

---

## 4. Model Architecture

Our final, best-performing model is a weighted ensemble of two distinct pipelines.

### 4.1 Text-Only Model
-   **Feature Engineering:** IPQ extraction via regex; brand name prepended to text to boost signal.
-   **Vectorization:** TF-IDF with 5,000 features and a (1, 2) n-gram range.
-   **Model:** A tuned LightGBM regressor (`n_estimators=1000`, `learning_rate=0.05`).

### 4.2 Multimodal Model
-   **Image Features:** 1280-dimensional embeddings from a pre-trained `EfficientNet-B0`.
-   **Text Features:** The same TF-IDF pipeline as the text-only model.
-   **Model:** A LightGBM regressor trained on the concatenated text and image features.

### 4.3 Ensemble Model
The final prediction is a weighted average, balancing the complementary strengths of the two models.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://latex.codecogs.com/svg.latex?\color{white}\Large&space;\hat{y}_{\text{final}}&space;=&space;0.6&space;\times&space;\hat{y}_{\text{multimodal}}&space;&plus;&space;0.4&space;\times&space;\hat{y}_{\text{text}}">
  <source media="(prefers-color-scheme: light)" srcset="https://latex.codecogs.com/svg.latex?\color{black}\Large&space;\hat{y}_{\text{final}}&space;=&space;0.6&space;\times&space;\hat{y}_{\text{multimodal}}&space;&plus;&space;0.4&space;\times&space;\hat{y}_{\text{text}}">
  <img alt="Ensemble Formula" src="https://latex.codecogs.com/svg.latex?\color{black}\Large&space;\hat{y}_{\text{final}}&space;=&space;0.6&space;\times&space;\hat{y}_{\text{multimodal}}&space;&plus;&space;0.4&space;\times&space;\hat{y}_{\text{text}}">
</picture>

---

## 5. Experimental Results

| Model ID  | Description                               | SMAPE Score          | Observation                                  |
| :-------- | :---------------------------------------- | :------------------- | :------------------------------------------- |
| 1         | IPQ Baseline                              | 72.290               | Simple numeric features are insufficient.    |
| 2         | TF-IDF (Default) + IPQ                    | 55.460               | Text is the most impactful feature source. |
| 3         | TF-IDF (Tuned) + IPQ                      | 52.552               | Hyperparameter tuning provides significant gains.|
| 5         | Brand-Weighted TF-IDF                     | 52.520               | Brand emphasis adds marginal gains.          |
| 6         | Multimodal (TF-IDF + `EfficientNet-B0`)   | 52.011               | Image embeddings provide a solid improvement.  |
| **7** | **Ensemble (Text + Multimodal)** | **51.625** | **(Best Score)** Ensemble yields the best performance. |
| 8         | Multimodal (TF-IDF + `EfficientNet-B4`)   | 55.549               | A larger image model overfitted the data.    |
| 10        | Multimodal (SBERT + `EfficientNet-B0`)    | 57.224               | Transformer embeddings were not effective here.|

---

## 6. Key Learnings

1.  Textual information is the strongest predictor of price in this dataset.
2.  Image embeddings provide a valuable, incremental improvement when combined with strong text features.
3.  Model complexity must be carefully managed, as larger architectures (`EfficientNet-B4`, SBERT) did not generalize well and performed worse.
4.  Ensembling is a powerful technique for variance reduction and was key to achieving our best score.
5.  Optimized data pipelines are crucial for overcoming hardware and I/O constraints in cloud environments.

---

## 7. Technology Stack

-   **Languages & Libraries:** Python, PyTorch, scikit-learn, LightGBM, Pandas
-   **Feature Extraction:** TF-IDF, `EfficientNet-B0`
-   **Platforms:** Kaggle Notebooks, Google Colab
-   **Version Control:** Git, GitHub

---

## 8. Future Work

-   Fine-tuning domain-specific language and vision models on the dataset.
-   Exploring more advanced ensembling techniques such as stacking.
-   Implementing a more robust brand and attribute extraction pipeline from the text.