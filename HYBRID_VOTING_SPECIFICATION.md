# 🧠 FaceAttend: Hybrid Voting Mechanism Specification

This document specifies the technical design, mathematical formulations, and algorithmic logic of the **Hybrid Voting Mechanism** implemented in FaceAttend. 

The Hybrid Voting Mechanism is an ensemble learning classifier system that combines a traditional computer vision feature recognizer (LBPH) with multiple supervised machine learning classifiers (KNN, SVC, Random Forest, Logistic Regression). By leveraging consensus rules and confidence-based overrides, it avoids the brittleness of single-model systems and minimizes false positives in attendance tracking.

---

## 🏗️ Architectural Overview

The face recognition pipeline follows a multi-stage process: detection, pre-processing, feature extraction, parallel model inference, and voting decision logic.

```mermaid
graph TD
    A[Grayscale Face Crop] --> B[Feature Extraction]
    
    subgraph Feature Extractors
        B -->|Raw Pixel Values| C[10,000-dimensional Normalized Flat Vector]
        B -->|Texture Histograms| D[LBPH Face Representation]
    end
    
    subgraph Parallel Classifiers
        C --> E[ML Classifier <br/> dynamic based on sample size]
        D --> F[OpenCV LBPH Predictor]
    end
    
    subgraph Decision Engine (predict_face)
        E -->|Identity & Confidence| G{Consensus & Fallback Logic}
        F -->|Identity & Distance/Error| G
        G -->|Match Found| H[Mark Verified Attendance]
        G -->|No Match / Unknown| I{API-Level Multi-Model Voting}
    end

    subgraph API-Level Ensemble (best_model_match)
        I -->|Re-evaluate crop| J[KNN Classifier]
        I -->|Re-evaluate crop| K[SVC Classifier]
        I -->|Re-evaluate crop| L[Random Forest Classifier]
        I -->|Re-evaluate crop| M[Logistic Regression]
        J & K & L & M -->|Argmax Confidence| N[Ensemble Choice / 'ml_best']
        N -->|Verify Match| H
    end
```

---

## 🎨 Feature Pre-processing & Extraction

Before classification, face crops from the detection stage (YuNet or Haar Cascades) are normalized:

1. **Dimensionality Reduction & Standardization**: 
   The image is converted to grayscale and resized to a fixed resolution of $100 \times 100$ pixels.
   
2. **Value Normalization**:
   The 8-bit pixel values ($[0, 255]$) are scaled to floating-point values in the range $[0.0, 1.0]$:
   $$\mathbf{x}_{\text{norm}} = \frac{\mathbf{x}_{\text{raw}}}{255.0}$$

3. **Flattening**:
   The $100 \times 100$ matrix is flattened into a 1D vector of length $10,000$, representing the raw pixel intensity features used by the `scikit-learn` machine learning classifiers.

4. **LBPH Local Texture Computation**:
   The Local Binary Patterns Histograms (LBPH) algorithm uses the grayscale face crop directly. It labels the pixels of an image by thresholding the neighborhood of each pixel and considers the result as a binary number, forming a local spatial-texture descriptor.

---

## ⚙️ Dynamic Classifier Selection

To ensure optimal performance as the size of the student sample dataset grows, the backend dynamically trains a specific ML classifier alongside LBPH. The model type is selected based on the total number of registered training samples ($N$):

| Sample Threshold ($N$) | Selected ML Classifier | Rationale / Parameters |
|:---|:---|:---|
| **$N < 15$** | **K-Nearest Neighbors (KNN)** | Good for extremely sparse datasets. $K = \min(3, N)$. |
| **$15 \le N < 40$** | **Support Vector Classifier (SVC)** | Draws linear decision hyperplanes. Parameters: `kernel='linear'`, `probability=True`, `random_state=42`. |
| **$40 \le N < 80$** | **Logistic Regression** | Computes efficient multi-class probability scores. Parameters: `max_iter=500`, `random_state=42`. |
| **$N \ge 80$** | **Random Forest Classifier** | Mitigates overfitting on large datasets. Parameters: `n_estimators=100`, `random_state=42`. |

---

## 🧠 Decision Engine Logic (`predict_face`)

The decision engine accepts the face crop and runs both the **LBPH Predictor** and the selected **ML Classifier** in parallel. It reconciles their predictions using the following rules:

### 1. Confidence Metrics and Normalization

* **LBPH Distance ($D_{\text{lbph}}$)**:
  LBPH outputs a distance/error score. A lower distance indicates a tighter match. The system accepts matches below a user-defined threshold, called `tolerance` ($T$):
  $$\text{Match}_{\text{lbph}} \iff D_{\text{lbph}} \le T$$

* **ML Confidence ($C_{\text{ml}}$)**:
  The machine learning classifiers return probability predictions. For models predicting raw decision scores (like linear SVMs), the scores are normalized to a probability-like confidence scale ($[0.0, 1.0]$) using a customized sigmoid/softmax-like function:
  $$S(z) = \frac{1}{1 + e^{-z}}$$

---

### 2. Core Decision Tree

The final predicted identity is computed according to this prioritized logical sequence:

```mermaid
flowchart TD
    Start([Receive Face Image]) --> CheckLBPH{LBPH match valid?<br/>name != 'Unknown' AND distance <= tolerance}
    
    %% LBPH matched path
    CheckLBPH -- Yes --> CompML{Does ML Classifier agree?<br/>ml_name == lbph_name}
    CompML -- Yes --> MLConfGood{ML Confidence high?<br/>conf >= 0.70}
    MLConfGood -- Yes --> ReturnLBPH[Return LBPH Name]
    MLConfGood -- No --> CheckMLUnsure{ML Confidence low?<br/>conf < 0.30 OR ml_name == 'Unknown'}
    CheckMLUnsure -- Yes --> ReturnLBPH
    CheckMLUnsure -- No --> CheckMLOverride
    
    CompML -- No --> CheckMLUnsure
    
    %% LBPH failed or disagreed path
    CheckLBPH -- No --> CheckMLOverride{Is ML Classifier highly confident?<br/>ml_name != 'Unknown' AND conf >= 0.80}
    CheckMLOverride -- Yes --> ReturnML[Return ML Name]
    CheckMLOverride -- No --> ReturnUnknown[Return 'Unknown']
```

#### Rule A: LBPH Consensus Match (Agreement)
If LBPH finds a match within the tolerance ($D_{\text{lbph}} \le T$) and:
1. The ML Classifier predicts the **same identity** with high confidence ($C_{\text{ml}} \ge 0.70$), **or**
2. The ML Classifier is **highly uncertain** about its own prediction ($C_{\text{ml}} < 0.30$ or predicts `Unknown`), 
* **Outcome**: The system returns the LBPH match name.

#### Rule B: Machine Learning Override
If LBPH fails to match (e.g., $D_{\text{lbph}} > T$) or the consensus rules above fail, but:
1. The ML Classifier predicts an identity with strong confidence ($C_{\text{ml}} \ge 0.80$),
* **Outcome**: The ML Classifier overrides the decision, and the system returns the ML prediction.

#### Rule C: Fallback to Unknown
If neither Rule A nor Rule B is satisfied:
* **Outcome**: The system returns `"Unknown"`.

---

## 📊 API-Level Multi-Model Ensemble Voting

To maximize recognition rates under difficult lighting or pose variations, FaceAttend integrates an additional fallback layer at the API boundary in `app.py`.

If `predict_face` returns `"Unknown"`, the endpoint `/api/recognize` runs an ensemble scoring check across **all 4 main ML classifiers** simultaneously:

$$\mathcal{M} = \{\text{KNN}, \text{SVC}, \text{Random Forest}, \text{Logistic Regression}\}$$

### Algorithmic Steps:
1. **Parallel Inference**: The face feature vector is run through all four models in the active training cache.
2. **Confidence Normalization**: Each model outputs its confidence score ($c_m$) and predicted identity ($y_m$):
   $$(y_m, c_m) = \text{Predict}_m(\mathbf{x}_{\text{norm}})$$
3. **Argmax Confidence Selection**: The system searches for the model that returned the highest confidence score, ignoring predictions of `"Unknown"` or `"Error"`:
   $$m^* = \arg\max_{m \in \mathcal{M}} c_m$$
4. **Ensemble Verdict**: If a model $m^*$ is found, the system registers this as a match under the source `"ml_best"`. It bypasses the standard hybrid restriction, marks the student's attendance, and returns the confidence level and matching classifier name to the client.

This multi-model voting ensures that if even one specialized model class (e.g., Support Vector Machines) finds a highly confident hyperplane mapping for the user's face crop under unusual lighting, the attendance entry is successfully recorded.
