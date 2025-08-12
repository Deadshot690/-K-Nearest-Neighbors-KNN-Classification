# 🧑‍🔬 K-Nearest Neighbors (KNN) Classification

## Objective
Implement and understand the **KNN algorithm** on the classic Iris dataset.  
Explore how normalization and K value impact accuracy, visualize decision boundaries, and review key metrics.

---

## Features
- Data normalization with StandardScaler
- Model training and prediction with KNeighborsClassifier
- Evaluation using accuracy and confusion matrix
- Comparison of accuracy for K values 1–10
- Visualization of model decision boundaries

---

## How to Run

1. Install dependencies:
pip install -r requirements.txt

2. Run analysis:
python main.py

3. All plots will be saved in `output/figures/`

---

## Sample Outputs

**Accuracy vs K**
![Accuracy vs K](output/figures/accuracy_vs_k.png)

**Confusion Matrix (K=3)**
![Confusion Matrix](output/figures/confusion_matrix_kNN.png)

**Decision Boundary (2D Idealized)**
![Decision Boundary](output/figures/decision_boundary.png)

---

## Interview Q&A (from task)

**1. How does the KNN algorithm work?**  
It assigns a label to a test sample based on the majority class of its K nearest neighbors in the feature space.

**2. How do you choose the right K?**  
Experiment with multiple K values; use a plot of accuracy vs K and pick where test accuracy is highest with minimal overfitting.

**3. Why is normalization important in KNN?**  
KNN relies on distance calculations; if features are not scaled, variables with larger units can dominate distance.

**4. What is the time complexity of KNN?**  
O(N) per prediction, where N is the number of training samples (since it compares every point).

**5. What are the pros and cons of KNN?**  
Pros: Simple, interpretable, no model training. Cons: Slow for large datasets, sensitive to irrelevant features and scaling.

**6. Is KNN sensitive to noise?**  
Yes, noisy data or outliers can mislead KNN since influence is local.

**7. How does KNN handle multi-class problems?**  
It works naturally—majority voting among neighbors returns any number of classes.

**8. What's the role of distance metrics in KNN?**  
Defines similarity; Euclidean is most common, but others (Manhattan, Minkowski) can change results.

---

## Author
**Mohd Juned Md Taufik Bhojani - Elevate Labs AI/ML Intern**
