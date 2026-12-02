# Is It Really an AI Law? Teaching a Classifier with Keyword Labels

**CSC 480/680 Course Project: Automated Legislative & AI Governance Classifier**

Every year, state legislatures and Congress introduce thousands of bills. Policy teams tracking AI regulation typically rely on **keyword searches** to surface relevant legislation—flagging any bill whose text mentions terms like *"artificial intelligence,"* *"deepfake,"* or *"algorithm."*

However, keyword searches are inherently noisy:
* **False Positives:** A 300-page state budget bill that mentions AI once in passing gets flagged, even though it is not an AI law.
* **False Negatives:** Substantive laws regulating *"digital impersonation"* or *"computer-generated visual depictions"* never use the phrase *"artificial intelligence"* and are missed entirely.

This project benchmarks weak keyword supervision against human-curated annotations across **4,857 U.S. legislative bills** to answer a practical question: **When are cheap keyword labels useful, and when do they get in the way?**

---

## Key Findings

1. **Keyword rules are precise but miss ~41% of real AI laws:** A regular-expression lexicon achieves **0.828 Precision** but only **0.591 Recall** ($F_1 = 0.690$). False positives are largely non-binding resolutions and study committees, while false negatives use domain-specific legal phrasing without explicit AI keywords.
2. **Naive weak classifiers simply memorize the keyword rule:** Without intervention, models trained purely on keyword labels agree with the rule on **94–96%** of test bills. Hiding the lexicon terms (**lexical masking**) forces models to learn contextual legal vocabulary (*"generated," "disclosure," "companion," "transparency"*). Combining the keyword rule with a masked Logistic Regression classifier (`Rule OR Masked Model`) boosts recall from **0.591 to 0.675** ($F_1 = 0.717$).
3. **Label noise outweighs class-imbalance techniques:** Among imbalance strategies on masked text, class weighting ($F_1 = 0.627$, Balanced Acc. $= 0.680$) and SMOTE ($F_1 = 0.611$) outperform no resampling ($F_1 = 0.578$), whereas random undersampling trades away too much precision ($0.686$).
4. **Human labels win decisively—and you don't need many:** Supervised classifiers trained on human labels reach **$F_1 \approx 0.791$** (statistically significant via Friedman/Nemenyi and Nadeau-Bengio corrected $t$-test, $p = 0.0003$, Cohen's $d = 2.66$). Notably, a classifier needs only **~40 human-labeled bills** to match the keyword rule.
5. **Weak labels only help under extreme label scarcity:** At a budget of **20 human labels**, augmenting training with 4,197 weak-labeled bills improves $F_1$ from **0.614 to 0.684**. At **40 or more human labels**, adding weak labels degrades performance because keyword noise drowns out the clean human signal.

---

## Dataset & Experimental Split

The dataset (`us_ai_bills_2026.csv`) contains **4,857 bills** across 50 U.S. states, Washington D.C., and Congress, combining bill metadata from **LegiScan** with human-reviewed enacted laws from **AI Laws by State**.

To prevent data leakage and simulate a realistic policy-tracking workflow, the data is partitioned into three non-overlapping sets:

| Split | Size | Source & Status | Labels Used | Purpose |
| :--- | :---: | :--- | :--- | :--- |
| **Gold Test Set** | 471 | Enacted bills flagged by LegiScan AI search (`252` AI laws, `219` non-AI) | Human-reviewed (`in_ai_laws_by_state`) | Ground-truth evaluation & supervised CV |
| **Weak Training Pool** | 4,197 | Dead, pending, and keyword-excluded bills | Automated Regex Lexicon (`1,059` pos / `3,138` neg) | Weak supervision training |
| **Recall Check Set** | 189 | Enacted AI laws missed by LegiScan keyword search | Human-reviewed (100% positive) | Out-of-distribution recall evaluation |

---

## Summary of Results

### 1. Weak Supervision vs. Keyword Baseline (Gold Test Set, $N = 471$)
Models trained exclusively on the 4,197 keyword-labeled pool bills using TF-IDF (1–2 n-grams):

| Method | Precision | Recall | $F_1$ | Balanced Acc. | Rule Agreement |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Keyword Rule (Baseline)** | 0.828 | 0.591 | 0.690 | **0.725** | 100.0% |
| Weak: Naive Bayes | **0.910** | 0.361 | 0.517 | 0.660 | 82.6% |
| Weak: Logistic Regression | 0.803 | 0.583 | 0.676 | 0.709 | 94.3% |
| Weak: Linear SVM | 0.808 | 0.583 | 0.677 | 0.712 | 94.5% |
| Weak: Random Forest | 0.800 | 0.556 | 0.656 | 0.698 | 91.7% |
| Weak: XGBoost | 0.812 | 0.615 | 0.700 | **0.725** | 96.4% |
| Weak + Masked: Logistic Regression | 0.789 | 0.520 | 0.627 | 0.680 | — |
| **Rule OR Masked Model** | 0.766 | **0.675** | **0.717** | 0.719 | — |

### 2. Supervised Learning on Human Labels ($5 \times 10$ Repeated Stratified CV)
Trained and evaluated on the 471 gold-standard bills with TF-IDF fit strictly inside each fold:

| Model | Mean $F_1$ | SD $F_1$ | Mean Balanced Acc. |
| :--- | :---: | :---: | :---: |
| **Naive Bayes** | **0.791** | 0.028 | 0.731 |
| **Logistic Regression** | **0.791** | 0.032 | **0.768** |
| **Linear SVM** | 0.790 | 0.032 | 0.766 |
| Random Forest | 0.772 | 0.034 | 0.760 |
| XGBoost | 0.743 | 0.036 | 0.721 |
| Keyword Rule | 0.689 | 0.046 | 0.725 |

### 3. Learning Curve: Human-Only vs. Human + Weak Supervision ($w_{\text{weak}} = 0.2$)

| Human Label Budget ($n$) | Human Only ($F_1$) | Human + Weak ($F_1$) | Keyword Rule ($F_1$) |
| :---: | :---: | :---: | :---: |
| **20** | 0.614 | **0.684** | 0.688 |
| **40** | **0.691** | 0.677 | 0.688 |
| **80** | **0.734** | 0.694 | 0.688 |
| **160** | **0.761** | 0.724 | 0.688 |
| **All (~377)** | **0.792** | 0.743 | 0.688 |

### 4. Unseen Enacted AI Laws Recall Check ($N = 189$)
* **Keyword Rule Recall:** `0.228` (43 / 189 caught)
* **Human-Trained Logistic Regression Recall:** `0.503` (95 / 189 caught — more than doubling keyword coverage)

---

## Repository Structure

```text
├── CSC480_Project_AI_Law_Classifier.ipynb   # Main analysis, experiments, statistical tests, and plots
├── us_ai_bills_2026.csv                     # Combined LegiScan & AI Laws by State dataset (4,857 bills)
└── README.md                                # Project documentation
```

---

## Getting Started

### Prerequisites
Python 3.10+ is recommended. Install the required dependencies:

```bash
pip install numpy pandas matplotlib scipy scikit-learn xgboost imbalanced-learn scikit-posthocs jupyter
```

### Running the Notebook
1. Clone this repository:
   ```bash
   git clone https://github.com/<your-username>/ai-law-weak-supervision.git
   cd ai-law-weak-supervision
   ```
2. Ensure `us_ai_bills_2026.csv` is placed in the same directory as the notebook.
3. Launch Jupyter Notebook or JupyterLab:
   ```bash
   jupyter notebook CSC480_Project_AI_Law_Classifier.ipynb
   ```
   *(If running in Google Colab, upload `us_ai_bills_2026.csv` to the session root directory before executing the cells.)*

---

## References & Data Sources

* **Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002).** SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*, 16, 321–357.
* **Demšar, J. (2006).** Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research*, 7, 1–30.
* **Mintz, M., Bills, S., Snow, R., & Jurafsky, D. (2009).** Distant supervision for relation extraction without labeled data. *Proceedings of ACL-IJCNLP*, 1003–1011.
* **Nadeau, C., & Bengio, Y. (2003).** Inference for the generalization error. *Machine Learning*, 52(3), 239–281.
* **Ratner, A., Bach, S. H., Ehrenberg, H., Fries, J., Wu, S., & Ré, C. (2017).** Snorkel: Rapid training data creation with weak supervision. *Proceedings of the VLDB Endowment*, 11(3), 269–282.
* **AI Laws by State (2026).** *Enacted U.S. AI laws* (CC BY 4.0). [github.com/ailawsbystate/ai-laws-data](https://github.com/ailawsbystate/ai-laws-data)
* **LegiScan / US AI Regulation Tracker.** Legislative bill metadata (CC BY 4.0). [github.com/ConsolidaterofAI/ai-regulation-tracker](https://github.com/ConsolidaterofAI/ai-regulation-tracker)
