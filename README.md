# Is It Really an AI Law? Teaching a Classifier with Keyword Labels
Policy teams tracking AI governance typically rely on keyword searches to flag relevant legislation—an approach that captures noisy budget bills mentioning "AI" once while missing substantive laws framed around "digital impersonation" or "automated decision systems."

Using a dataset of 4,857 U.S. state, D.C., and federal bills (us_ai_bills_2026.csv) combining LegiScan records with human-curated labels from AI Laws by State, this project benchmarks weak keyword supervision against supervised classifiers (Naive Bayes, Logistic Regression, Linear SVM, Random Forest, and XGBoost) across lexical masking, class-imbalance handling (SMOTE, class weights, undersampling), and varying human-label budgets.
