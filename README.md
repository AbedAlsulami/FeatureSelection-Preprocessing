
# A Novel Feature Selection Technique for More Accurate Preprocessing of Prediction

## Description
This repository contains the implementation code for the study titled
"A Novel Feature Selection Technique for More Accurate Preprocessing of Prediction."

The project proposes a preprocessing framework that combines missing value handling,
numerical-to-categorical conversion, and a novel feature selection technique based on
a parametric impurity function. The framework is evaluated using the Naïve Bayes
classifier across multiple benchmark datasets.

The code reproduces the experimental pipeline used in the paper, including preprocessing,
feature selection, model training, evaluation metrics, and statistical analysis.

---

## Dataset Information
The experiments were conducted on 12 publicly available datasets obtained from the
UCI Machine Learning Repository and other open sources.

Datasets used in this study:

1. Heart Disease Dataset
2. Bank Personal Loan Modelling
3. Breast Cancer Wisconsin
4. Lung Cancer
5. Online Shoppers Intention
6. Bank Marketing (Bank-Full)
7. WA_Fn-UseC_Telco-Customer-Churn
8. UCI Credit Card Default
9. Risk Factors Cervical Cancer
10. Spambase
11. DIA_trainingset_RDKit_desc.
12. TUANDROMD

Users should download these datasets from their original sources and place them in
the `data/` directory before running the code.

---

## Code Information
The repository includes code for:

- Data preprocessing
- Missing value imputation
- Numerical feature discretization
- Feature ranking using:
  - Entropy
  - Gini impurity
  - Proposed parametric impurity function
- Naïve Bayes classification
- Performance evaluation using:
  - Accuracy
  - Sensitivity
  - Specificity
  - F1-score
  - AUC

---

## Usage Instructions

### 1. Clone the repository
```
git clone https://github.com/yourusername/FeatureSelection-Preprocessing
cd FeatureSelection-Preprocessing
```

### 2. Install required libraries
```
pip install -r requirements.txt
```

### 3. Add datasets
Place the datasets inside the `data/` folder.

### 4. Run the experiment
```
python main_experiment.py
```

Results will be generated in the `results/` directory.

---

## Requirements
Python 3.8 or higher

Required libraries:

- numpy
- pandas
- scikit-learn
- scipy
- matplotlib
- seaborn

Install all dependencies using:
```
pip install -r requirements.txt
```

---

## Methodology
The experimental pipeline consists of the following steps:

1. Dataset loading
2. Missing value handling
3. Numerical feature discretization
4. Feature ranking using Entropy, Gini, and the proposed impurity function
5. Selection of top-ranked features
6. Training the Naïve Bayes classifier
7. Performance evaluation using Accuracy, Sensitivity, Specificity, F1-score, and AUC
8. Validation using cross-validation and Monte Carlo simulation

---

## Citation
If you use this code or methodology, please cite:

Alsulami, A., Khalifa, R., and Alghamdi, W.
"A Novel Feature Selection Technique for More Accurate Preprocessing of Prediction."

---

## License
This project is provided for academic and research purposes.

---

## Contribution Guidelines
Contributions and improvements are welcome.
Please open an issue or submit a pull request.
