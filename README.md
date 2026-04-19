# Imbalanced Classification with Undersampling Ensemble

This repository provides a reproducible pipeline for training and evaluating three classifiers (Random Forest, SVM, XGBoost) on imbalanced data using multiple undersampling and ensemble prediction. Evaluation metrics: **AUC** and **Top 0.5% Hit Rate**.

##Quick Start

1.Clone the repository

git clone https://github.com/yuuooooo/rescore_classification.git
cd rescore_classification

2.Install dependencies

pip install -r requirements.txt

3.Prepare your data
Place your CSV file (last column as binary target, all other columns except the first are features) into the data/ folder, or provide any path.

4.Run training
bash
python src/train_model.py --data path/to/your_data.csv
Optional arguments:

--test_size (default: 0.2)
--n_undersamples (default: 5)
--seed (default: 42)

##Results
The script outputs:

Cross validation AUC and Top 0.5% hit rate (mean ¡À std)

Test set performance

Trained models saved as models/*_models.pkl (list of 5 undersampled models per classifier)