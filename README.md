# Customer Churn Prediction using an Artificial Neural Network

Predict the probability that a bank customer will leave, using a TensorFlow/Keras neural network trained on 10,000 customer records. The repository contains the training notebook, the saved model and preprocessing objects, an inference notebook and a Streamlit web app.

**Validation accuracy: 85.85%** at the best epoch. For comparison, always predicting "stays" would be right for about 79.6% of the full dataset.

## Contents

- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Dataset](#dataset)
- [Preprocessing](#preprocessing)
- [Model and training](#model-and-training)
- [Results](#results)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Known limitations](#known-limitations)
- [Possible improvements](#possible-improvements)

## How it works

```mermaid
flowchart LR
    A[Customer data] --> B[Drop ID columns]
    B --> C[Encode Gender and Geography]
    C --> D[Standardize 12 features]
    D --> E[Neural network]
    E --> F[Churn probability]
    F --> G{Above 0.5?}
    G -->|Yes| H[Likely to churn]
    G -->|No| I[Not likely to churn]
```

## Project structure

```text
CHUN.PRED/
├── app.py                    # Streamlit web app
├── experiments.ipynb         # Preprocessing, training and TensorBoard
├── prediction.ipynb          # Inference on a single example customer
├── Churn_Modelling.csv       # Dataset (see the note under "Retrain the model")
├── model.h5                  # Trained Keras model
├── label_encoder_gender.pkl  # Fitted LabelEncoder for Gender
├── onehot_encoder_geo.pkl    # Fitted OneHotEncoder for Geography
├── scaler.pkl                # Fitted StandardScaler
├── requirements.txt          # Python dependencies
├── .vscode/                  # Editor settings
└── .gitignore                # Excludes venv/ and logs/
```

## Dataset

10,000 rows and 14 columns, with no missing values or duplicate rows. The target is `Exited` (1 = the customer left, 0 = the customer stayed). **20.37%** of customers churned, so the classes are imbalanced.

| Column | Description | Range or values | Used by model |
|---|---|---|---|
| `RowNumber` | Row index | 1 to 10,000 | No |
| `CustomerId` | Customer identifier | Unique per row | No |
| `Surname` | Customer surname | Text | No |
| `CreditScore` | Credit score | 350 to 850 | Yes |
| `Geography` | Country | France, Germany, Spain | Yes |
| `Gender` | Gender | Female, Male | Yes |
| `Age` | Age in years | 18 to 92 | Yes |
| `Tenure` | Years with the bank | 0 to 10 | Yes |
| `Balance` | Account balance | 0 to 250,898.09 | Yes |
| `NumOfProducts` | Number of bank products held | 1 to 4 | Yes |
| `HasCrCard` | Has a credit card | 0, 1 | Yes |
| `IsActiveMember` | Is an active member | 0, 1 | Yes |
| `EstimatedSalary` | Estimated salary | 11.58 to 199,992.48 | Yes |
| `Exited` | Churned (target) | 0, 1 | Target |

### What the data shows

These are simple churn rates from the dataset. They describe associations, not causes.

| Segment | Customers | Churn rate |
|---|---:|---:|
| **All customers** | 10,000 | **20.4%** |
| Germany | 2,509 | 32.4% |
| Spain | 2,477 | 16.7% |
| France | 5,014 | 16.2% |
| Female | 4,543 | 25.1% |
| Male | 5,457 | 16.5% |
| Age 18 to 30 | 1,968 | 7.5% |
| Age 31 to 40 | 4,451 | 12.1% |
| Age 41 to 50 | 2,320 | 34.0% |
| Age 51 to 60 | 797 | 56.2% |
| Age 61 and over | 464 | 24.8% |
| Inactive member | 4,849 | 26.9% |
| Active member | 5,151 | 14.3% |
| 1 product | 5,084 | 27.7% |
| 2 products | 4,590 | 7.6% |
| 3 products | 266 | 82.7% |
| 4 products | 60 | 100% |

The groups with 3 and 4 products are small, so read their rates with caution.

## Preprocessing

1. Drop `RowNumber`, `CustomerId` and `Surname`.
2. Label-encode `Gender` (Female = 0, Male = 1).
3. One-hot encode `Geography` into `Geography_France`, `Geography_Germany` and `Geography_Spain`.
4. Split 80/20 into 8,000 training and 2,000 test rows (`random_state=42`).
5. Fit a `StandardScaler` on the training data only, then apply it to both sets.
6. Save the two encoders and the scaler as `.pkl` files so inference uses the same transformations.

The model expects the 12 features in this order:

```text
CreditScore, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard,
IsActiveMember, EstimatedSalary, Geography_France, Geography_Germany, Geography_Spain
```

## Model and training

| Layer | Units | Activation | Parameters |
|---|---:|---|---:|
| Input | 12 features | | |
| Dense (hidden 1) | 64 | ReLU | 832 |
| Dense (hidden 2) | 32 | ReLU | 2,080 |
| Dense (output) | 1 | Sigmoid | 33 |
| **Total** | | | **2,945** |

| Setting | Value |
|---|---|
| Optimizer | Adam, learning rate 0.01 |
| Loss | Binary cross-entropy |
| Metric | Accuracy |
| Batch size | 32 (Keras default) |
| Maximum epochs | 100 |
| Early stopping | Monitors `val_loss`, patience 10, restores best weights |
| Logging | TensorBoard, written to `logs/fit/<timestamp>` |

## Results

Taken from the saved training output in `experiments.ipynb`. Training stopped after 19 of 100 epochs, and early stopping restored the weights from epoch 9.

| Metric (epoch 9) | Training | Validation |
|---|---:|---:|
| Accuracy | 86.22% | 85.85% |
| Loss | 0.3355 | 0.3399 |

Keep in mind:

- The 2,000-row test set also served as the validation set for early stopping, so the score is likely a little optimistic.
- Only accuracy and loss were recorded. With about 20% churners, precision, recall, F1 and ROC-AUC are needed to judge how well churners are found.

## Getting started

### Prerequisites

- Python 3.11 (the version used for the notebooks)
- Git

### Installation

```bash
git clone https://github.com/prateek9163/CHUN.PRED.git
cd CHUN.PRED

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
pip install scikit-learn==1.8.0   # version used to create the .pkl files
pip install notebook              # needed only for the notebooks
```

Main dependencies: TensorFlow 2.20.0, scikit-learn, pandas, NumPy, Streamlit (1.30.0 or later), TensorBoard and Matplotlib.

## Usage

### Run the web app

```bash
streamlit run app.py
```

Open the local address that Streamlit prints (usually `http://localhost:8501`), then enter the customer's details:

| Input | Control | Allowed or sensible values |
|---|---|---|
| Geography | Dropdown | France, Germany, Spain |
| Gender | Dropdown | Female, Male |
| Age | Slider | 18 to 92 |
| Tenure | Slider | 0 to 10 |
| Number of Products | Slider | 1 to 4 |
| Has Credit Card | Dropdown | 0 = no, 1 = yes |
| Is Active Member | Dropdown | 0 = no, 1 = yes |
| Credit Score | Number | Training data: 350 to 850 |
| Balance | Number | Training data: 0 to about 250,900 |
| Estimated Salary | Number | Training data: about 12 to 200,000 |

The app shows the churn probability. A value above 0.5 is reported as likely to churn.

### Predict from Python

This follows the steps in `prediction.ipynb`. Run it from the repository folder.

```python
import pickle
import pandas as pd
from tensorflow.keras.models import load_model

def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)

model = load_model("model.h5", compile=False)
gender_encoder = load_pickle("label_encoder_gender.pkl")
geo_encoder = load_pickle("onehot_encoder_geo.pkl")
scaler = load_pickle("scaler.pkl")

customer = pd.DataFrame([{
    "CreditScore": 600, "Geography": "France", "Gender": "Male", "Age": 40,
    "Tenure": 3, "Balance": 60000, "NumOfProducts": 2, "HasCrCard": 1,
    "IsActiveMember": 1, "EstimatedSalary": 50000,
}])

customer["Gender"] = gender_encoder.transform(customer["Gender"])
geo = pd.DataFrame(
    geo_encoder.transform(customer[["Geography"]]).toarray(),
    columns=geo_encoder.get_feature_names_out(["Geography"]),
)
features = pd.concat([customer.drop(columns="Geography"), geo], axis=1)

probability = model.predict(scaler.transform(features))[0][0]
print(f"Churn probability: {probability:.3f}")
```

For this customer, the saved notebook output is about **0.038** (not likely to churn).

> Only load `.pkl` files from sources you trust, because unpickling can execute code.

### Retrain the model

> **Note:** `Churn_Modelling.csv` is currently an Excel workbook saved with a `.csv` extension, so `pd.read_csv` fails on it. Use one of these fixes before running `experiments.ipynb`.

**Option 1:** restore the original text CSV from the Git history (requires a full clone):

```bash
git checkout 431cd21 -- Churn_Modelling.csv
```

**Option 2:** keep the current file, run `pip install openpyxl`, and change the loading line in the notebook:

```python
data = pd.read_excel("Churn_Modelling.csv", engine="openpyxl")
```

Then run the cells in `experiments.ipynb` from top to bottom. This **overwrites** `model.h5` and the three `.pkl` files. Results can differ slightly between runs because no TensorFlow random seed is set.

### View training logs

```bash
tensorboard --logdir logs/fit
```

The `logs/` folder is not committed, so it appears only after you train. The last cell of the notebook points to one specific run folder; change it to `logs/fit`.

## Possible improvements

- Use separate validation and test sets, or cross-validation.
- Report a confusion matrix, precision, recall, F1 and ROC-AUC.
- Try class weights or threshold tuning to catch more churners.
- Compare against logistic regression, random forest and gradient boosting.
- Add input limits and `st.cache_resource` to the app.
- Save the model in the native `.keras` format and pin all dependency versions.
