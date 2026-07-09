# AI-Enabled Diabetes Risk Assessment

## The Problem
Diabetes is a prevalent chronic disease, and early detection is crucial for effective treatment and complication prevention. The dataset (derived from the CDC's 2015 BRFSS survey) contains highly imbalanced data, where less than 20% of the respondents actually have diabetes. The goal of this project is to create a robust machine learning pipeline that can accurately assess a patient's risk of having or developing diabetes based on lifestyle and health indicators.

Dataset: https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset/

## Feature Selection and Preprocessing
To prepare the data and ensure a highly reliable, leak-proof evaluation pipeline:
- **Preprocessing Pipeline:** We implemented an `imblearn` pipeline consisting of a `StandardScaler` (to normalize distance-based models) and `SMOTE` (Synthetic Minority Over-sampling Technique) to handle class imbalance dynamically during training folds by generating synthetic minority data points.
- **Dynamic Feature Selection (RFECV):** Using Recursive Feature Elimination with Cross-Validation (optimized explicitly for the F2-Score), the initial 21 features were aggressively analyzed. The algorithm automatically selected the 13 most predictive features, preventing noise and overfitting.
- **Calibration:** Final models were wrapped in `CalibratedClassifierCV` to ensure the output probabilities are statistically sound and reliable for clinical interpretation.

## Models Evaluated
We tested a diverse suite of algorithms to capture both linear relationships and complex, non-linear interactions within the health data:
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- AdaBoost
- XGBoost

## Ensemble & Voting Strategies
Instead of relying on a single model, we employed robust ensemble techniques to combine the intelligence of multiple algorithms:
- **Hard Voting:** Majority rule among the models.
- **Soft Voting:** A weighted average of the calibrated probabilities output by the models.
- **Stacking:** A meta-model (`LogisticRegression`) trained on the cross-validated probabilities of the base models to mathematically learn how to perfectly weight their predictions.

## F2-Score
The system is optimized for the **F2-Score**. This metric heavily penalizes **False Negatives** (sending a sick patient home) while being much more forgiving of **False Positives** (sending a healthy patient for a routine follow-up blood test).

## Top 3 Performing Models
| Rank | Model | F2-Score | Recall | Precision | Accuracy |
|------|-------|----------|--------|-----------|----------|
| 1 | **Stacking Ensemble** | 0.6105 | 0.8434 | 0.2901 | 0.6604 |
| 2 | **Logistic Regression** | 0.6078 | 0.8435 | 0.2869 | 0.6555 |
| 3 | **Gradient Boosting** | 0.6077 | 0.8665 | 0.2769 | 0.6336 |

At first glance, a Precision of ~28% and Accuracy of ~66% might seem low. However, this is precisely the intended behavior of a highly sensitive medical screening tool:
- **High Recall (~84-86%):** The models are successfully catching almost 90% of all real diabetes cases.
- **Low Precision:** To achieve this recall on a highly imbalanced dataset, the model acts cautiously. It triggers a "False Alarm" frequently (flagging a healthy person as High Risk).

## Graphical User Interface (GUI)
A interactive GUI is provided. It allows anyone to easily input patient data and receive an immediate AI risk assessment based on the exported production model.

![GUI Example](images/example.png)

### Instructions for the GUI
1. Ensure you have installed the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Ensure you have you have `production_gb_model.pkl` pipeline file in your directory. Otherwise run the `IA_project.ipynb` notebook completely from top to bottom. 
3. Run the application from your terminal:
   ```bash
   python gui/diabetes_gui.py
   ```
4. Enter the patient data using the dropdowns and input fields. Click the **`[?]`** buttons for detailed descriptions of the required values.
5. Click **Calculate Risk Percentage** to view the calibrated probability assessment in a colored pop-up.

## Future Improvements
- **Parameter Fine-Tuning:** Fine-tuning the hyperparameters for the models.
- **Specific Feature Selection and Encoding:** Utilizing One-Hot Encoding for ordinal categorical variables (like `Income` or `General Health`) to explicitly help linear models understand the feature spaces without mathematical assumptions.
- **Explainability (SHAP):** Integrating SHAP values into the pipeline to visualize *why* the model made a specific prediction, helping doctors trust the AI by highlighting which specific patient features drove the risk assessment.
