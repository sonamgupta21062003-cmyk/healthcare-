# 🏥 Healthcare Insurance Claim Approval Analysis


##  Skills & Technologies

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

###  Core Skills

![Exploratory Data Analysis](https://img.shields.io/badge/Exploratory_Data_Analysis-008B8B?style=for-the-badge)
![Data Cleaning](https://img.shields.io/badge/Data_Preprocessing-2E8B57?style=for-the-badge)
![Data Visualization](https://img.shields.io/badge/Data_Visualization-6A5ACD?style=for-the-badge)
![Feature Encoding](https://img.shields.io/badge/Feature_Encoding-4682B4?style=for-the-badge)
![Feature Scaling](https://img.shields.io/badge/Feature_Scaling-7952B3?style=for-the-badge)
![Classification](https://img.shields.io/badge/Classification-DC7633?style=for-the-badge)
![Hyperparameter Tuning](https://img.shields.io/badge/Hyperparameter_Tuning-C0392B?style=for-the-badge)
![Model Evaluation](https://img.shields.io/badge/Model_Evaluation-2874A6?style=for-the-badge)


##  Exploratory Data Analysis (EDA)

Exploratory Data Analysis was conducted on 5,000 healthcare insurance claim records to understand claim approval patterns, examine patient and financial attributes, identify potential outliers, and investigate relationships between the available features and claim status.

The analysis covered target-variable distribution, numerical feature distributions, outlier inspection, categorical feature exploration, and correlation analysis.

### 1. Claim Status Distribution

<img width="756" height="536" alt="image" src="https://github.com/user-attachments/assets/b9d062e6-29ae-43e5-98de-29da08da6c3a" />


**Objective:** Understand the distribution of approved and denied insurance claims and assess the balance of the target variable.

**Implementation:**
- Used `value_counts()` to calculate the number of records in each claim-status category.
- Visualized the results using a Seaborn bar plot.
- Compared the frequency of approved and denied claims.

**Key Findings:**
- Approved claims: 3,528 (70.56%).
- Denied claims: 1,472 (29.44%).
- Approved claims represent the majority class in the dataset.
- The target distribution indicates moderate class imbalance.

**Business Interpretation:**

The distribution shows that approved claims occur more frequently than denied claims. In an insurance claims workflow, a prediction model should identify both outcomes reliably rather than simply favouring the majority class.

A model that frequently predicts approval could achieve reasonable accuracy while failing to identify denied claims correctly.

**Analytical Impact:** This analysis established the need to evaluate classification performance using confusion matrices and class-specific metrics instead of relying exclusively on accuracy.

---

### 2. Numerical Feature Distribution Analysis

<img width="707" height="582" alt="image" src="https://github.com/user-attachments/assets/8670f254-7bd4-47bd-abce-38da40bc9d64" />


<img width="697" height="547" alt="image" src="https://github.com/user-attachments/assets/b0b4691c-0766-4f85-9cf0-d4cb563e8b7c" />


<img width="756" height="562" alt="image" src="https://github.com/user-attachments/assets/644a13b2-055d-4f5b-9d8f-a58d74fcdb87" />


**Objective:** Examine the distribution and spread of numerical variables to understand patient demographics and financial characteristics.

Three numerical features were analysed:

- `Patient_Age`
- `Claim_Amount`
- `Hospital_Charges`

**Implementation:**
- Selected numerical columns using a dedicated feature list.
- Used Matplotlib histograms with 20 bins.
- Examined the frequency of observations across each numerical range.

**Key Findings:**

**Patient Age**
- Patient ages range from 18 to 89 years.
- The average patient age is approximately 53.36 years.
- The distribution covers a broad range of age groups.

**Claim Amount**
- Claim amounts range from 501 to 49,989.
- The average claim amount is approximately 25,069.28.
- Observations are distributed across the available claim-value range.

**Hospital Charges**
- Hospital charges range from 2,002 to 99,984.
- The average hospital charge is approximately 50,926.21.
- The distribution covers a wide range of healthcare expenses.

**Business Interpretation:**

Understanding the distribution of claim amounts and hospital charges is important for insurance operations because claims can vary considerably in financial value.

Patient age also provides demographic context that may be useful when examining differences in claim patterns.

**Analytical Impact:** The distribution analysis provided an overview of numerical feature ranges and helped identify the need to inspect potential outliers before model development.

---

### 3. Outlier Detection Using Boxplots

![Patient Age Boxplot](screenshots/patient_age_boxplot.png)

![Claim Amount Boxplot](screenshots/claim_amount_boxplot.png)

![Hospital Charges Boxplot](screenshots/hospital_charges_boxplot.png)

**Objective:** Examine numerical variables for potential outliers and understand their spread using interquartile ranges.

**Implementation:**
- Generated individual boxplots for patient age, claim amount, and hospital charges.
- Examined the median, lower quartile, upper quartile, and whisker boundaries.
- Used the boxplot visualization to inspect unusually extreme observations.

**Key Findings:**
- Patient age has a median of approximately 53 years.
- Claim amount has a median of approximately 25,028.
- Hospital charges have a median of approximately 50,515.50.
- The displayed boxplots do not show separate outlier points beyond their whiskers.

**Business Interpretation:**

Outlier analysis is important in healthcare insurance because unusually high claim amounts or hospital charges may require additional investigation.

However, high-value claims are not necessarily errors or fraudulent claims. They may represent legitimate and expensive medical services.

**Analytical Impact:** The boxplots provided a visual inspection of numerical variability and potential extreme observations before applying feature scaling.

---

### 4. Categorical Feature Analysis

**Objective:** Understand how healthcare claims are distributed across patient demographics, providers, diagnoses, procedures, geographical regions, and insurance policy types.

The following categorical features were examined:

| Feature | Description |
|---|---|
| Gender | Patient gender |
| Provider | Healthcare provider category |
| Diagnosis | Diagnosis category |
| Procedure | Medical procedure category |
| State | Geographical state |
| Policy_Type | Insurance policy category |

**Key Findings:**
- Gender distribution is nearly balanced: 2,506 male and 2,494 female records.
- Provider P004 has the highest record count (1,035).
- Diagnosis D005 has the highest record count (1,081).
- Procedure PR005 has the highest record count (1,062).
- State AP has the highest record count (551).
- Basic policy has 1,681 records, Premium has 1,661, and Standard has 1,658.

**Business Interpretation:**

Categorical analysis helps understand how claims are distributed across providers, medical categories, geographical regions, and policy segments.

These dimensions can support further investigation into claim approval behaviour and help identify areas where additional analysis may be valuable.

**Analytical Impact:** The categorical variables were encoded during preprocessing so they could be used as model inputs.

---

### 5. Correlation Heatmap

![Healthcare Feature Correlation Heatmap](screenshots/healthcare_correlation_heatmap.png)

**Objective:** Examine linear relationships among numerical and encoded features and investigate their correlations with the target variable.

**Implementation:**
- Converted categorical variables into numerical representations using Label Encoding.
- Calculated the correlation matrix using `df.corr()`.
- Visualized the relationships using Seaborn's heatmap with annotated correlation coefficients.

**Key Findings:**

| Feature | Correlation with Claim Status |
|---|---:|
| Patient_Age | 0.0024 |
| Gender | -0.0090 |
| Provider | -0.0180 |
| Diagnosis | -0.0220 |
| Procedure | -0.0110 |
| Claim_Amount | 0.0027 |
| Hospital_Charges | 0.0230 |
| State | -0.0086 |
| Policy_Type | -0.0210 |

**Business Interpretation:**

- The numerical correlations with claim status are very close to zero.
- Patient age and claim amount show almost no linear association with the encoded target in this dataset.
- Hospital charges have a small positive correlation with claim status.
- The encoded categorical features also show very weak numerical correlations.

These results suggest that no individual feature demonstrates a strong linear relationship with the target variable in this correlation analysis.

**Analytical Impact:** The heatmap helped assess linear feature relationships and highlighted the importance of evaluating classification models beyond simple correlation analysis.

*Technical limitation: Label Encoding assigns numerical codes to categories. Correlation values involving encoded categorical variables should therefore be interpreted cautiously because the codes do not necessarily represent meaningful numerical distances.*

---

### Overall EDA Summary

The exploratory analysis established the following findings:

1. The dataset contains 5,000 records with no missing values or duplicate rows.
2. Approved claims account for 70.56% of the dataset, while denied claims account for 29.44%.
3. Patient ages, claim amounts, and hospital charges cover broad numerical ranges.
4. Boxplots were used to inspect potential outliers in numerical features.
5. Categorical analysis revealed the distribution of claims across providers, diagnoses, procedures, states, and policy types.
6. The correlation heatmap showed very weak linear relationships between individual features and claim status.

**Conclusion:** EDA provided an understanding of the dataset's structure, target distribution, numerical variability, and categorical characteristics. These observations supported the subsequent preprocessing, feature encoding, feature scaling, and supervised classification workflow.

---

## ⚙️ Data Preprocessing & Feature Preparation

After EDA, the dataset was prepared for machine learning.

| Step | Implementation | Purpose |
|---|---|---|
| Identifier removal | Dropped `Claim_ID` | Exclude a record identifier from model inputs |
| Target encoding | Approved = 1, Denied = 0 | Convert the target into binary form |
| Gender encoding | Male = 1, Female = 0 | Convert gender into numerical values |
| Categorical encoding | LabelEncoder | Transform categorical features into numerical codes |
| Feature-target separation | `X` and `y` | Separate model inputs from prediction target |
| Train-test split | 80:20 | Evaluate performance on held-out records |
| Feature scaling | StandardScaler | Standardize numerical input representations |

## 🤖 Machine Learning Model Development

Multiple classification algorithms were explored and evaluated:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Support Vector Machine (SVM)

Hyperparameter optimization was also performed using:

- RandomizedSearchCV
- GridSearchCV
- Cross-validation

### Model Evaluation

The models were evaluated using training and testing accuracy, along with confusion matrices.

The saved `healthcare_model.pkl` artifact corresponds to the hyperparameter-tuned Decision Tree model selected through `RandomizedSearchCV`.

**Reported evaluation results:**

| Model | Test Accuracy |
|---|---:|
| Logistic Regression | 69.00% |
| Decision Tree (untuned) | 55.60% |
| Tuned Decision Tree | 68.30% |
| Support Vector Machine | 69.00% |
| Random Forest (untuned) | 67.70% |
| Tuned Random Forest | 68.90% |

**Model Evaluation Insight:**

The Logistic Regression and SVM models achieved 69% test accuracy, while the tuned Decision Tree achieved 68.30%.

The untuned Decision Tree and Random Forest achieved perfect training accuracy but lower test accuracy, indicating overfitting.

The tuned models showed a smaller gap between training and testing accuracy. Further evaluation using class-wise precision, recall, F1-score, and confusion matrices would be important before selecting a model for real-world claim assessment.

**Important:** These results are experimental results on the available dataset and should not be interpreted as evidence of clinical or insurance decision-making reliability.
