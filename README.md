<div align="center">

# PakWheels Car Price Prediction

**Real-world data collection, exploratory analysis, and machine learning from scratch.**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-orange?style=for-the-badge)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-Linear_Regression-blue?style=for-the-badge)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

![Dataset](https://img.shields.io/badge/Listings-529-2EA44F?style=flat-square)
![R2](https://img.shields.io/badge/R²-0.6321-blue?style=flat-square)
![Implementation](https://img.shields.io/badge/Regression-From_Scratch-orange?style=flat-square)
![Year](https://img.shields.io/badge/Year-2026-lightgrey?style=flat-square)

</div>

---

## Overview

PakWheels Car Price Prediction is a machine learning project that investigates the relationship between vehicle characteristics and advertised used-car prices in Pakistan.

The project uses 529 distinct car listings collected from PakWheels through an AI-assisted Python web scraper. The collected data is cleaned, transformed, visualized, and used to train a multiple linear regression model.

The regression algorithm, gradient descent optimization, loss function, and evaluation metrics are implemented from scratch using NumPy, without relying on Scikit-learn.

The project demonstrates an end-to-end machine learning workflow, from real-world data acquisition to predictive modeling and performance evaluation.

---

## Project at a Glance

<div align="center">

<table>
  <tr>
    <td align="center">
      <h2>529</h2>
      Unique Listings
    </td>
    <td align="center">
      <h2>107</h2>
      Encoded Features
    </td>
    <td align="center">
      <h2>0.6321</h2>
      Test R² Score
    </td>
    <td align="center">
      <h2>41.8%</h2>
      RMSE Reduction
    </td>
  </tr>
</table>

</div>

---

## Motivation

Used-car prices are influenced by several factors, including vehicle age, mileage, engine capacity, manufacturer, model, fuel type, and transmission.

Understanding the relationships between these factors and advertised prices provides a practical opportunity to apply statistical analysis and machine learning to a real-world problem.

Rather than using a prebuilt regression estimator, this project implements the underlying mathematical operations directly to develop a deeper understanding of machine learning fundamentals.

---

## Project Objectives

- Collect real-world used-car listing data through web scraping.
- Clean and validate collected vehicle information.
- Explore relationships between vehicle attributes and price.
- Perform numerical feature scaling and categorical encoding.
- Implement multiple linear regression from scratch.
- Optimize model parameters using gradient descent.
- Evaluate predictions on unseen test data.
- Compare model performance against a simple baseline.
- Investigate mileage-price relationships for individual car models.

---

## System Architecture

```mermaid
flowchart TD
    A[PakWheels Listings] --> B[Web Scraping]
    B --> C[HTML Parsing]
    C --> D[Duplicate Detection]
    D --> E[CSV Dataset]
    E --> F[Data Cleaning]
    F --> G[Exploratory Data Analysis]
    F --> H[Train-Test Split]
    H --> I[Feature Scaling]
    H --> J[One-Hot Encoding]
    I --> K[Linear Regression]
    J --> K
    K --> L[Gradient Descent]
    L --> M[Price Prediction]
    M --> N[Model Evaluation]
    N --> O[Results and Visualizations]
```

---

## Dataset

The dataset consists of a historical snapshot of used-car advertisements collected from PakWheels on December 1, 2026.

| Attribute | Details |
|---|---|
| Data Source | PakWheels |
| Collection Date | December 1, 2026 |
| Search Pages Processed | 16 |
| Raw Listings | 529 |
| Cleaned Listings | 529 |
| Training Samples | 423 |
| Testing Samples | 106 |
| Encoded Input Features | 107 |
| Target Variable | Advertised Price |
| Currency | PKR |
| Train-Test Split | 80:20 |
| Random Seed | 42 |

Data source: [PakWheels Used Cars](https://www.pakwheels.com/used-cars/)

Each observation represents a distinct advertisement identified by its listing ID, rather than a verified individual vehicle or completed sale.

---

## Dataset Attributes

| Feature | Description |
|---|---|
| `listing_id` | Unique advertisement identifier |
| `manufacturer` | Vehicle manufacturer |
| `model` | Vehicle model |
| `year` | Manufacturing year |
| `mileage` | Distance travelled in kilometres |
| `engine_cc` | Engine capacity in cubic centimetres |
| `fuel` | Fuel type |
| `transmission` | Transmission type |
| `price` | Advertised price in PKR |
| `url` | Original listing URL |
| `source_page` | Source search page |
| `collected_at_utc` | Data collection timestamp |

### Engineered Features

| Feature | Description |
|---|---|
| `car_age` | Difference between 2026 and manufacturing year |
| `car_model` | Combined manufacturer and model |
| `price_lakh` | Advertised price expressed in lakh PKR |

---

## Web Scraping and Data Collection

The data collection pipeline uses Python to retrieve and parse vehicle advertisements from PakWheels search pages.

The scraper was developed with AI assistance and uses `urllib`, `lxml`, and PyQt5 to collect structured listing information and display collection progress.

### Collection Workflow

1. Retrieve the HTML content of a search page.
2. Identify individual vehicle listing cards.
3. Extract vehicle attributes and advertised prices.
4. Validate required information.
5. Detect repeated advertisements using listing IDs.
6. Store unique records.
7. Export the collected dataset to CSV.
8. Save collection logs and verification evidence.

### Collection Evidence

<details>
<summary><b>View HTML Parsing and Data Extraction</b></summary>

<div align="center">

<img src="./evidence/01_parse.png" width="95%" alt="PakWheels HTML Parsing">

<p><i>Figure 1 — Parsing listing cards and extracting vehicle information.</i></p>

</div>

</details>

<details>
<summary><b>View Duplicate Detection</b></summary>

<div align="center">

<img src="./evidence/02_deduplicate.png" width="95%" alt="Duplicate Listing Detection">

<p><i>Figure 2 — Identifying and retaining distinct listing IDs.</i></p>

</div>

</details>

<details>
<summary><b>View CSV Export and Verification</b></summary>

<div align="center">

<img src="./evidence/03_export.png" width="95%" alt="Dataset Export">

<p><i>Figure 3 — Exporting and verifying the collected dataset.</i></p>

</div>

</details>

The collection log records source pages, timestamps, listing counts, and HTML checksums to provide data provenance.

---

## Data Preprocessing

### 1. Duplicate Detection

Repeated advertisements are identified using their listing IDs.

```python
df = df.drop_duplicates(subset="listing_id")
```

### 2. Missing Value Handling

Records are checked for missing essential vehicle attributes.

```python
required = [
    "year", "mileage", "engine_cc",
    "manufacturer", "model",
    "fuel", "transmission", "price"
]

df = df.dropna(subset=required)
```

### 3. Data Validation

Invalid numerical values are filtered before analysis.

```python
df = df[
    (df["price"] > 0) &
    (df["mileage"] >= 0) &
    (df["engine_cc"] > 0)
]
```

Manufacturing years are restricted to the valid range used by the historical collection.

### 4. Feature Engineering

Vehicle age is derived from the manufacturing year.

```python
df["car_age"] = 2026 - df["year"]
```

Manufacturer and model are combined into a single categorical feature.

```python
df["car_model"] = df["manufacturer"] + " " + df["model"]
```

Prices are converted into lakh PKR to simplify numerical calculations.

```python
df["price_lakh"] = df["price"] / 100000
```

### 5. Feature Scaling

Numerical features are standardized using the training dataset's mean and standard deviation.

$$
z = \frac{x-\mu}{\sigma}
$$

Standardization improves gradient descent convergence by reducing differences in numerical feature scales.

### 6. One-Hot Encoding

Categorical features are converted into numerical representations using Pandas.

```python
pd.get_dummies(train[categories], dtype=float)
```

The categorical features include:

- Combined manufacturer and model.
- Fuel type.
- Transmission type.

Scaling parameters and encoded feature columns are determined using training data only to reduce data leakage.

---

## Exploratory Data Analysis

### 1. Vehicle Features vs Price

<div align="center">

<img src="./figures/q2_feature_scatter.png" width="95%" alt="Vehicle Features versus Price">

<p><i>Figure 4 — Relationships between manufacturing year, vehicle age, mileage, engine capacity, and advertised price.</i></p>

</div>

Scatter plots are used to investigate relationships between numerical vehicle characteristics and advertised prices.

### Correlation Analysis

| Feature | Pearson Correlation with Price |
|---|---:|
| Engine Capacity | +0.5860 |
| Manufacturing Year | +0.2876 |
| Mileage | -0.2624 |
| Vehicle Age | -0.2876 |

The recorded results indicate that:

- Engine capacity has the strongest positive linear correlation with price among the examined numerical features.
- Newer vehicles generally have higher advertised prices.
- Higher mileage is negatively associated with price.
- Older vehicles generally have lower advertised prices.

These correlations describe statistical associations within the collected sample and do not establish causation.

---

## Machine Learning Implementation

### Multiple Linear Regression

The model predicts advertised vehicle prices using a linear combination of numerical and encoded categorical features.

The general prediction equation is:

$$
\hat{y}=w_1x_1+w_2x_2+\cdots+w_nx_n+b
$$

In matrix form:

$$
\hat{y}=Xw+b
$$

Where:

- $X$ represents the input feature matrix.
- $w$ represents the model weights.
- $b$ represents the bias.
- $\hat{y}$ represents the predicted price.

The implementation uses 107 input features after numerical transformation and categorical encoding.

### Mean Squared Error

The loss function measures the average squared difference between actual and predicted prices.

$$
J(w,b)=\frac{1}{m}\sum_{i=1}^{m}
(\hat{y}_i-y_i)^2
$$

### Gradient Descent

Gradient descent iteratively updates model parameters to minimize the loss function.

The weight gradient is:

$$
\frac{\partial J}{\partial w}
=\frac{2}{m}X^T(\hat{y}-y)
$$

The bias gradient is:

$$
\frac{\partial J}{\partial b}
=\frac{2}{m}\sum_{i=1}^{m}(\hat{y}_i-y_i)
$$

Parameter updates are performed using:

$$
w:=w-\alpha\frac{\partial J}{\partial w}
$$

$$
b:=b-\alpha\frac{\partial J}{\partial b}
$$

Where $\alpha$ represents the learning rate.

### Implementation from Scratch

```python
def gradient_descent(X, y, learning_rate=0.01,
                     iterations=20000):

    weights = np.zeros(X.shape[1])
    bias = np.mean(y)
    losses = []
    n = len(y)

    for i in range(iterations):

        predicted = X @ weights + bias
        error = predicted - y

        loss = np.mean(error ** 2)
        losses.append(loss)

        dw = (2 / n) * (X.T @ error)
        db = 2 * np.mean(error)

        weights -= learning_rate * dw
        bias -= learning_rate * db

    return weights, bias, losses
```

The core regression algorithm is implemented using NumPy matrix operations rather than a prebuilt machine learning estimator.

---

## Model Configuration

| Parameter | Configuration |
|---|---|
| Algorithm | Multiple Linear Regression |
| Optimization | Batch Gradient Descent |
| Loss Function | Mean Squared Error |
| Learning Rate | 0.01 |
| Training Iterations | 20,000 |
| Training Samples | 423 |
| Testing Samples | 106 |
| Input Features | 107 |
| Numerical Scaling | Standardization |
| Categorical Encoding | One-Hot Encoding |
| Random Seed | 42 |
| Implementation | NumPy |

---

## Training Performance

<div align="center">

<img src="./figures/q2_loss.png" width="85%" alt="Gradient Descent Training Loss">

<p><i>Figure 5 — Mean squared error during gradient descent optimization.</i></p>

</div>

| Metric | Value |
|---|---:|
| Initial Training MSE | 3850.12 |
| Final Training MSE | 633.73 |
| Training MSE Reduction | 83.54% |

The reduction in training loss demonstrates that gradient descent successfully optimized the model parameters for the training dataset.

A lower training loss alone does not guarantee strong performance on unseen data, which is why the model is evaluated separately on a held-out test set.

---

## Model Evaluation

### Root Mean Squared Error

RMSE measures prediction error in the same units as the target variable.

$$
RMSE=\sqrt{\frac{1}{m}
\sum_{i=1}^{m}(y_i-\hat{y}_i)^2}
$$

### Coefficient of Determination

The R² score measures predictive performance relative to variation in the observed target values.

$$
R^2=1-
\frac{\sum_{i=1}^{m}(y_i-\hat{y}_i)^2}
{\sum_{i=1}^{m}(y_i-\bar{y})^2}
$$

Both evaluation metrics are calculated directly using NumPy.

### Recorded Test Results

| Evaluation Metric | Result |
|---|---:|
| Test RMSE | 15.50 lakh PKR |
| Test RMSE in PKR | 1,549,568 PKR |
| Baseline RMSE | 26.64 lakh PKR |
| RMSE Reduction | 41.83% |
| Test R² | 0.6321 |
| Negative Predictions | 6 |
| Test Samples | 106 |

The baseline predicts the mean advertised price of the training dataset for every test observation.

The regression model reduces test RMSE by approximately 41.8% compared with this baseline.

### Baseline Comparison

```mermaid
xychart-beta
    title "Test RMSE Comparison (Lakh PKR)"
    x-axis ["Mean Baseline", "Linear Regression"]
    y-axis "RMSE" 0 --> 30
    bar [26.64, 15.50]
```

The model demonstrates predictive value within the collected dataset, although the remaining prediction error is substantial.

---

## Actual vs Predicted Prices

<div align="center">

<img src="./figures/q2_actual_predicted.png" width="85%" alt="Actual versus Predicted Vehicle Prices">

<p><i>Figure 6 — Comparison of actual and predicted prices on the held-out test dataset.</i></p>

</div>

The diagonal reference line represents perfect prediction.

Points closer to the diagonal indicate more accurate predictions, while larger deviations indicate higher prediction errors.

The recorded R² score of 0.6321 indicates that the model captures a meaningful portion of price variation in the test dataset.

However, the model also generates six negative price predictions, highlighting a limitation of unconstrained linear regression.

---

## Mileage Analysis for Individual Car Models

<div align="center">

<img src="./figures/q2_three_models.png" width="95%" alt="Mileage Regression for Three Vehicle Models">

<p><i>Figure 7 — Model-specific mileage-price regression lines for Toyota Corolla, Honda Civic, and Honda City.</i></p>

</div>

Separate simple linear regression models are fitted to examine mileage-price relationships for the three most frequently represented vehicle models in the training dataset.

| Vehicle Model | Training Listings | Estimated Price Change per 10,000 km |
|---|---:|---:|
| Toyota Corolla | 48 | -92,461 PKR |
| Honda Civic | 33 | -310,489 PKR |
| Honda City | 28 | -129,560 PKR |

All three fitted regression lines demonstrate a negative relationship between mileage and advertised price.

Honda Civic has the steepest negative fitted slope among the three examined models.

These estimates describe mileage-price associations within the historical sample. They do not isolate the effects of mileage from vehicle age, condition, variant, or other confounding factors.

---

## Key Findings

| Area | Finding |
|---|---|
| Data Collection | 529 distinct listing IDs were collected from 16 search pages. |
| Engine Capacity | Strongest positive numerical correlation with price in the examined sample. |
| Vehicle Age | Negatively associated with advertised price. |
| Mileage | Higher mileage is generally associated with lower prices. |
| Optimization | Training MSE decreased by approximately 83.5%. |
| Predictive Performance | Test RMSE improved by approximately 41.8% over the mean-price baseline. |
| Model Limitations | Six test predictions were negative, indicating a need for improved modeling constraints. |

---

## Technologies Used

| Technology | Application |
|---|---|
| Python | Data collection, analysis, and model implementation |
| NumPy | Matrix operations, gradient descent, and evaluation metrics |
| Pandas | Data cleaning, feature engineering, and aggregation |
| Matplotlib | Statistical and machine learning visualizations |
| urllib | HTTP requests and webpage retrieval |
| lxml | HTML parsing and data extraction |
| PyQt5 | Collection monitoring and evidence capture |
| Jupyter Notebook | Interactive experimentation and documentation |
| CSV | Structured dataset storage |
| JSON | Collection logs and analytical results |

---

## Project Structure

```text
PakWheels-Car-Price-Prediction/
│
├── data/
│   ├── collection_log.json
│   └── pakwheels_cars.csv
│
├── evidence/
│   ├── 01_parse.png
│   ├── 02_deduplicate.png
│   └── 03_export.png
│
├── figures/
│   ├── q2_actual_predicted.png
│   ├── q2_feature_scatter.png
│   ├── q2_loss.png
│   └── q2_three_models.png
│
├── results/
│   ├── car_sample_15.csv
│   ├── cleaned_cars.csv
│   ├── q2_summary.json
│   └── test_predictions.csv
│
├── analysis.py
├── car_price_analysis.ipynb
├── collect_pakwheels.py
├── requirements.txt
├── .gitignore
└── README.md
```

| File / Directory | Description |
|---|---|
| [`data/`](./data/) | Historical dataset and collection logs |
| [`evidence/`](./evidence/) | Web scraping and verification screenshots |
| [`figures/`](./figures/) | Statistical and machine learning visualizations |
| [`results/`](./results/) | Saved model predictions and evaluation metrics |
| [`analysis.py`](./analysis.py) | Complete preprocessing and regression workflow |
| [`car_price_analysis.ipynb`](./car_price_analysis.ipynb) | Interactive Jupyter Notebook |
| [`collect_pakwheels.py`](./collect_pakwheels.py) | Original web scraping implementation |
| [`requirements.txt`](./requirements.txt) | Required Python dependencies |

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/m-ibraheem-isb/PakWheels-Car-Price-Prediction.git
```

```bash
cd PakWheels-Car-Price-Prediction
```

### 2. Install Dependencies

Python 3.10 or later is recommended.

```bash
pip install -r requirements.txt
```

### 3. Run the Analysis

```bash
python analysis.py
```

The saved historical dataset is sufficient to reproduce the analysis. Collecting new data is not required.

### 4. Run Using JupyterLab

```bash
jupyter lab
```

Open:

```text
car_price_analysis.ipynb
```

Execute the notebook cells sequentially to reproduce the data preprocessing, visualizations, regression training, and model evaluation.

### Optional: Collect New Data

The original collection script can be executed in a desktop environment with graphical support, provided collection is permitted by the website.

```bash
python collect_pakwheels.py new_collection --start 1 --step 2 --target 515
```

The output directory must not already exist.

The script exports newly collected listings separately without overwriting the historical dataset.

Live collection has not been retested after packaging and may require updates if the website's HTML structure changes.

---

## Results and Documentation

<div align="center">

[![Notebook](https://img.shields.io/badge/View-Jupyter_Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](./car_price_analysis.ipynb)

[![Figures](https://img.shields.io/badge/View-All_Figures-3776AB?style=for-the-badge)](./figures/)

[![Results](https://img.shields.io/badge/View-Model_Results-2EA44F?style=for-the-badge)](./results/)

[![Metrics](https://img.shields.io/badge/View-Evaluation_Metrics-orange?style=for-the-badge)](./results/q2_summary.json)

</div>

---

## Engineering Challenges

The project involved several practical data science and machine learning challenges:

- Extracting structured information from real-world HTML pages.
- Identifying duplicate advertisements.
- Handling inconsistent or incomplete vehicle information.
- Combining numerical and categorical features.
- Preventing preprocessing-related data leakage.
- Implementing gradient descent using matrix operations.
- Selecting an appropriate learning rate.
- Evaluating model generalization on unseen data.
- Identifying unrealistic price predictions.

---

## Limitations

- The dataset contains advertised prices rather than confirmed sale prices.
- Distinct listing IDs do not guarantee distinct physical vehicles.
- The dataset represents a limited historical sample rather than the entire Pakistani used-car market.
- Vehicle condition, accident history, location, and detailed variants are not explicitly modeled.
- The linear regression model may not capture complex nonlinear pricing relationships.
- Six test predictions were negative.
- Model performance is evaluated using a single train-test split.
- The scraper depends on the website's HTML structure.
- The model is an educational implementation and is not intended for commercial vehicle valuation.

---

## Future Scope

- Ridge and Lasso regression.
- Polynomial regression.
- Random Forest and Gradient Boosting models.
- Cross-validation and hyperparameter optimization.
- Logarithmic price transformation.
- Additional vehicle condition and location features.
- Larger and more representative datasets.
- Nonnegative price prediction strategies.
- Interactive vehicle price prediction application.
- Comparison between manual and library-based regression implementations.

---

## Learning Outcomes

This project provided practical experience in:

- Automated web data collection.
- Real-world dataset preprocessing.
- Exploratory data analysis.
- Feature engineering and categorical encoding.
- Linear algebra applications in machine learning.
- Gradient-based numerical optimization.
- Implementing machine learning algorithms from scratch.
- Statistical model evaluation.
- Reproducible data science workflows.

The project connects mathematical machine learning fundamentals with practical implementation using real-world data.

---

## Data Usage and Ethics

The dataset was collected for educational analysis.

PakWheels is the original source of the vehicle advertisements. This project is independent and is not affiliated with or endorsed by PakWheels.

Before collecting additional data, users should review the website's terms, robots rules, and applicable permissions.

Data redistribution permissions should be verified before publishing the collected dataset or row-level analytical results in a public repository.

---

## Academic Context

| | |
|---|---|
| University | FAST-NUCES Islamabad |
| Degree | BS Artificial Intelligence |
| Course | Programming for AI |
| Year | 2026 |
| Domain | Machine Learning, Data Science and Web Scraping |

---

## Author

**Muhammad Ibrahim Raja**

BS Artificial Intelligence  
FAST-NUCES Islamabad

[![GitHub](https://img.shields.io/badge/GitHub-m--ibraheem--isb-181717?style=for-the-badge&logo=github)](https://github.com/m-ibraheem-isb)

---

## Acknowledgements

- PakWheels for the original vehicle listing data.
- NumPy and Pandas for numerical computing and data analysis.
- Matplotlib for statistical visualization.
- Programming for AI course instructors at FAST-NUCES Islamabad.

---

<div align="center">

**From Real-World Data to Predictive Intelligence.**

</div>
