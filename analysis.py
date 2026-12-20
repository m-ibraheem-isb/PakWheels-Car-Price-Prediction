# %% [markdown]
# Used Car Price Prediction
#
# The input is a snapshot of PakWheels advertisements collected with an AI-assisted Python scraper.
# Run all cells from the folder containing data and figures.

# %% [markdown]
# Step 1 - Import libraries and load data
# Pandas handles tables, NumPy handles calculations, and Matplotlib draws graphs.
# Prices in the CSV are already in PKR. One lakh equals 100000 PKR.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import json

plt.style.use('default')
Path('figures').mkdir(exist_ok=True)
Path('results').mkdir(exist_ok=True)
df = pd.read_csv('data/pakwheels_cars.csv')
raw_count = len(df)
print('Original shape:', df.shape)
print('Missing values:')
print(df.isnull().sum())
print(df[['manufacturer', 'model', 'year', 'mileage', 'engine_cc', 'price']].head())

# %% [markdown]
# Step 2 - Clean data and select features
# A listing ID identifies one advertisement. Repeated advertisements are removed.
# Different ads could still describe the same physical car; this cannot be verified.
# Age represents depreciation, mileage represents use, and engine size represents
# vehicle size/power. Manufacturer/model identify the car type. Fuel and transmission
# can also affect the advertised price. URLs and IDs are not used as model features.
# We use age instead of year in the model because both contain the same information.

# %%
df = df.drop_duplicates(subset='listing_id')
required = ['year', 'mileage', 'engine_cc', 'manufacturer', 'model',
            'fuel', 'transmission', 'price']
for column in ['year', 'mileage', 'engine_cc', 'price']:
    df[column] = pd.to_numeric(df[column], errors='coerce')
df = df.dropna(subset=required)
df = df[(df['price'] > 0) & (df['mileage'] >= 0) & (df['engine_cc'] > 0)]
df = df[(df['year'] >= 1950) & (df['year'] <= 2026)].copy()
df['car_age'] = 2026 - df['year']
df['car_model'] = df['manufacturer'] + ' ' + df['model']
df['price_lakh'] = df['price'] / 100000
df = df.reset_index(drop=True)
if len(df) < 500:
    raise ValueError('At least 500 valid unique listings are required.')
df.to_csv('results/cleaned_cars.csv', index=False)
df.head(15).to_csv('results/car_sample_15.csv', index=False)
print('Cleaned listings:', len(df))
print('Removed listings:', raw_count - len(df))
print('Different car models:', df['car_model'].nunique())

# %% [markdown]
# Step 3 - Plot numerical features against price
# Each dot is one listing. These plots show associations, not proof of causation.

# %%
numeric_plots = ['year', 'car_age', 'mileage', 'engine_cc']
labels = ['Manufacturing year', 'Car age (years)', 'Mileage (km)', 'Engine capacity (cc)']
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for ax, column, label in zip(axes.flat, numeric_plots, labels):
    ax.scatter(df[column], df['price_lakh'], s=13, color='royalblue', alpha=0.5)
    ax.set_xlabel(label)
    ax.set_ylabel('Price (lakh PKR)')
    ax.set_title(label + ' vs price')
fig.tight_layout()
fig.savefig('figures/q2_feature_scatter.png', dpi=180)
plt.show()
print('Correlations with price:')
correlations = df[numeric_plots + ['price_lakh']].corr()['price_lakh'].drop('price_lakh')
print(correlations.round(3))

# %% [markdown]
# Step 4 - Split into training and testing data
# Shuffle with a fixed seed, then use 80 percent for training and 20 percent for testing.
# Fit all scaling values and category columns on training data only.
# get_dummies makes one 0/1 column per category. Test columns are aligned to training
# columns. A category found only in the test data has no learned category effect.

# %%
shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
split = int(0.8 * len(shuffled))
train = shuffled.iloc[:split].copy()
test = shuffled.iloc[split:].copy()
numeric = ['car_age', 'mileage', 'engine_cc']
categories = ['car_model', 'fuel', 'transmission']
train_mean = train[numeric].mean()
train_std = train[numeric].std(ddof=0).replace(0, 1)
X_train_num = (train[numeric] - train_mean) / train_std
X_test_num = (test[numeric] - train_mean) / train_std
X_train_cat = pd.get_dummies(train[categories], dtype=float)
X_test_cat = pd.get_dummies(test[categories], dtype=float)
X_test_cat = X_test_cat.reindex(columns=X_train_cat.columns, fill_value=0)
X_train = pd.concat([X_train_num, X_train_cat], axis=1).to_numpy(dtype=float)
X_test = pd.concat([X_test_num, X_test_cat], axis=1).to_numpy(dtype=float)
y_train = train['price_lakh'].to_numpy()
y_test = test['price_lakh'].to_numpy()
print('Training rows:', len(train))
print('Testing rows:', len(test))
print('Input features after encoding:', X_train.shape[1])

# %% [markdown]
# Step 5 - Linear regression using gradient descent from scratch
# Prediction: y_hat = X @ weights + bias. The @ sign multiplies a matrix and a vector.
# MSE = sum((prediction - actual)^2) / n.
# Weight gradient = (2/n) * X.T @ error; bias gradient = 2 * mean(error).
# Subtract learning_rate times each gradient to reduce the error.
# Scaling numerical inputs helps gradient descent converge. No sklearn is used.

# %%
def gradient_descent(X, y, learning_rate=0.01, iterations=20000):
    weights = np.zeros(X.shape[1])
    bias = np.mean(y)
    losses = []
    n = len(y)
    for i in range(iterations):
        predicted = X @ weights + bias
        error = predicted - y
        losses.append(np.mean(error ** 2))
        dw = (2 / n) * (X.T @ error)
        db = 2 * np.mean(error)
        weights = weights - learning_rate * dw
        bias = bias - learning_rate * db
    losses.append(np.mean((X @ weights + bias - y) ** 2))
    return weights, bias, losses

weights, bias, losses = gradient_descent(X_train, y_train)
print('Initial training MSE:', round(losses[0], 4))
print('Final training MSE:', round(losses[-1], 4))
plt.figure(figsize=(7, 4))
plt.plot(range(len(losses)), losses, color='navy')
plt.xlabel('Gradient descent updates')
plt.ylabel('Training MSE (lakh PKR squared)')
plt.title('Training loss')
plt.tight_layout()
plt.savefig('figures/q2_loss.png', dpi=180)
plt.show()

# %% [markdown]
# Step 6 - Calculate test metrics manually
# RMSE = square root of mean((actual - predicted)^2).
# R squared = 1 - sum((actual - predicted)^2) / sum((actual - mean(actual))^2).
# Lower RMSE is better. R squared can be negative if predictions are poor.
# The training mean is also evaluated as a simple baseline on the same test set.

# %%
y_pred = X_test @ weights + bias
mse = np.mean((y_test - y_pred) ** 2)
rmse_lakh = np.sqrt(mse)
rmse_pkr = rmse_lakh * 100000
ss_res = np.sum((y_test - y_pred) ** 2)
ss_total = np.sum((y_test - np.mean(y_test)) ** 2)
r2 = 1 - ss_res / ss_total if ss_total > 0 else float('nan')
baseline_rmse = np.sqrt(np.mean((y_test - np.mean(y_train)) ** 2))
print(f'Test RMSE: {rmse_lakh:.3f} lakh PKR ({rmse_pkr:,.0f} PKR)')
print(f'Test R squared: {r2:.4f}')
print(f'Training mean baseline RMSE: {baseline_rmse:.3f} lakh PKR')
predictions = test[['listing_id', 'car_model', 'price']].copy()
predictions['predicted_price_pkr'] = y_pred * 100000
predictions.to_csv('results/test_predictions.csv', index=False)
plt.figure(figsize=(6, 5))
plt.scatter(y_test, y_pred, color='royalblue', s=20, alpha=0.6, label='Test listings')
limits = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
plt.plot(limits, limits, 'r--', label='Perfect prediction')
plt.xlabel('Actual price (lakh PKR)')
plt.ylabel('Predicted price (lakh PKR)')
plt.title('Actual vs predicted test prices')
plt.legend()
plt.tight_layout()
plt.savefig('figures/q2_actual_predicted.png', dpi=180)
plt.show()

# %% [markdown]
# Step 7 - Mileage regression lines for three car models
# Fit three additional simple regressions using only mileage and training rows.
# These illustrate each model's mileage-price association. They are separate from
# the main multiple regression. Age, variant and condition can also affect the lines.

# %%
selected_models = train['car_model'].value_counts().head(3).index
line_results = []
plt.figure(figsize=(9, 5))
for model_name, marker, line_style, colour in zip(
        selected_models, ['o', 's', '^'], ['-', '--', ':'], ['blue', 'red', 'green']):
    group = train[train['car_model'] == model_name]
    mileage_mean = group['mileage'].mean()
    mileage_std = group['mileage'].std(ddof=0)
    if mileage_std == 0:
        raise ValueError('A selected model needs more than one mileage value.')
    x = ((group['mileage'] - mileage_mean) / mileage_std).to_numpy().reshape(-1, 1)
    y = group['price_lakh'].to_numpy()
    w, b, group_loss = gradient_descent(x, y, iterations=3000)
    grid = np.linspace(group['mileage'].min(), group['mileage'].max(), 100)
    line = ((grid - mileage_mean) / mileage_std) * w[0] + b
    plt.scatter(group['mileage'], y, s=15, marker=marker,
                facecolors='none', edgecolors=colour, alpha=0.5)
    plt.plot(grid, line, color=colour, linestyle=line_style, label=model_name)
    slope = float(w[0] / mileage_std)
    line_results.append({'model': model_name, 'rows': len(group),
                         'slope_lakh_per_km': slope})
plt.xlabel('Mileage (km)')
plt.ylabel('Price (lakh PKR)')
plt.title('Mileage regression for three models using training data')
plt.legend()
plt.tight_layout()
plt.savefig('figures/q2_three_models.png', dpi=180)
plt.show()
print(pd.DataFrame(line_results).to_string(index=False))

# %% [markdown]
# Step 8 - Summary of findings
# The next cell prints findings from the real run. A large error means the model
# needs improvement. Listings are asking prices, rather than confirmed sale prices.
# This recent-listing sample is not a random sample of all cars in Pakistan.

# %%
summary = {
    'raw_rows': raw_count, 'cleaned_rows': len(df), 'train_rows': len(train),
    'test_rows': len(test), 'input_features': X_train.shape[1],
    'initial_mse': float(losses[0]), 'final_mse': float(losses[-1]),
    'rmse_lakh': float(rmse_lakh), 'rmse_pkr': float(rmse_pkr), 'r2': float(r2),
    'baseline_rmse_lakh': float(baseline_rmse),
    'correlations': {k: float(v) for k, v in correlations.items()},
    'model_lines': line_results,
    'negative_predictions': int(np.sum(y_pred < 0))
}
with open('results/q2_summary.json', 'w') as file:
    json.dump(summary, file, indent=2)
print(f'The dataset contains {len(df)} cleaned unique listings.')
print(f'The training loss decreased from {losses[0]:.3f} to {losses[-1]:.3f}.')
print(f'Test RMSE is {rmse_lakh:.3f} lakh PKR and R squared is {r2:.4f}.')
print('Model beats the training-mean baseline:', rmse_lakh < baseline_rmse)
print('Negative predictions:', int(np.sum(y_pred < 0)))
for item in line_results:
    direction = 'increases' if item['slope_lakh_per_km'] > 0 else 'decreases'
    print(item['model'] + ': fitted price ' + direction + ' with mileage.')

# %% [markdown]
# References and additional functions
# Class notebooks: pandas (1).ipynb and 09 - ML & Linear Regression (1).ipynb.
# Data source: https://www.pakwheels.com/used-cars/search/-/
# Pandas get_dummies: https://pandas.pydata.org/docs/reference/api/pandas.get_dummies.html
# NumPy matrix multiplication: https://numpy.org/doc/stable/reference/generated/numpy.matmul.html
# Additional functions are used for category encoding, reproducible shuffling,
# matrix arithmetic, and saving files. Training and metrics use the formulas above.
