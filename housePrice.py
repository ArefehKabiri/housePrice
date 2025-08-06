# Arefeh Kabiri

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load data
df = pd.read_csv('F:/DL_sharif_HamidBeigi/CODE/housePrice.csv')

# Convert 'Area' to numeric and drop invalid values
df['Area'] = pd.to_numeric(df['Area'], errors='coerce')
df = df.dropna(subset=['Area'])  # Remove invalid Area values
df = df[(df['Area'] > 20) & (df['Area'] < 500)]  # Filter unrealistic area values

# Drop rows missing critical info
df = df.dropna(subset=['Address'])

# Encode binary categorical features (Yes/No)
binary_cols = ['Parking', 'Warehouse', 'Elevator']
for col in binary_cols:
    df[col] = df[col].map({'True': 1, 'False': 0})

# Replace remaining NaNs in binary columns with 0 (assume No)
df[binary_cols] = df[binary_cols].fillna(0)

# Encode Address (categorical)
df['Address_Encoded'] = LabelEncoder().fit_transform(df['Address'])

# Select features and target
X = df[['Area', 'Room', 'Parking', 'Warehouse', 'Elevator', 'Address_Encoded']]
y = df['Price']

# Ensure all features are numeric
X = X.apply(pd.to_numeric, errors='coerce')

# Drop any rows with NaNs in features or target
mask = X.notna().all(axis=1) & y.notna()
X = X[mask]
y = y[mask]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
print('MSE:', mean_squared_error(y_test, y_pred))
print('R² Score:', r2_score(y_test, y_pred))

# Show feature coefficients
print(pd.DataFrame({'Feature': X.columns, 'Coefficient': model.coef_}))
