import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import GridSearchCV

# Load the data
# NOTE: The path "E:\ML_Projects\House_price_prediction\housing.csv" is specific to your local machine. 
# Make sure the file exists at this location when you run the script.
data = pd.read_csv("E:\ML_Projects\House_price_prediction\housing.csv") 

print("Original data shape:", data.shape)
print(data.head())
print("\n--- data.info() before dropna ---")
print(data.info())

# Drop rows with missing values
data.dropna(inplace=True)
print("\n--- data.info() after dropna ---")
print(data.info())
print("Data shape after dropping NAs:", data.shape)

# Separate features (X) and target (y)
X = data.drop(['median_house_value'], axis=1)
y = data['median_house_value']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42 # Added random_state for reproducibility
)

# Combine X_train and y_train for combined preprocessing/analysis
train_data = X_train.join(y_train)
print("\n--- Training Data Head ---")
print(train_data.head())

# Display histograms of training data features
print("\nDisplaying histograms for training data (close the plot to continue script execution)...")
train_data.hist(figsize=(15, 8))
plt.show()

# --- Preprocessing and Feature Engineering (Training Data) ---

# Handling 'ocean_proximity' for correlation heatmap (using LabelEncoder for initial exploration)
train_encoded = train_data.copy()
for col in train_encoded.select_dtypes(include=['object']).columns:
    train_encoded[col] = LabelEncoder().fit_transform(train_encoded[col])

print("\nDisplaying correlation heatmap of encoded training data (close the plot to continue script execution)...")
plt.figure(figsize=(12, 8))
sns.heatmap(train_encoded.corr(), annot=True, cmap="YlGnBu")
plt.show()

# Apply log transformation to skewed features in training data
train_data['total_rooms'] = np.log(train_data['total_rooms'] + 1)
train_data['total_bedrooms'] = np.log(train_data['total_bedrooms'] + 1)
train_data['population'] = np.log(train_data['population'] + 1)
train_data['households'] = np.log(train_data['households'] + 1)

print("\nDisplaying histograms of log-transformed features (close the plot to continue script execution)...")
train_data.hist(figsize=(15, 8))
plt.show()

print("\nValue counts for ocean_proximity in training data:")
print(train_data.ocean_proximity.value_counts())

# One-hot encoding for 'ocean_proximity'
train_data = train_data.join(pd.get_dummies(train_data.ocean_proximity, drop_first=True)).drop(['ocean_proximity'], axis=1)
print("\nTraining data head after one-hot encoding:")
print(train_data.head())

print("\nDisplaying correlation heatmap after one-hot encoding (close the plot to continue script execution)...")
plt.figure(figsize=(12, 8))
sns.heatmap(train_data.corr(), annot=True, cmap="YlGnBu")
plt.show()

print("\nDisplaying geographical scatter plot (close the plot to continue script execution)...")
plt.figure(figsize=(15, 8))
sns.scatterplot(x="longitude", y="latitude", hue="median_house_value", data=train_data, palette="coolwarm")
plt.show()

# Create new engineered features
train_data['bedroom_ratio'] = train_data['total_bedrooms'] / train_data['total_rooms']
train_data['household_rooms'] = train_data['total_rooms'] / train_data['households']

print("\nDisplaying correlation heatmap after adding engineered features (close the plot to continue script execution)...")
plt.figure(figsize=(12, 8))
sns.heatmap(train_data.corr(), annot=True, cmap="YlGnBu")
plt.show()

# Separate features and target from preprocessed training data
x_train, y_train = train_data.drop(['median_house_value'], axis=1), train_data['median_house_value']

# --- Preprocessing and Feature Engineering (Testing Data) ---

# Apply same transformations to test data
test_data = X_test.join(y_test)
test_data['total_rooms'] = np.log(test_data['total_rooms'] + 1)
test_data['total_bedrooms'] = np.log(test_data['total_bedrooms'] + 1)
test_data['population'] = np.log(test_data['population'] + 1)
test_data['households'] = np.log(test_data['households'] + 1)

# Use get_dummies with same columns as training to ensure consistency
train_cols_when_dummies = pd.get_dummies(X_train['ocean_proximity']).columns 
test_dummies = pd.get_dummies(test_data.ocean_proximity)
# Reindex test dummies to match train columns and fill missing with 0 (if any category is missing in test)
test_dummies = test_dummies.reindex(columns=train_cols_when_dummies, fill_value=0)
test_data = test_data.join(test_dummies.drop(['<1H OCEAN'], axis=1)).drop(['ocean_proximity'], axis=1) # Assuming '<1H OCEAN' was dropped in train set based on user code

test_data['bedroom_ratio'] = test_data['total_bedrooms'] / test_data['total_rooms']
test_data['household_rooms'] = test_data['total_rooms'] / test_data['households']

x_test, y_test = test_data.drop(['median_house_value'], axis=1), test_data['median_house_value']

# --- Scaling Numerical Features ---

# Select numerical columns for scaling
# Note: One-hot encoded columns are numerical, so select all columns in x_train/x_test
x_train_num = x_train.select_dtypes(include=['number']) 
x_test_num = x_test.select_dtypes(include=['number'])

scaler = StandardScaler()
# Fit and transform training data, transform test data
x_train_s = scaler.fit_transform(x_train_num)
x_test_s = scaler.transform(x_test_num)

# --- Model Training and Evaluation ---

# Linear Regression
reg = LinearRegression()
reg.fit(x_train_s, y_train)
print("\n--- Linear Regression Results ---")
print("Linear Regression Score (R^2) on Test Set:", reg.score(x_test_s, y_test))

# Random Forest Regressor (Basic)
forest = RandomForestRegressor(random_state=42)
forest.fit(x_train_s, y_train)
print("\n--- Basic Random Forest Results ---")
print("Basic Random Forest Score (R^2) on Test Set:", forest.score(x_test_s, y_test))

# Random Forest Regressor (Hyperparameter Tuning with GridSearchCV)
forest = RandomForestRegressor(random_state=42)
param_grid = {
    'n_estimators': [100, 200, 300],
    # 'max_features': [8, 12, 20], # max_features is commented in original code
    'min_samples_split': [2, 4],
    'max_depth': [None, 4, 8]
}

grid_search = GridSearchCV(
    forest,
    param_grid,
    cv=5,
    scoring='neg_mean_squared_error',
    return_train_score=True,
    n_jobs=-1 # Use all available cores
)

print("\n--- Starting GridSearchCV for Random Forest ---")
grid_search.fit(x_train_s, y_train)

print("\n--- GridSearchCV Results ---")
print("Best Parameters found:", grid_search.best_params_)
best_forest = grid_search.best_estimator_
print("Best Estimator:", best_forest)

# Evaluate the best model from GridSearch
best_forest_score = best_forest.score(x_test_s, y_test)
print("Best Random Forest Score (R^2) on Test Set:", best_forest_score)

