import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import GridSearchCV
import joblib
import os

class HousePriceModel:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        self.feature_columns = None
        self.one_hot_columns = None
        
    def load_and_preprocess_data(self, data_path):
        """Load and preprocess data using your existing code logic"""
        # Load the data
        data = pd.read_csv(data_path)
        print("Original data shape:", data.shape)
        
        # Drop rows with missing values
        data.dropna(inplace=True)
        print("Data shape after dropping NAs:", data.shape)
        
        return data
    
    def preprocess_features(self, data, is_training=True):
        """Apply the same preprocessing as in your index.py"""
        # Create a copy to avoid modifying original data
        processed_data = data.copy()
        
        # Apply log transformations
        processed_data['total_rooms'] = np.log(processed_data['total_rooms'] + 1)
        processed_data['total_bedrooms'] = np.log(processed_data['total_bedrooms'] + 1)
        processed_data['population'] = np.log(processed_data['population'] + 1)
        processed_data['households'] = np.log(processed_data['households'] + 1)
        
        # One-hot encoding for ocean_proximity
        if is_training:
            # For training, create dummies and store column names
            ocean_dummies = pd.get_dummies(processed_data['ocean_proximity'], drop_first=True)
            self.one_hot_columns = ocean_dummies.columns.tolist()
            processed_data = pd.concat([processed_data, ocean_dummies], axis=1)
        else:
            # For prediction, use stored column names
            ocean_dummies = pd.get_dummies(processed_data['ocean_proximity'])
            # Ensure all expected columns are present
            for col in self.one_hot_columns:
                if col not in ocean_dummies.columns:
                    ocean_dummies[col] = 0
            processed_data = pd.concat([processed_data, ocean_dummies[self.one_hot_columns]], axis=1)
        
        # Drop original ocean_proximity column
        processed_data = processed_data.drop(['ocean_proximity'], axis=1)
        
        # Create engineered features
        processed_data['bedroom_ratio'] = processed_data['total_bedrooms'] / processed_data['total_rooms']
        processed_data['household_rooms'] = processed_data['total_rooms'] / processed_data['households']
        
        # Store feature columns for consistency
        if is_training:
            self.feature_columns = processed_data.columns.tolist()
        
        return processed_data
    
    def train(self, data_path=None, data=None):
        """Train the model using your existing pipeline"""
        if data is None and data_path:
            data = self.load_and_preprocess_data(data_path)
        elif data is None:
            raise ValueError("Either data_path or data must be provided")
        
        # Separate features and target
        X = data.drop(['median_house_value'], axis=1)
        y = data['median_house_value']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Preprocess training data
        train_data = X_train.join(y_train)
        processed_train = self.preprocess_features(train_data, is_training=True)
        
        # Prepare features and target
        x_train_final = processed_train.drop(['median_house_value'], axis=1)
        y_train_final = processed_train['median_house_value']
        
        # Scale features
        x_train_scaled = self.scaler.fit_transform(x_train_final)
        
        # Train Random Forest with GridSearch (using your parameters)
        forest = RandomForestRegressor(random_state=42)
        param_grid = {
            'n_estimators': [100, 200, 300],
            'min_samples_split': [2, 4],
            'max_depth': [None, 4, 8]
        }
        
        grid_search = GridSearchCV(
            forest,
            param_grid,
            cv=5,
            scoring='neg_mean_squared_error',
            return_train_score=True,
            n_jobs=-1
        )
        
        print("Training model with GridSearchCV...")
        grid_search.fit(x_train_scaled, y_train_final)
        
        self.model = grid_search.best_estimator_
        self.is_trained = True
        
        # Evaluate on test set
        test_data = X_test.join(y_test)
        processed_test = self.preprocess_features(test_data, is_training=False)
        x_test_final = processed_test.drop(['median_house_value'], axis=1)
        y_test_final = processed_test['median_house_value']
        
        x_test_scaled = self.scaler.transform(x_test_final)
        test_score = self.model.score(x_test_scaled, y_test_final)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Test R² Score: {test_score:.4f}")
        
        return {
            'best_params': grid_search.best_params_,
            'test_r2_score': test_score,
            'feature_columns': self.feature_columns
        }
    
    def predict_single(self, features_dict):
        """Predict price for a single house instance"""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Convert input dictionary to DataFrame with correct column order
        input_df = pd.DataFrame([features_dict])
        
        # Ensure all required columns are present
        missing_cols = set(self.feature_columns) - set(input_df.columns)
        if missing_cols:
            raise ValueError(f"Missing features: {missing_cols}")
        
        # Reorder columns to match training data
        input_df = input_df[self.feature_columns]
        
        # Preprocess the input
        processed_input = self.preprocess_features(input_df, is_training=False)
        
        # Scale features
        input_scaled = self.scaler.transform(processed_input)
        
        # Make prediction
        prediction = self.model.predict(input_scaled)[0]
        
        return float(prediction)
    
    def save_model(self, filepath):
        """Save the trained model, scaler, and feature information"""
        if not self.is_trained:
            raise ValueError("No trained model to save")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'one_hot_columns': self.one_hot_columns,
            'is_trained': self.is_trained
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a trained model, scaler, and feature information"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_columns = model_data['feature_columns']
        self.one_hot_columns = model_data['one_hot_columns']
        self.is_trained = model_data['is_trained']
        
        print("Model loaded successfully")