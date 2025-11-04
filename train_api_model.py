from model import HousePriceModel
import os

def main():
    """Train and save the model using the API model class"""
    print("Training California House Price Prediction Model...")
    
    # Initialize model
    model = HousePriceModel()
    
    # Train with your dataset
    data_path = "E:\ML_Projects\House_price_prediction\housing.csv"  # Update path if needed
    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}")
        return
    
    results = model.train(data_path=data_path)
    
    # Save the model
    model.save_model('house_price_model.pkl')
    
    print("\nTraining completed!")
    print(f"Best parameters: {results['best_params']}")
    print(f"Test R² Score: {results['test_r2_score']:.4f}")
    
    # Test prediction
    sample_house = {
        'longitude': -122.23,
        'latitude': 37.88,
        'housing_median_age': 41,
        'total_rooms': 880,
        'total_bedrooms': 129,
        'population': 322,
        'households': 126,
        'median_income': 8.3252,
        'ocean_proximity': 'NEAR BAY'
    }
    
    try:
        prediction = model.predict_single(sample_house)
        print(f"\nSample prediction: ${prediction:,.2f}")
    except Exception as e:
        print(f"Sample prediction failed: {e}")

if __name__ == "__main__":
    main()