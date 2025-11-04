from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from model import HousePriceModel
import joblib
import os

app = Flask(__name__)
CORS(app)

# Global model instance
house_model = HousePriceModel()

def load_model():
    """Load the trained model if it exists"""
    try:
        if os.path.exists('house_price_model.pkl'):
            house_model.load_model('house_price_model.pkl')
            print("Model loaded successfully")
        else:
            print("No pre-trained model found. Please train the model first.")
    except Exception as e:
        print(f"Error loading model: {str(e)}")

@app.route('/web')
def web_interface():
    """Serve the web interface"""
    return render_template('index.html')

# Also update the home route to redirect to web interface
@app.route('/')
def home():
    return render_template('index.html')  # Change this line

# @app.route('/')
# def home():
#     return jsonify({
#         'message': 'California House Price Predictor API',
#         'status': 'Model loaded' if house_model.is_trained else 'Model not loaded',
#         'endpoints': {
#             '/predict': 'POST - Predict house price',
#             '/train': 'POST - Train the model',
#             '/health': 'GET - API health check',
#             '/model-info': 'GET - Model information'
#         }
#     })

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'model_loaded': house_model.is_trained
    })

@app.route('/model-info', methods=['GET'])
def model_info():
    if not house_model.is_trained:
        return jsonify({'error': 'Model not trained'}), 400
    
    return jsonify({
        'model_type': 'Random Forest Regressor (GridSearchCV optimized)',
        'features_required': house_model.feature_columns,
        'one_hot_encoded_features': house_model.one_hot_columns
    })

@app.route('/predict', methods=['POST'])
def predict_price():
    try:
        if not house_model.is_trained:
            return jsonify({
                'error': 'Model not trained. Please train the model first.'
            }), 503
        
        data = request.get_json()
        
        # Required features based on your dataset
        required_features = [
            'longitude', 'latitude', 'housing_median_age', 
            'total_rooms', 'total_bedrooms', 'population', 
            'households', 'median_income', 'ocean_proximity'
        ]
        
        # Validate required fields
        for feature in required_features:
            if feature not in data:
                return jsonify({
                    'error': f'Missing required feature: {feature}'
                }), 400
        
        # Validate numeric features
        numeric_features = ['longitude', 'latitude', 'housing_median_age', 
                           'total_rooms', 'total_bedrooms', 'population', 
                           'households', 'median_income']
        
        for feature in numeric_features:
            try:
                float(data[feature])
            except (ValueError, TypeError):
                return jsonify({
                    'error': f'Feature {feature} must be numeric'
                }), 400
        
        # Validate ocean_proximity
        valid_ocean_proximity = ['NEAR BAY', '<1H OCEAN', 'INLAND', 'NEAR OCEAN', 'ISLAND']
        if data['ocean_proximity'] not in valid_ocean_proximity:
            return jsonify({
                'error': f'ocean_proximity must be one of: {valid_ocean_proximity}'
            }), 400
        
        # Make prediction
        predicted_price = house_model.predict_single(data)
        
        return jsonify({
            'predicted_median_house_value': round(predicted_price, 2),
            'features_used': data,
            'currency': 'USD'
        })
        
    except Exception as e:
        return jsonify({
            'error': f'Prediction failed: {str(e)}'
        }), 500

@app.route('/train', methods=['POST'])
def train_model():
    try:
        data = request.get_json() or {}
        data_path = data.get('data_path', 'housing.csv')
        
        if not os.path.exists(data_path):
            return jsonify({
                'error': f'Data file not found: {data_path}'
            }), 400
        
        print(f"Training model with data from: {data_path}")
        results = house_model.train(data_path=data_path)
        
        # Save the trained model
        house_model.save_model('house_price_model.pkl')
        
        return jsonify({
            'message': 'Model trained successfully',
            'results': results
        })
        
    except Exception as e:
        return jsonify({
            'error': f'Training failed: {str(e)}'
        }), 500

if __name__ == '__main__':
    # Load model on startup
    load_model()
    
    print("Starting California House Price Predictor API...")
    print("Visit http://localhost:5000 for API information")
    app.run(debug=True, host='0.0.0.0', port=5000)