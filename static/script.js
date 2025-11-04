// API base URL
const API_BASE = 'http://localhost:5000';

// DOM Elements
const statusElement = document.getElementById('status');
const modelInfoElement = document.getElementById('model-info');
const modelDetailsElement = document.getElementById('model-details');
const predictionForm = document.getElementById('prediction-form');
const predictBtn = document.getElementById('predict-btn');
const resultsSection = document.getElementById('results-section');
const predictionResult = document.getElementById('prediction-result');
const predictedPriceElement = document.getElementById('predicted-price');
const predictionDetailsElement = document.getElementById('prediction-details');
const errorSection = document.getElementById('error-section');
const errorMessageElement = document.getElementById('error-message');

// Sample data
const sampleData = {
    sample1: {
        longitude: -122.23,
        latitude: 37.88,
        housing_median_age: 41,
        total_rooms: 880,
        total_bedrooms: 129,
        population: 322,
        households: 126,
        median_income: 8.3252,
        ocean_proximity: 'NEAR BAY'
    },
    sample2: {
        longitude: -121.50,
        latitude: 38.50,
        housing_median_age: 25,
        total_rooms: 1500,
        total_bedrooms: 300,
        population: 800,
        households: 280,
        median_income: 5.0000,
        ocean_proximity: 'INLAND'
    },
    sample3: {
        longitude: -118.50,
        latitude: 34.00,
        housing_median_age: 15,
        total_rooms: 2200,
        total_bedrooms: 400,
        population: 1200,
        households: 400,
        median_income: 10.0000,
        ocean_proximity: 'NEAR OCEAN'
    }
};

// Initialize the application
document.addEventListener('DOMContentLoaded', function() {
    checkAPIStatus();
    setupEventListeners();
});

function setupEventListeners() {
    predictionForm.addEventListener('submit', handlePrediction);
}

// Check API status and model information
async function checkAPIStatus() {
    try {
        setStatus('Checking API status...', 'loading');
        
        const healthResponse = await fetch(`${API_BASE}/health`);
        const healthData = await healthResponse.json();
        
        if (healthResponse.ok && healthData.status === 'healthy') {
            setStatus('API is running and healthy', 'success');
            
            // Get model information
            const modelResponse = await fetch(`${API_BASE}/model-info`);
            if (modelResponse.ok) {
                const modelData = await modelResponse.json();
                displayModelInfo(modelData);
            } else {
                setStatus('API is running but model is not trained', 'error');
            }
        } else {
            setStatus('API is not responding properly', 'error');
        }
    } catch (error) {
        setStatus(`Cannot connect to API: ${error.message}`, 'error');
        console.error('Status check error:', error);
    }
}

function setStatus(message, type) {
    statusElement.textContent = message;
    statusElement.className = `status-${type}`;
}

function displayModelInfo(modelData) {
    modelInfoElement.classList.remove('hidden');
    
    const featuresList = modelData.features_required.map(feature => 
        `<li>${feature}</li>`
    ).join('');
    
    modelDetailsElement.innerHTML = `
        <div class="model-details">
            <p><strong>Model Type:</strong> ${modelData.model_type}</p>
            <p><strong>Required Features:</strong></p>
            <ul>${featuresList}</ul>
            ${modelData.one_hot_encoded_features ? `
                <p><strong>Ocean Proximity Options:</strong> ${modelData.one_hot_encoded_features.join(', ')}</p>
            ` : ''}
        </div>
    `;
}

// Handle prediction form submission
async function handlePrediction(event) {
    event.preventDefault();
    
    try {
        setLoadingState(true);
        hideError();
        hideResults();
        
        const formData = new FormData(predictionForm);
        const houseData = {
            longitude: parseFloat(formData.get('longitude')),
            latitude: parseFloat(formData.get('latitude')),
            housing_median_age: parseInt(formData.get('housing_median_age')),
            total_rooms: parseInt(formData.get('total_rooms')),
            total_bedrooms: parseInt(formData.get('total_bedrooms')),
            population: parseInt(formData.get('population')),
            households: parseInt(formData.get('households')),
            median_income: parseFloat(formData.get('median_income')),
            ocean_proximity: formData.get('ocean_proximity')
        };
        
        const response = await fetch(`${API_BASE}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(houseData)
        });
        
        const result = await response.json();
        
        if (response.ok) {
            displayPredictionResult(result, houseData);
        } else {
            displayError(result.error || 'Prediction failed');
        }
    } catch (error) {
        displayError(`Network error: ${error.message}`);
    } finally {
        setLoadingState(false);
    }
}

function displayPredictionResult(result, inputData) {
    const price = new Intl.NumberFormat('en-US', {
        style: 'currency',
        currency: 'USD',
        minimumFractionDigits: 0,
        maximumFractionDigits: 0
    }).format(result.predicted_median_house_value);
    
    predictedPriceElement.textContent = price;
    
    // Create details HTML
    const detailsHtml = `
        <h3>Input Features:</h3>
        <div class="feature-grid">
            <div><strong>Location:</strong> ${inputData.longitude}, ${inputData.latitude}</div>
            <div><strong>Age:</strong> ${inputData.housing_median_age} years</div>
            <div><strong>Rooms:</strong> ${inputData.total_rooms.toLocaleString()}</div>
            <div><strong>Bedrooms:</strong> ${inputData.total_bedrooms.toLocaleString()}</div>
            <div><strong>Population:</strong> ${inputData.population.toLocaleString()}</div>
            <div><strong>Households:</strong> ${inputData.households.toLocaleString()}</div>
            <div><strong>Income:</strong> $${inputData.median_income.toFixed(4)}</div>
            <div><strong>Ocean Proximity:</strong> ${inputData.ocean_proximity}</div>
        </div>
    `;
    
    predictionDetailsElement.innerHTML = detailsHtml;
    resultsSection.classList.remove('hidden');
    
    // Scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth' });
}

function displayError(message) {
    errorMessageElement.textContent = message;
    errorSection.classList.remove('hidden');
    errorSection.scrollIntoView({ behavior: 'smooth' });
}

function hideError() {
    errorSection.classList.add('hidden');
}

function hideResults() {
    resultsSection.classList.add('hidden');
}

function setLoadingState(isLoading) {
    if (isLoading) {
        predictBtn.disabled = true;
        predictBtn.textContent = 'Predicting...';
        predictionForm.classList.add('loading');
    } else {
        predictBtn.disabled = false;
        predictBtn.textContent = 'Predict Price';
        predictionForm.classList.remove('loading');
    }
}

// Load sample data into form
function loadSample(sampleKey) {
    const sample = sampleData[sampleKey];
    
    if (!sample) return;
    
    // Fill form with sample data
    Object.keys(sample).forEach(key => {
        const element = document.getElementById(key);
        if (element) {
            element.value = sample[key];
        }
    });
    
    // Clear previous results and errors
    hideResults();
    hideError();
    
    // Scroll to form
    predictionForm.scrollIntoView({ behavior: 'smooth' });
    
    // Show notification
    showNotification('Sample data loaded! Fill in any missing values and click "Predict Price"');
}

function showNotification(message) {
    // Create notification element
    const notification = document.createElement('div');
    notification.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        background: #48bb78;
        color: white;
        padding: 15px 20px;
        border-radius: 8px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        z-index: 1000;
        transition: transform 0.3s ease;
    `;
    notification.textContent = message;
    
    document.body.appendChild(notification);
    
    // Remove after 3 seconds
    setTimeout(() => {
        notification.style.transform = 'translateX(100%)';
        setTimeout(() => {
            document.body.removeChild(notification);
        }, 300);
    }, 3000);
}

// Add some basic input validation
document.querySelectorAll('input[type="number"]').forEach(input => {
    input.addEventListener('blur', function() {
        const min = parseFloat(this.min);
        const max = parseFloat(this.max);
        const value = parseFloat(this.value);
        
        if (!isNaN(min) && value < min) {
            this.value = min;
        }
        
        if (!isNaN(max) && value > max) {
            this.value = max;
        }
    });
});