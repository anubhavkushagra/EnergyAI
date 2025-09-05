import tensorflow as tf
from flask import Flask, request, jsonify
from smart_home_ai_production_final import SmartHomeAI, CustomMSE
from datetime import datetime
import logging
import os
import json
from werkzeug.middleware.proxy_fix import ProxyFix
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_cors import CORS
import numpy as np

# Set environment variables
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)
CORS(app)

# Add rate limiting
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=["200 per day", "50 per hour"],
    storage_uri="memory://"
)

# Initialize the model with custom objects
try:
    if not os.path.exists('saved_model'):
        raise FileNotFoundError("saved_model directory not found")
    
    # Set up GPU memory growth
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logger.info(f"Found {len(gpus)} GPU(s), enabled memory growth")
    
    # Load model metadata
    metadata_path = os.path.join('saved_model', 'training_metadata.json')
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            model_metadata = json.load(f)
    else:
        model_metadata = {"training_date": "unknown", "version": "1.0"}
    
    # Initialize model with mixed precision
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    
    # Load model with custom objects
    custom_objects = {
        'CustomMSE': CustomMSE,
        'custom_mse': tf.keras.losses.mse
    }
    
    with tf.keras.utils.custom_object_scope(custom_objects):
        model = SmartHomeAI(model_path='saved_model')
    logger.info("Model loaded successfully")
    
except Exception as e:
    logger.error(f"Error initializing model: {str(e)}")
    raise

def validate_sensor_data(data):
    """Validate incoming sensor data"""
    required_fields = {'Light1', 'Fan', 'Temp', 'Presence'}
    
    if not isinstance(data, dict):
        raise ValueError("Input must be a JSON object")
    
    if not all(field in data for field in required_fields):
        missing = required_fields - set(data.keys())
        raise ValueError(f"Missing required fields: {missing}")
    
    # Validate data types and ranges
    try:
        data['Light1'] = float(data['Light1'])
        data['Fan'] = float(data['Fan'])
        data['Temp'] = float(data['Temp'])
        
        if not 0 <= data['Light1'] <= 100:
            raise ValueError("Light1 must be between 0 and 100")
        
        if not 0 <= data['Fan'] <= 100:
            raise ValueError("Fan must be between 0 and 100")
        
        if not -10 <= data['Temp'] <= 50:
            raise ValueError("Temperature must be between -10 and 50")
        
        # Handle presence as bool or string
        # Handle presence as 0 or 1
        if isinstance(data['Presence'], str):
            # Convert string to int, accepting '0', '1', '0.0', '1.0'
            try:
                data['Presence'] = int(float(data['Presence']))
            except ValueError:
                raise ValueError("Presence must be 0 or 1")
        elif isinstance(data['Presence'], bool):
            # Convert boolean to int
            data['Presence'] = 1 if data['Presence'] else 0
        else:
            # Handle float or int
            try:
                data['Presence'] = int(float(data['Presence']))
            except (ValueError, TypeError):
                raise ValueError("Presence must be 0 or 1")

        # Final validation check
        if data['Presence'] not in [0, 1]:
            raise ValueError("Presence must be 0 or 1")
        
    except (ValueError, TypeError) as e:
        raise ValueError(f"Invalid data format: {str(e)}")
    
    return data

@app.route('/')
@limiter.exempt
def home():
    """Root endpoint to check API status"""
    return jsonify({
        "status": "online",
        "model_version": model_metadata.get("version", "1.0"),
        "model_training_date": model_metadata.get("training_date", "unknown"),
        "current_time": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        "api_version": "2.0",
        "tensorflow_version": tf.__version__,
        "endpoints": {
            "predict": "/api/v2/predict",
            "health": "/api/v2/health"
        }
    })

@app.route('/api/v2/predict', methods=['POST'])
@limiter.limit("10 per minute")
def predict():
    """
    Get AI recommendations based on sensor data
    
    Expected JSON format:
    {
        "Light1": float (0-100),
        "Fan": float (0-100),
        "Temp": float (-10-50),
        "Presence": bool
    }
    """
    request_time = datetime.utcnow()
    
    try:
        # Get JSON data
        data = request.get_json()
        
        if not data:
            return jsonify({
                "error": "No data provided",
                "timestamp": request_time.strftime("%Y-%m-%d %H:%M:%S")
            }), 400
        
        # Log incoming request
        logger.info(f"Received prediction request with data: {data}")
        
        # Validate and preprocess data
        data = validate_sensor_data(data)
        
        # Get prediction from model
        recommendation = model.generate_smart_response(data)
        
        # Get situation analysis
        situation = model.analyze_situation(data)
        
        # Calculate response time
        processing_time = (datetime.utcnow() - request_time).total_seconds()
        
        # Prepare response
        response = {
            "timestamp": request_time.strftime("%Y-%m-%d %H:%M:%S"),
            "recommendation": recommendation,
            "situation_analysis": situation,
            "metadata": {
                "model_version": model_metadata.get("version", "1.0"),
                "processing_time_seconds": processing_time,
                "input_validation": "passed",
                "sensor_data": data
            }
        }
        
        logger.info(f"Generated recommendation: {recommendation}")
        return jsonify(response)
        
    except ValueError as ve:
        error_response = {
            "error": str(ve),
            "error_type": "ValidationError",
            "timestamp": request_time.strftime("%Y-%m-%d %H:%M:%S")
        }
        logger.error(f"Validation error: {str(ve)}")
        return jsonify(error_response), 400
        
    except Exception as e:
        logger.error(f"Error processing request: {str(e)}")
        error_response = {
            "error": "Internal server error",
            "error_type": "ServerError",
            "timestamp": request_time.strftime("%Y-%m-%d %H:%M:%S")
        }
        return jsonify(error_response), 500

@app.route('/api/v2/health')
@limiter.exempt
def health():
    """Health check endpoint"""
    try:
        # Test model with sample data
        test_data = {
            "Light1": 50.0,
            "Fan": 50.0,
            "Temp": 23.0,
            "Presence": True
        }
        
        # Quick inference test
        model.analyze_situation(test_data)
        model_status = "ready"
        
        # Get memory usage
        memory_usage = {
            "virtual_memory": psutil.virtual_memory()._asdict(),
            "swap_memory": psutil.swap_memory()._asdict()
        }
        
        return jsonify({
            "status": "healthy",
            "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
            "model_status": model_status,
            "model_metadata": model_metadata,
            "system_info": {
                "python_version": os.sys.version,
                "tensorflow_version": tf.__version__,
                "gpu_available": len(tf.config.list_physical_devices('GPU')) > 0,
                "memory_usage": memory_usage
            }
        })
        
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return jsonify({
            "status": "unhealthy",
            "error": str(e),
            "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        }), 500

# Error handlers
@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "error": "Not found",
        "message": "The requested endpoint does not exist",
        "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    }), 404

@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify({
        "error": "Method not allowed",
        "message": "The method is not allowed for the requested endpoint",
        "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    }), 405

@app.errorhandler(429)
def ratelimit_handler(error):
    return jsonify({
        "error": "Too many requests",
        "message": "Rate limit exceeded",
        "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    }), 429

if __name__ == '__main__':
    import psutil
    
    # Add command line arguments
    import argparse
    parser = argparse.ArgumentParser(description='Start the Smart Home AI API server')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                      help='Host to run the server on')
    parser.add_argument('--port', type=int, default=5000,
                      help='Port to run the server on')
    parser.add_argument('--debug', action='store_true',
                      help='Run in debug mode')
    
    args = parser.parse_args()
    
    # Run the app
    app.run(
        host=args.host,
        port=args.port,
        debug=args.debug
    )