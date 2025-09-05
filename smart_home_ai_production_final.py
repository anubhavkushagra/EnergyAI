import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.optimizers import Adam
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
import os
import json
import pickle
from datetime import datetime
import logging

@tf.keras.utils.register_keras_serializable(name='custom_mse', package='custom_metrics')
class CustomMSE(tf.keras.metrics.Metric):
    def __init__(self, name='custom_mse', **kwargs):
        super().__init__(name=name, **kwargs)
        self.total = self.add_weight(name='total', initializer='zeros')
        self.count = self.add_weight(name='count', initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        error = tf.reduce_mean(tf.square(y_true - y_pred))
        self.total.assign_add(error)
        self.count.assign_add(1)

    def result(self):
        return self.total / self.count

    def reset_state(self):
        self.total.assign(0.)
        self.count.assign(0.)

    def get_config(self):
        base_config = super().get_config()
        return base_config

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class SmartHomeAI:
    def __init__(self, model_path=None):
        """
        Initialize SmartHomeAI with optional model path for loading existing model
        """
        self.scaler = StandardScaler()
        self.model_path = model_path
        
        try:
            if model_path and self._check_model_files():
                self.load_model()
                logger.info("Successfully loaded existing model")
            else:
                self.model = self._build_model()
                logger.info("Initialized new model")
            
            # Initialize GPT-2 for natural language generation with proper padding
            self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
            # Set padding token to eos token
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.language_model = GPT2LMHeadModel.from_pretrained('gpt2')
            self.language_model.config.pad_token_id = self.tokenizer.eos_token_id
            
        except Exception as e:
            logger.error(f"Error during initialization: {str(e)}")
            raise
    def _check_model_files(self):
        """
        Check if all necessary model files exist
        """
        required_files = [
            os.path.join(self.model_path, 'model.keras'),
            os.path.join(self.model_path, 'scaler.pkl')
        ]
        # Also check for legacy .h5 format
        h5_path = os.path.join(self.model_path, 'model.h5')
        return all(os.path.exists(f) for f in required_files) or os.path.exists(h5_path)

    def _build_model(self):
        """
        Build the neural network model
        """
        try:
            inputs = Input(shape=(4,))
            x = Dense(64, activation='relu')(inputs)
            x = Dense(128, activation='relu')(x)
            x = Dense(256, activation='relu')(x)
            x = Dense(128, activation='relu')(x)
            x = Dense(64, activation='relu')(x)
            
            context_vector = Dense(32, activation='tanh', name='context')(x)
            temp_analysis = Dense(3, activation='softmax', name='temperature')(x)
            presence_analysis = Dense(1, activation='sigmoid', name='presence')(x)
            energy_analysis = Dense(2, activation='softmax', name='energy')(x)

            model = Model(
                inputs=inputs, 
                outputs=[temp_analysis, presence_analysis, energy_analysis, context_vector]
            )
            
            model.compile(
                optimizer=Adam(learning_rate=0.001),
                loss={
                    'temperature': 'categorical_crossentropy',
                    'presence': 'binary_crossentropy',
                    'energy': 'binary_crossentropy',
                    'context': 'mse'
                }
            )
            return model
            
        except Exception as e:
            logger.error(f"Error building model: {str(e)}")
            raise

    def save_model(self, path):
        """
        Save the model and scaler to disk
        """
        try:
            os.makedirs(path, exist_ok=True)
            
            # Save the Keras model in the new format
            model_path = os.path.join(path, 'model.keras')
            self.model.save(model_path, save_format='keras')
            
            # Save the scaler
            scaler_path = os.path.join(path, 'scaler.pkl')
            with open(scaler_path, 'wb') as f:
                pickle.dump(self.scaler, f)
            
            # Save model metadata
            metadata = {
                'created_at': datetime.utcnow().isoformat(),
                'model_version': '1.0',
                'input_features': ['Light1', 'Fan', 'Temp', 'Presence'],
                'temperature_ranges': {
                    'very_cold': {'min': 0, 'max': 16},
                    'cold': {'min': 16, 'max': 20},
                    'moderate': {'min': 20, 'max': 24},
                    'warm': {'min': 24, 'max': 27},
                    'hot': {'min': 27, 'max': 50}
                }
            }
            metadata_path = os.path.join(path, 'metadata.json')
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
                
            logger.info(f"Model saved successfully to {path}")
            
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            raise

    def load_model(self):
        """
        Load the model and scaler from disk
        """
        try:
            # Try loading the new format first
            model_path_keras = os.path.join(self.model_path, 'model.keras')
            model_path_h5 = os.path.join(self.model_path, 'model.h5')
            
            if os.path.exists(model_path_keras):
                self.model = load_model(model_path_keras)
            elif os.path.exists(model_path_h5):
                self.model = load_model(model_path_h5)
            else:
                raise FileNotFoundError("No model file found")
            
            # Load the scaler
            scaler_path = os.path.join(self.model_path, 'scaler.pkl')
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
                
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise

    def train(self, csv_file, epochs=100, batch_size=32, validation_split=0.2):
        """
        Train the model using data from CSV file
        """
        try:
            # Load and prepare data
            data = pd.read_csv(csv_file)
            X = data[['Light1', 'Fan', 'Temp', 'Presence']].values
            X = self.scaler.fit_transform(X)
            
            # Prepare labels
            temp_labels = pd.get_dummies(pd.cut(data['Temp'], 
                                              bins=[-np.inf, 18, 25, np.inf], 
                                              labels=['cold', 'normal', 'hot'])).values
            presence_labels = data['Presence'].values
            
            # Calculate energy labels
            energy_score = data['Light1'] + data['Fan']
            energy_labels = (energy_score > energy_score.mean()).astype(int)
            energy_labels = np.column_stack((1-energy_labels, energy_labels))
            
            # Context vector (simplified for training)
            context_labels = np.random.normal(size=(len(X), 32))
            
            # Train model
            history = self.model.fit(
                X,
                {
                    'temperature': temp_labels,
                    'presence': presence_labels,
                    'energy': energy_labels,
                    'context': context_labels
                },
                epochs=epochs,
                batch_size=batch_size,
                validation_split=validation_split,
                verbose=1
            )
            
            return history
            
        except Exception as e:
            logger.error(f"Error during training: {str(e)}")
            raise

    def analyze_situation(self, data):
        """
        Analyze the current situation based on sensor data
        """
        try:
            temp = data['Temp']
            presence = data['Presence']
            light = data['Light1']
            fan = data['Fan']
            
            situation = {
                'comfort_level': self._analyze_comfort(temp, fan),
                'energy_efficiency': self._analyze_energy(light, fan, presence),
                'occupancy_status': self._analyze_occupancy(presence, light, fan),
                'temperature_context': self._analyze_temperature(temp)
            }
            
            return situation
            
        except Exception as e:
            logger.error(f"Error in analyze_situation: {str(e)}")
            raise

    def _analyze_comfort(self, temp, fan):
        """Analyze comfort level based on temperature and fan speed"""
        if temp > 25 and fan < 50:
            return "comfort_issue_hot"
        elif temp < 18 and fan > 0:
            return "comfort_issue_cold"
        elif 18 <= temp <= 25:
            return "comfortable"
        return "neutral"

    def _analyze_energy(self, light, fan, presence):
        """Analyze energy efficiency"""
        total_consumption = light + fan
        if not presence and total_consumption > 0:
            return "wasteful"
        elif total_consumption > 150:
            return "high_consumption"
        return "efficient"

    def _analyze_occupancy(self, presence, light, fan):
        """Analyze occupancy patterns"""
        if not presence and (light > 0 or fan > 0):
            return "empty_running"
        elif presence and light == 0 and fan == 0:
            return "occupied_dark"
        return "normal"

    def _analyze_temperature(self, temp):
        """Analyze temperature conditions"""
        if temp < 16:
            return "very_cold"
        elif 16 <= temp < 20:
            return "cold"
        elif 20 <= temp < 24:
            return "moderate"
        elif 24 <= temp < 27:
            return "warm"
        return "hot"

    def _create_prompt(self, situation_context):
        """
        Create a detailed prompt for the language model based on the situation
        """

        prompt = f"Give a single, brief suggestion for a room that is {situation_context['temperature_context']}"
        
        if situation_context['comfort_level'] == 'comfort_issue_hot':
            prompt += " and too warm with low fan speed"
        elif situation_context['comfort_level'] == 'comfort_issue_cold':
            prompt += " with unnecessary fan usage"
        
        if situation_context['energy_efficiency'] == 'wasteful':
            prompt += " and wastes energy in an empty room"
        elif situation_context['energy_efficiency'] == 'high_consumption':
            prompt += " with high energy consumption"
        
        return prompt + ". Response:"

    def _enhance_response(self, response, situation_context):
        """
        Enhance the response with specific details and recommendations
        """
        try:
            temp_str = situation_context['temperature_context']
            # Extract numerical temperature if available, otherwise use context
            if temp_str in ["very_cold", "cold", "moderate", "warm", "hot"]:
                temp = -1  # Use as flag for non-numerical temperature
            else:
                temp = float(temp_str.split()[0])
            
            presence = situation_context['occupancy_status']
            energy = situation_context['energy_efficiency']
            
            enhanced_response = response.strip()
            
            # Add specific temperature recommendations
            if temp > 27 or temp_str == "hot":
                enhanced_response += " Consider setting the fan speed higher for better cooling."
            elif temp < 20 or temp_str in ["very_cold", "cold"]:
                enhanced_response += " You might want to adjust the temperature to a more comfortable level."
            
            # Add energy-saving recommendations
            if energy == "wasteful":
                enhanced_response += " To save energy, consider turning off unused devices."
            elif energy == "high_consumption":
                enhanced_response += " You could reduce energy consumption by optimizing device usage."
            
            # Add occupancy-based recommendations
            if presence == "empty_running":
                enhanced_response += " Since the room is empty, you can optimize energy usage by turning off unnecessary devices."
            elif presence == "occupied_dark":
                enhanced_response += " You might want to adjust the lighting for better comfort."
            
            return enhanced_response
            
        except Exception as e:
            logger.error(f"Error in enhance_response: {str(e)}")
            return response

    def _post_process_response(self, response, situation_context):
        """
        Clean and enhance the generated response
        """
        try:
            # Get the first sentence that makes a suggestion
            sentences = response.split('.')
            response = next((s.strip() + '.' for s in sentences if len(s.strip()) > 20), sentences[0].strip() + '.')
            
            # Remove any prompt text if it got included
            if 'Response:' in response:
                response = response.split('Response:')[1].strip()
            
            # Add specific recommendation based on context
            if situation_context['comfort_level'] == 'comfort_issue_hot':
                return "Increase the fan speed to improve cooling and comfort."
            elif situation_context['comfort_level'] == 'comfort_issue_cold':
                return "Turn off the fan and adjust room temperature to a warmer setting."
            elif situation_context['energy_efficiency'] == 'wasteful':
                return "Turn off all devices since the room is unoccupied."
            elif situation_context['energy_efficiency'] == 'high_consumption':
                return "Reduce the fan speed and adjust lighting to optimize energy usage."
            elif situation_context['occupancy_status'] == 'occupied_dark':
                return "Turn on appropriate lighting for occupied room."
            else:
                return "Maintain current settings as conditions are optimal."
                
        except Exception as e:
            logger.error(f"Error in post_process_response: {str(e)}")
            return "Please adjust device settings for optimal comfort and efficiency."

    def generate_smart_response(self, data):
        """
        Generate an intelligent response based on sensor data
        """
        try:
            # Prepare input data
            input_data = np.array([[
                data['Light1'],
                data['Fan'],
                data['Temp'],
                data['Presence']
            ]])
            
            # Scale input
            input_scaled = self.scaler.transform(input_data)
            
            # Get model predictions with reduced verbosity
            temp_pred, presence_pred, energy_pred, context = self.model.predict(
                input_scaled, 
                verbose=0
            )
            
            # Analyze situation
            situation_context = self.analyze_situation(data)
            
            # Generate response using GPT-2
            prompt = self._create_prompt(situation_context)
            
            # Prepare inputs for GPT-2
            encoded_input = self.tokenizer(
                prompt,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=512,
                add_special_tokens=True
            )
            
            with torch.no_grad():
                output = self.language_model.generate(
                    encoded_input.input_ids,
                    attention_mask=encoded_input['attention_mask'],
                    pad_token_id=self.tokenizer.eos_token_id,
                    max_length=50,  # Reduced for shorter responses
                    num_return_sequences=1,
                    temperature=0.3,  # Reduced for more focused responses
                    top_k=20,
                    top_p=0.9,
                    do_sample=True,
                    no_repeat_ngram_size=2,
                    early_stopping=False,  # Removed to fix warning
                    min_length=10,  # Ensure minimum response length
                    num_beams=1
                )
            
            response = self.tokenizer.decode(output[0], skip_special_tokens=True)
            return self._post_process_response(response, situation_context)
            
        except Exception as e:
            logger.error(f"Error generating response: {str(e)}")
            return "I apologize, but I'm having trouble analyzing the current situation."