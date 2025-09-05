import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model, load_model
from tensorflow.keras.layers import Dense, Input, LSTM, Embedding, Attention, Concatenate
from tensorflow.keras.optimizers import Adam
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
import os
import json
import pickle
from datetime import datetime
import logging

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
            
            # Initialize GPT-2 for natural language generation
            self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
            self.language_model = GPT2LMHeadModel.from_pretrained('gpt2')
            
        except Exception as e:
            logger.error(f"Error during initialization: {str(e)}")
            raise

    def _check_model_files(self):
        """
        Check if all necessary model files exist
        """
        required_files = [
            os.path.join(self.model_path, 'model.h5'),
            os.path.join(self.model_path, 'scaler.pkl')
        ]
        return all(os.path.exists(f) for f in required_files)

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
            
            # Save the Keras model
            model_path = os.path.join(path, 'model.h5')
            self.model.save(model_path)
            
            # Save the scaler
            scaler_path = os.path.join(path, 'scaler.pkl')
            with open(scaler_path, 'wb') as f:
                pickle.dump(self.scaler, f)
            
            # Save model metadata
            metadata = {
                'created_at': datetime.utcnow().isoformat(),
                'model_version': '1.0',
                'input_features': ['Light1', 'Fan', 'Temp', 'Presence']
            }
            metadata_path = os.path.join(path, 'metadata.json')
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f)
                
            logger.info(f"Model saved successfully to {path}")
            
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            raise

    def load_model(self):
        """
        Load the model and scaler from disk
        """
        try:
            # Load the Keras model
            model_path = os.path.join(self.model_path, 'model.h5')
            self.model = load_model(model_path)
            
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
            
            # Get model predictions
            temp_pred, presence_pred, energy_pred, context = self.model.predict(input_scaled)
            
            # Analyze situation
            situation_context = self.analyze_situation(data)
            
            # Generate response using GPT-2
            prompt = self._create_prompt(situation_context)
            
            input_ids = self.tokenizer.encode(prompt, return_tensors='pt')
            with torch.no_grad():
                output = self.language_model.generate(
                    input_ids,
                    max_length=100,
                    num_return_sequences=1,
                    temperature=0.7,
                    top_k=50,
                    top_p=0.95,
                    do_sample=True
                )
            
            response = self.tokenizer.decode(output[0], skip_special_tokens=True)
            return self._post_process_response(response, situation_context)
            
        except Exception as e:
            logger.error(f"Error generating response: {str(e)}")
            return "I apologize, but I'm having trouble analyzing the current situation."

    # ... (rest of the methods remain the same as in previous version)