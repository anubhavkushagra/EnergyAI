import time
import Adafruit_DHT
import Adafruit_ADS1x15
import RPi.GPIO as GPIO
import requests
import json
from flask import Flask, request, jsonify
from threading import Thread

# Initialize GPIO
GPIO.setmode(GPIO.BCM)
GPIO.setwarnings(False)

# Define sensor pins
DHT_PIN = 23  # GPIO pin for DHT22
PIR_PIN = 24  # GPIO pin for PIR sensor
RELAY_PINS = {
    "Light1": 14,  # GPIO pin for Light 1
    "Fan": 18      # GPIO pin for Fan
}

# Setup GPIO pins
for pin in RELAY_PINS.values():
    GPIO.setup(pin, GPIO.OUT)
    GPIO.output(pin, GPIO.HIGH)  # Turn off relays initially

GPIO.setup(PIR_PIN, GPIO.IN)

# Initialize DHT22 sensor
DHT_SENSOR = Adafruit_DHT.DHT22

# Initialize ADS1115 ADC
adc = Adafruit_ADS1x15.ADS1115()
GAIN =  1 # Gain for the ADC

# Server API URL
API_URL = "http://192.168.137.5:3000/api/sensors/process"

# Flask app initialization
app = Flask(__name__)

# Function to read current from ACS712 (via ADS1115)
def read_current(channel):
    try:
        time.sleep(0.1)  # Delay for channel stabilization
        adc_value = adc.read_adc(channel, gain=GAIN)
        voltage = (adc_value * 4.096) / 32767.0  # Convert ADC value to voltage
        current = (voltage - 2.5) / 0.066  # Adjust for ACS712 sensitivity (66mV/A)
        print(f"Channel {channel} -> ADC: {adc_value}, Voltage: {voltage:.2f}V")
        return abs(current)
    except Exception as e:
        print(f"Error reading current from channel {channel}: {e}")
        return 0

#Function to read the LDR value
def read_ldr(channel):
    raw_intensity = adc.read_adc(channel, gain = GAIN)
    return raw_intensity

# Function to read temperature and humidity from DHT22
def read_dht22():
    humidity, temperature = Adafruit_DHT.read_retry(DHT_SENSOR, DHT_PIN)
    if humidity is not None and temperature is not None:
        return round(temperature, 2), round(humidity, 2)
    else:
        return -1, -1

# Function to read PIR sensor
def read_pir():
    return GPIO.input(PIR_PIN)


# Function to control appliances
def control_appliance(device, state):
    if device in RELAY_PINS:
        GPIO.output(RELAY_PINS[device], GPIO.LOW if state else GPIO.HIGH)

# Flask API endpoint to control appliances
@app.route("/control", methods=["POST"])
def control_endpoint():
    try:
        data = request.json  # Get JSON data from the request
        for device, state in data.items():
            if device in RELAY_PINS:
                control_appliance(device, bool(state))
        return jsonify({"message": "Appliances updated successfully"}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 400

# Function to continuously read sensors and send data to the main server
def sensor_loop():
    try:
        while True:
            # Read sensor data
            temperature, humidity = read_dht22()
            pir_detected = read_pir()
            light1_current = read_current(0)  # Channel 0 for Light 1
            fan_current = read_current(1)  # Channel 1 for Fan
            intensity = read_ldr(2) # Channel 2 for LDR

            # Prepare data in JSON format
            sensor_data = {
                "Light1": light1_current,
                "Fan": fan_current,
                "Intensity": intensity,
                "Temp": temperature,
                "Presence": bool(pir_detected)
            }

            # Print sensor data to the console
            print(json.dumps(sensor_data, indent=4))

            # Send data to the server
            try:
                response = requests.post(API_URL, json=sensor_data)
                print("Server Response:", response.status_code, response.json())
            except Exception as e:
                print("Failed to send data to server:", e)

            # Delay before the next reading
            time.sleep(1)

    except KeyboardInterrupt:
        print("Exiting sensor loop...")

    finally:
        GPIO.cleanup()

# Run Flask app and sensor loop concurrently
if __name__ == "__main__":
    # Run the sensor loop in a separate thread
    sensor_thread = Thread(target=sensor_loop, daemon=True)
    sensor_thread.start()

    # Run the Flask app
    app.run(host="0.0.0.0", port=5000)
