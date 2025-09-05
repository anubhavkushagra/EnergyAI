const express = require('express');
const router = express.Router();
const Sensor = require('./models/sensor'); // Ensure this path is correct based on your project structure

// Get sensor data
router.get('/api/data', async (req, res) => {
  try {
    const sensors = await Sensor.find().sort({ createdAt: -1 }).limit(1); // Fetch the most recent data
    res.json(sensors);
  } catch (error) {
    console.error(error);
    res.status(500).json({ message: 'Server error' });
  }
});

module.exports = router;