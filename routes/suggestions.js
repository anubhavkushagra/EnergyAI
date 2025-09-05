const express = require("express");
const { updateSuggestion, subscribeToSuggestions } = require("../controllers/suggestionsController");

const router = express.Router();

// SSE route for subscribing to suggestion updates
router.post('/add', subscribeToSuggestions)
router.get("/subscribe", updateSuggestion);

module.exports = router;
