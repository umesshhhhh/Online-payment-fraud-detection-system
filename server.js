const express = require("express");
const cors = require("cors");
const axios = require("axios");
const fs = require("fs");
const path = require("path");

const app = express();
const PORT = process.env.PORT || 3000;
const FLASK_API_URL = process.env.FLASK_API_URL || "http://127.0.0.1:5000/predict";
const FEATURES_PATH = path.join(__dirname, "..", "model", "features.json");

app.use(cors());
app.use(express.json());

function loadFeatureColumns() {
  if (!fs.existsSync(FEATURES_PATH)) {
    throw new Error("features.json was not found. Run the Python training script first.");
  }

  const rawData = JSON.parse(fs.readFileSync(FEATURES_PATH, "utf-8"));

  if (Array.isArray(rawData)) {
    return rawData;
  }

  if (rawData && Array.isArray(rawData.feature_columns)) {
    return rawData.feature_columns;
  }

  throw new Error("features.json must contain an array of feature names.");
}

function buildFeatureArray(input, featureColumns) {
  // Keep the web form beginner-friendly by accepting business fields
  // and converting them into the exact training feature order here.
  const numericValues = {
    amount: Number(input.amount),
    oldbalanceOrg: Number(input.oldbalanceOrg),
    newbalanceOrig: Number(input.newbalanceOrig),
    oldbalanceDest: Number(input.oldbalanceDest),
    newbalanceDest: Number(input.newbalanceDest),
  };

  for (const [fieldName, fieldValue] of Object.entries(numericValues)) {
    if (Number.isNaN(fieldValue)) {
      throw new Error(`${fieldName} must be a valid number.`);
    }
  }

  const transactionType = String(input.type || "").trim().toUpperCase();
  if (!transactionType) {
    throw new Error("Transaction type is required.");
  }

  return featureColumns.map((columnName) => {
    if (columnName.startsWith("type_")) {
      return columnName === `type_${transactionType}` ? 1 : 0;
    }

    if (!(columnName in numericValues)) {
      throw new Error(`Unexpected feature column in features.json: ${columnName}`);
    }

    return numericValues[columnName];
  });
}

app.get("/", (req, res) => {
  res.json({
    message: "Node.js middle layer is running.",
    flaskApiUrl: FLASK_API_URL,
  });
});

app.get("/health", (req, res) => {
  try {
    const featureColumns = loadFeatureColumns();
    res.json({
      status: "ok",
      featureCount: featureColumns.length,
      supportedTypes: featureColumns
        .filter((columnName) => columnName.startsWith("type_"))
        .map((columnName) => columnName.replace("type_", "")),
    });
  } catch (error) {
    res.status(500).json({
      status: "error",
      error: error.message,
    });
  }
});

app.post("/predict", async (req, res) => {
  try {
    const featureColumns = loadFeatureColumns();
    const featureArray = buildFeatureArray(req.body, featureColumns);

    console.log("Sending to Flask:", featureArray);

    // Forward the aligned array to the Flask machine learning API.
    const flaskResponse = await axios.post(
  FLASK_API_URL,
  {
    features: featureArray   // ✅ ensure proper JSON body
  },
  {
    headers: {
      "Content-Type": "application/json"
    },
    timeout: 30000
  }
);

    res.json(flaskResponse.data);
  } catch (error) {
    const flaskErrorMessage =
      error.response?.data?.details || error.response?.data?.error;

    res.status(error.response?.status || 500).json({
      error: "Prediction request failed.",
      details: flaskErrorMessage || error.message,
    });
  }
});

if (require.main === module) {
  app.listen(PORT, () => {
    console.log(`Node server running on http://localhost:${PORT}`);
    console.log(`Forwarding prediction requests to ${FLASK_API_URL}`);
  });
}

module.exports = {
  app,
  buildFeatureArray,
  loadFeatureColumns,
};
