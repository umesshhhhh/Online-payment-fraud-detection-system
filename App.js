import React, { useState } from "react";

const API_BASE_URL = import.meta.env.VITE_NODE_API_URL || "http://localhost:3000";
const TRANSACTION_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"];

const pageStyles = {
  minHeight: "100vh",
  background:
    "linear-gradient(135deg, rgb(239, 246, 255) 0%, rgb(255, 255, 255) 45%, rgb(254, 242, 242) 100%)",
  display: "flex",
  alignItems: "center",
  justifyContent: "center",
  padding: "24px",
  fontFamily: "'Segoe UI', Tahoma, Geneva, Verdana, sans-serif",
};

const cardStyles = {
  width: "100%",
  maxWidth: "920px",
  backgroundColor: "#ffffff",
  borderRadius: "24px",
  boxShadow: "0 20px 50px rgba(15, 23, 42, 0.12)",
  overflow: "hidden",
  display: "grid",
  gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))",
};

const leftPanelStyles = {
  background: "linear-gradient(160deg, #0f172a 0%, #1d4ed8 100%)",
  color: "#ffffff",
  padding: "36px",
};

const rightPanelStyles = {
  padding: "36px",
};

const formGridStyles = {
  display: "grid",
  gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
  gap: "16px",
  marginTop: "20px",
};

const inputStyles = {
  width: "100%",
  padding: "12px 14px",
  borderRadius: "12px",
  border: "1px solid #dbeafe",
  backgroundColor: "#f8fafc",
  fontSize: "15px",
  outline: "none",
  boxSizing: "border-box",
};

const buttonStyles = {
  marginTop: "24px",
  width: "100%",
  border: "none",
  borderRadius: "14px",
  padding: "14px 18px",
  background: "linear-gradient(135deg, #1d4ed8 0%, #2563eb 100%)",
  color: "#ffffff",
  fontSize: "16px",
  fontWeight: "700",
  cursor: "pointer",
};

function App() {
  const [formData, setFormData] = useState({
    amount: "",
    oldbalanceOrg: "",
    newbalanceOrig: "",
    oldbalanceDest: "",
    newbalanceDest: "",
    type: "PAYMENT",
  });
  const [prediction, setPrediction] = useState(null);
  const [errorMessage, setErrorMessage] = useState("");
  const [loading, setLoading] = useState(false);

  let resultCard = {
    label: "Prediction will appear here after you submit the transaction details.",
    color: "#1e293b",
    background: "#f8fafc",
  };

  if (prediction === 1) {
    resultCard = {
      label: "Fraud 🚨",
      color: "#b91c1c",
      background: "#fef2f2",
    };
  } else if (prediction === 0) {
    resultCard = {
      label: "Legit ✅",
      color: "#166534",
      background: "#f0fdf4",
    };
  }

  function handleChange(event) {
    const { name, value } = event.target;
    setFormData((currentData) => ({
      ...currentData,
      [name]: value,
    }));
  }

  async function handleSubmit(event) {
    event.preventDefault();
    setLoading(true);
    setErrorMessage("");
    setPrediction(null);

    try {
      // Send the form values to the Node.js middle layer.
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(formData),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.details || data.error || "Prediction failed.");
      }

      setPrediction(data.prediction);
    } catch (error) {
      setErrorMessage(error.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={pageStyles}>
      <div style={cardStyles}>
        <div style={leftPanelStyles}>
          <p style={{ letterSpacing: "0.12em", textTransform: "uppercase", opacity: 0.82 }}>
            MCA Final Year Project
          </p>
          <h1 style={{ marginTop: "16px", fontSize: "36px", lineHeight: 1.15 }}>
            Online Payment Fraud Detection System
          </h1>
          <p style={{ marginTop: "18px", lineHeight: 1.7, color: "rgba(255, 255, 255, 0.82)" }}>
            This dashboard sends transaction details to the Node.js server, which forwards the
            request to the Flask machine learning API and returns the fraud prediction result.
          </p>

          <div
            style={{
              marginTop: "28px",
              padding: "20px",
              borderRadius: "18px",
              background: "rgba(255, 255, 255, 0.12)",
              border: "1px solid rgba(255, 255, 255, 0.18)",
            }}
          >
            <p style={{ margin: 0, opacity: 0.85 }}>Supported types</p>
            <h3 style={{ marginTop: "10px", marginBottom: "0", fontSize: "22px" }}>
              {TRANSACTION_TYPES.join(", ")}
            </h3>
          </div>
        </div>

        <div style={rightPanelStyles}>
          <h2 style={{ marginTop: 0, color: "#0f172a" }}>Check Transaction</h2>
          <p style={{ color: "#475569", lineHeight: 1.6 }}>
            Enter the payment details below and click the button to get a fraud prediction.
          </p>

          <form onSubmit={handleSubmit}>
            <div style={formGridStyles}>
              <label>
                <span>Amount</span>
                <input
                  style={inputStyles}
                  type="number"
                  name="amount"
                  step="any"
                  value={formData.amount}
                  onChange={handleChange}
                  required
                />
              </label>

              <label>
                <span>Old Balance Origin</span>
                <input
                  style={inputStyles}
                  type="number"
                  name="oldbalanceOrg"
                  step="any"
                  value={formData.oldbalanceOrg}
                  onChange={handleChange}
                  required
                />
              </label>

              <label>
                <span>New Balance Origin</span>
                <input
                  style={inputStyles}
                  type="number"
                  name="newbalanceOrig"
                  step="any"
                  value={formData.newbalanceOrig}
                  onChange={handleChange}
                  required
                />
              </label>

              <label>
                <span>Old Balance Destination</span>
                <input
                  style={inputStyles}
                  type="number"
                  name="oldbalanceDest"
                  step="any"
                  value={formData.oldbalanceDest}
                  onChange={handleChange}
                  required
                />
              </label>

              <label>
                <span>New Balance Destination</span>
                <input
                  style={inputStyles}
                  type="number"
                  name="newbalanceDest"
                  step="any"
                  value={formData.newbalanceDest}
                  onChange={handleChange}
                  required
                />
              </label>

              <label>
                <span>Transaction Type</span>
                <select
                  style={inputStyles}
                  name="type"
                  value={formData.type}
                  onChange={handleChange}
                  required
                >
                  {TRANSACTION_TYPES.map((transactionType) => (
                    <option key={transactionType} value={transactionType}>
                      {transactionType}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <button type="submit" style={buttonStyles} disabled={loading}>
              {loading ? "Checking..." : "Check Fraud"}
            </button>
          </form>

          <div
            style={{
              marginTop: "24px",
              padding: "18px",
              borderRadius: "16px",
              backgroundColor: resultCard.background,
              border: "1px solid rgba(148, 163, 184, 0.2)",
            }}
          >
            <h3 style={{ margin: 0, color: resultCard.color }}>{resultCard.label}</h3>
            {errorMessage && (
              <p style={{ marginTop: "10px", color: "#b91c1c", lineHeight: 1.6 }}>
                Error: {errorMessage}
              </p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;
