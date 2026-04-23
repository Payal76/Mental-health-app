// import { useState } from "react";
// import EmergencyPopup from "./EmergencyPopup";
// import "./App.css";

// function App() {
//   const [text, setText] = useState("");
//   const [result, setResult] = useState(null);
//   const [showPopup, setShowPopup] = useState(true);

//   const analyzeText = async () => {
//     const res = await fetch("http://127.0.0.1:5001/predict", {
//       method: "POST",
//       headers: { "Content-Type": "application/json" },
//       body: JSON.stringify({ text }),
//     });

//     const data = await res.json();
//     setResult(data);
//   };

//   const getColor = (label) => {
//     if (label === "Suicidal") return "#e74c3c";
//     if (label === "Depression") return "#3498db";
//     if (label === "Anxiety") return "#e67e22";
//     if (label === "Stress") return "#f1c40f";
//     if (label === "Normal") return "#2ecc71";
//     return "#9b59b6";
//   };

//   return (
//     <div className="container">
//       <h1>Mental Health Detector</h1>

//       <textarea
//         placeholder="Type your thoughts..."
//         value={text}
//         onChange={(e) => setText(e.target.value)}
//       />

//       <button onClick={analyzeText}>Analyze</button>

//       {result && (
//         <div
//           className="result-card"
//           style={{ borderLeft: `8px solid ${getColor(result.label)}` }}
//         >
//           <h2>{result.prediction}</h2>
//           <p>{result.details.message}</p>

//           <h3>🧘 Yoga</h3>
//           {/* <img src={result.images.yoga} width="250" /> */}
//           <p>{result.details.yoga}</p>

//           <h3>🥗 Diet</h3>
//           {/* <img src={result.images.diet} width="250" /> */}
//           <p>{result.details.diet}</p>

//           <h3>📅 Routine</h3>
//           <p>{result.details.routine}</p>
//         </div>
//       )}

//       {result?.label === "Suicidal" && showPopup && (
//         <EmergencyPopup onClose={() => setShowPopup(false)} />
//       )}
//     </div>
//   );
// }

// export default App;

import { useState } from "react";

function App() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const analyzeText = async () => {
    if (!text.trim()) return;

    setLoading(true);
    setResult(null);

    try {
      const res = await fetch("http://127.0.0.1:5001/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({ text })
      });

      const data = await res.json();
      setResult(data);
    } catch (err) {
      alert("Backend not connected");
      console.error(err);
    }

    setLoading(false);
  };

  return (
    <div style={{ padding: "30px", fontFamily: "Arial" }}>
      <h1>🧠 Suicide & Depression Detector</h1>

      <textarea
        rows="6"
        style={{ width: "100%", fontSize: "16px" }}
        placeholder="Enter your thoughts..."
        value={text}
        onChange={(e) => setText(e.target.value)}
      />

      <br /><br />

      <button onClick={analyzeText}>
        {loading ? "Analyzing..." : "Analyze"}
      </button>

      {result && (
        <div style={{ marginTop: "20px" }}>
          <h3>Prediction: {result.label}</h3>
          <p>Confidence: {(result.confidence * 100).toFixed(2)}%</p>
        </div>
      )}
    </div>
  );
}

export default App;

