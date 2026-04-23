const EmergencyPopup = ({ onClose }) => {
  return (
    <div className="popup-overlay">
      <div className="popup-card">
        <img
          src="https://cdn-icons-png.flaticon.com/512/2965/2965567.png"
          alt="Emergency"
          width="100"
        />
        <h2>Emergency Help Needed</h2>
        <p>Please contact help immediately.</p>

        <p><b>India:</b> 9152987821</p>
        <p><b>Emergency:</b> 112 / 988</p>

        <button onClick={onClose}>I Understand</button>
      </div>
    </div>
  );
};

export default EmergencyPopup;
