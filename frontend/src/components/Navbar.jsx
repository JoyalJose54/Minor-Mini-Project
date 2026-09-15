import React from 'react';

export default function Navbar({ activeMode, setActiveMode, darkMode, setDarkMode }) {
  return (
    <header className="navbar">
      <div className="navbar-brand">
        <div className={`logo-icon ${activeMode === 'heart' ? 'heart-mode' : 'lung-mode'}`}>
          {activeMode === 'heart' ? '🫀' : '🫁'}
        </div>
        <h1>
          Digital Stethoscope
          <span>PROTOTYPE</span>
        </h1>
      </div>

      <div className="navbar-tabs">
        <button
          onClick={() => setActiveMode('heart')}
          className={activeMode === 'heart' ? 'active-heart' : ''}
        >
          Heart Sound
        </button>
        <button
          onClick={() => setActiveMode('lung')}
          className={activeMode === 'lung' ? 'active-lung' : ''}
        >
          Lung Sound
        </button>
      </div>

      <div className="navbar-right">
        <div className="navbar-disclaimer">
          ⚠️ Research / Educational Use Only
        </div>
        <button
          className="theme-toggle"
          onClick={() => setDarkMode(!darkMode)}
          title={darkMode ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
        >
          {darkMode ? '☀️' : '🌙'}
        </button>
      </div>
    </header>
  );
}
