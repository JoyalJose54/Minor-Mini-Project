import React, { useState, useRef, useEffect } from 'react';

export default function AudioVisualizer({ waveforms, audioUrl, mode }) {
  const [activeTab, setActiveTab] = useState('filtered');
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const canvasRef = useRef(null);
  const audioRef = useRef(null);

  const duration = waveforms?.duration_sec || 15.0;
  const currentSignal = waveforms?.[activeTab] || [];

  const lineColor = mode === 'heart' ? '#ef4444' : '#3b82f6';
  const isDark = document.body.getAttribute('data-theme') === 'dark';

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !currentSignal.length) return;

    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.parentElement.clientWidth;
    const height = 160;

    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    ctx.scale(dpr, dpr);

    ctx.clearRect(0, 0, width, height);

    // Background
    ctx.fillStyle = isDark ? '#12151e' : '#f9fafb';
    ctx.fillRect(0, 0, width, height);

    // Grid lines
    ctx.strokeStyle = isDark ? '#1e2435' : '#e5e7eb';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = (height / 4) * i;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }

    // Zero line
    ctx.strokeStyle = isDark ? '#2a3040' : '#d1d5db';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(0, height / 2);
    ctx.lineTo(width, height / 2);
    ctx.stroke();

    // Waveform
    const color = activeTab === 'raw' ? '#9ca3af' : lineColor;
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.beginPath();

    const step = width / (currentSignal.length - 1);
    for (let i = 0; i < currentSignal.length; i++) {
      const x = i * step;
      const y = (height / 2) - (currentSignal[i] * (height / 2.2));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Playback cursor
    if (duration > 0 && currentTime >= 0) {
      const cx = (currentTime / duration) * width;
      ctx.strokeStyle = '#f59e0b';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx, 0);
      ctx.lineTo(cx, height);
      ctx.stroke();
    }
  }, [currentSignal, activeTab, currentTime, duration, mode]);

  const togglePlay = () => {
    if (!audioRef.current) return;
    if (isPlaying) {
      audioRef.current.pause();
      setIsPlaying(false);
    } else {
      audioRef.current.play().catch(() => {});
      setIsPlaying(true);
    }
  };

  const handleSeek = (e) => {
    const rect = canvasRef.current.getBoundingClientRect();
    const pct = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const t = pct * duration;
    if (audioRef.current) audioRef.current.currentTime = t;
    setCurrentTime(t);
  };

  return (
    <div className="card">
      <div className="card-title">📈 Waveform Viewer</div>
      <p className="card-subtitle">
        Compare the raw recording vs. filtered vs. normalized signal after DSP processing.
      </p>

      <div className="wave-tabs">
        {[['raw', 'Raw Signal'], ['filtered', 'Filtered'], ['normalized', 'Normalized']].map(([key, label]) => (
          <button
            key={key}
            className={activeTab === key ? 'active' : ''}
            onClick={() => setActiveTab(key)}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="canvas-wrap" onClick={handleSeek}>
        <canvas ref={canvasRef} style={{ display: 'block', width: '100%', height: '160px' }} />
      </div>

      <div className="playback-row">
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem' }}>
          <button className="play-btn" onClick={togglePlay}>
            {isPlaying ? '⏸' : '▶'}
          </button>
          <span className="time-display">
            {currentTime.toFixed(1)}s / {duration.toFixed(1)}s
          </span>
        </div>
        <div className="signal-info">
          <span>Sample rate: <strong>4,000 Hz</strong></span>
          <span>Filter: <strong>{mode === 'heart' ? '25–450 Hz' : '80–1,800 Hz'}</strong></span>
        </div>
      </div>

      {audioUrl && (
        <audio
          ref={audioRef}
          src={audioUrl}
          onTimeUpdate={() => audioRef.current && setCurrentTime(audioRef.current.currentTime)}
          onEnded={() => { setIsPlaying(false); setCurrentTime(0); }}
          style={{ display: 'none' }}
        />
      )}
    </div>
  );
}
