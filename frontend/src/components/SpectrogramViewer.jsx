import React, { useRef, useEffect, useState } from 'react';

function getThermalColor(val01) {
  const v = Math.max(0, Math.min(1, val01));
  let r, g, b;
  if (v < 0.25) {
    const t = v / 0.25;
    r = Math.round(15 + t * 40); g = Math.round(10 + t * 20); b = Math.round(35 + t * 120);
  } else if (v < 0.5) {
    const t = (v - 0.25) / 0.25;
    r = Math.round(55 + t * 140); g = Math.round(30 + t * 20); b = Math.round(155 - t * 40);
  } else if (v < 0.75) {
    const t = (v - 0.5) / 0.25;
    r = Math.round(195 + t * 50); g = Math.round(50 + t * 110); b = Math.round(115 - t * 90);
  } else {
    const t = (v - 0.75) / 0.25;
    r = Math.round(245 + t * 10); g = Math.round(160 + t * 95); b = Math.round(25 + t * 230);
  }
  return `rgb(${r},${g},${b})`;
}

export default function SpectrogramViewer({ spectrogram, segments, selectedSegment, onSelectSegment, mode }) {
  const canvasRef = useRef(null);
  const [hoverInfo, setHoverInfo] = useState(null);

  const matrix = spectrogram?.matrix || [];
  const timeAxis = spectrogram?.time_axis || [];
  const fMin = spectrogram?.f_min || (mode === 'heart' ? 20 : 80);
  const fMax = spectrogram?.f_max || (mode === 'heart' ? 1000 : 2000);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !matrix.length || !matrix[0].length) return;
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.parentElement.clientWidth;
    const height = 200;

    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    const numMels = matrix.length;
    const numTimeSteps = matrix[0].length;
    let minDb = Infinity, maxDb = -Infinity;
    for (let r = 0; r < numMels; r++)
      for (let c = 0; c < numTimeSteps; c++) {
        if (matrix[r][c] < minDb) minDb = matrix[r][c];
        if (matrix[r][c] > maxDb) maxDb = matrix[r][c];
      }
    const range = (maxDb - minDb) || 1;
    const cellW = width / numTimeSteps;
    const cellH = height / numMels;

    for (let r = 0; r < numMels; r++) {
      const y = height - (r + 1) * cellH;
      for (let c = 0; c < numTimeSteps; c++) {
        ctx.fillStyle = getThermalColor((matrix[r][c] - minDb) / range);
        ctx.fillRect(c * cellW, y, cellW + 0.5, cellH + 0.5);
      }
    }

    if (segments?.length) {
      const totalDur = timeAxis.length ? timeAxis[timeAxis.length - 1] : 15.0;
      segments.forEach((seg, idx) => {
        const xS = (seg.start_sec / totalDur) * width;
        const xE = (seg.end_sec / totalDur) * width;
        const sel = selectedSegment === idx;
        ctx.fillStyle = sel ? 'rgba(255,255,255,0.12)' : 'rgba(0,0,0,0.04)';
        ctx.fillRect(xS, 0, xE - xS, height);
        ctx.strokeStyle = sel ? '#f59e0b' : 'rgba(255,255,255,0.25)';
        ctx.lineWidth = sel ? 2 : 1;
        ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.moveTo(xS, 0); ctx.lineTo(xS, height); ctx.stroke();
        ctx.setLineDash([]);
      });
    }
  }, [matrix, timeAxis, segments, selectedSegment, mode]);

  const handleMouseMove = (e) => {
    const canvas = canvasRef.current;
    if (!canvas || !timeAxis.length) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const t = ((x / rect.width) * (timeAxis[timeAxis.length - 1] || 0)).toFixed(2);
    const f = Math.round(fMin + (1 - y / rect.height) * (fMax - fMin));
    setHoverInfo({ time: t, freq: f, x: Math.min(x, rect.width - 120), y: Math.max(10, y - 36) });
  };

  return (
    <div className="card">
      <div className="card-title">🎛 Log-Mel Spectrogram (Model Input)</div>
      <p className="card-subtitle">
        Frequency vs. Time acoustic intensity map — 64 Mel filterbanks. This is exactly what the model sees.
      </p>

      <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', marginBottom: '0.75rem', fontSize: '0.75rem', color: '#6b7280' }}>
        <span>Low dB</span>
        <div style={{ width: 80, height: 10, borderRadius: 4, background: 'linear-gradient(to right, rgb(15,10,35), rgb(195,50,115), rgb(255,255,255))', border: '1px solid #e5e7eb' }} />
        <span>High dB</span>
      </div>

      <div style={{ display: 'flex', gap: '0.6rem' }}>
        <div style={{ display: 'flex', flexDirection: 'column', justifyContent: 'space-between', fontSize: '0.72rem', color: '#9ca3af', textAlign: 'right', paddingBottom: '18px' }}>
          <span>{fMax} Hz</span>
          <span>{Math.round((fMax + fMin) / 2)} Hz</span>
          <span>{fMin} Hz</span>
        </div>

        <div style={{ flex: 1 }}>
          <div className="spec-canvas-wrap" style={{ position: 'relative', cursor: 'crosshair' }}
            onMouseMove={handleMouseMove}
            onMouseLeave={() => setHoverInfo(null)}
          >
            <canvas ref={canvasRef} style={{ display: 'block', width: '100%', height: '200px' }} />
            {hoverInfo && (
              <div style={{
                position: 'absolute', left: hoverInfo.x, top: hoverInfo.y,
                background: 'rgba(0,0,0,0.75)', borderRadius: 5, padding: '3px 8px',
                fontSize: '0.72rem', color: '#fff', pointerEvents: 'none'
              }}>
                {hoverInfo.time}s | {hoverInfo.freq} Hz
              </div>
            )}
          </div>

          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.72rem', color: '#9ca3af', marginTop: '4px' }}>
            <span>0.0 s</span>
            <span>← Time →</span>
            <span>{timeAxis.length ? `${timeAxis[timeAxis.length - 1]}s` : '—'}</span>
          </div>
        </div>
      </div>

      {segments?.length > 0 && (
        <div style={{ marginTop: '1rem', paddingTop: '0.75rem', borderTop: '1px solid #f0f2f5' }}>
          <span style={{ fontSize: '0.8rem', color: '#6b7280', marginRight: '0.6rem' }}>Segments:</span>
          <div style={{ display: 'inline-flex', flexWrap: 'wrap', gap: '0.4rem', marginTop: '0.4rem' }}>
            {segments.map((seg, idx) => (
              <button
                key={idx}
                onClick={() => onSelectSegment(idx)}
                style={{
                  padding: '3px 10px',
                  borderRadius: '20px',
                  fontSize: '0.75rem',
                  fontWeight: 600,
                  background: selectedSegment === idx ? '#fef3c7' : '#f1f3f6',
                  color: selectedSegment === idx ? '#a16207' : '#6b7280',
                  border: `1px solid ${selectedSegment === idx ? '#fcd34d' : '#dde1e7'}`,
                  cursor: 'pointer'
                }}
              >
                #{idx + 1} ({seg.start_sec}–{seg.end_sec}s)
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
