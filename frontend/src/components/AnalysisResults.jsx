import React from 'react';

function getBadgeClass(cls) {
  if (cls === 'Normal') return 'badge badge-normal';
  if (cls === 'Murmur Present') return 'badge badge-abnormal';
  if (cls === 'Crackles') return 'badge badge-crackles';
  if (cls === 'Wheezes') return 'badge badge-wheezes';
  if (cls === 'Both') return 'badge badge-both';
  return 'badge badge-abnormal';
}

export default function AnalysisResults({ results, mode }) {
  if (!results) return null;

  const isAbnormal = mode === 'heart'
    ? results.prediction === 'Murmur Present'
    : results.prediction !== 'Normal';

  const probabilities = results.probabilities || {};
  const segments = results.segment_predictions || [];
  const meta = results.preprocessing_metadata || {};

  return (
    <div>
      {/* Classification Result */}
      <div className={`result-banner ${isAbnormal ? 'abnormal' : 'normal'}`}>
        <div>
          <div className="result-label">
            {mode === 'heart' ? 'Phonocardiogram Classification' : 'Respiratory Sound Classification'}
          </div>
          <div className="result-prediction">{results.prediction}</div>
          <div className="result-segments">
            Analyzed {results.segments_analyzed} segments · Confidence aggregated via mean probability
          </div>
        </div>
        <div className="confidence-box">
          <div className="conf-label">Model Confidence</div>
          <div className="conf-value">{results.confidence_percentage}</div>
        </div>
      </div>

      {/* Class Probability Distribution */}
      <div className="card">
        <div className="card-title">📊 Class Probability Distribution</div>
        <div className="prob-grid">
          {Object.entries(probabilities).map(([cls, prob]) => {
            const pct = (prob * 100).toFixed(1);
            const isLead = cls === results.prediction;
            const barColor = mode === 'heart' ? '#ef4444' : '#3b82f6';
            return (
              <div className="prob-item" key={cls}>
                <div className="prob-header">
                  <span style={{ fontWeight: isLead ? 600 : 400 }}>{cls}</span>
                  <span className="prob-pct">{pct}%</span>
                </div>
                <div className="prob-bar-bg">
                  <div
                    className="prob-bar-fill"
                    style={{
                      width: `${pct}%`,
                      background: isLead ? barColor : '#d1d5db'
                    }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Technical Details */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem', marginBottom: '1.5rem' }}>
        <div className="card" style={{ marginBottom: 0 }}>
          <div className="card-title">⚙️ Model Info</div>
          <div>
            <div className="meta-row">
              <span className="meta-key">Model</span>
              <span className="meta-val">{results.model_version}</span>
            </div>
            <div className="meta-row">
              <span className="meta-key">Input</span>
              <span className="meta-val">Log-Mel Spectrogram (64 Mels)</span>
            </div>
            <div className="meta-row">
              <span className="meta-key">Splitting</span>
              <span className="meta-val" style={{ color: '#15803d' }}>Patient-Level (No Leakage)</span>
            </div>
          </div>
        </div>

        <div className="card" style={{ marginBottom: 0 }}>
          <div className="card-title">🔧 Signal Processing</div>
          <div>
            <div className="meta-row">
              <span className="meta-key">Sample Rate</span>
              <span className="meta-val">{meta.target_sample_rate || 4000} Hz</span>
            </div>
            <div className="meta-row">
              <span className="meta-key">Bandpass</span>
              <span className="meta-val">
                {meta.bandpass_hz ? `${meta.bandpass_hz[0]}–${meta.bandpass_hz[1]} Hz` : 'Configured'}
              </span>
            </div>
            <div className="meta-row">
              <span className="meta-key">Window / Hop</span>
              <span className="meta-val">{meta.segment_duration_sec}s / {meta.segment_hop_sec}s</span>
            </div>
          </div>
        </div>
      </div>

      {/* Segment Table */}
      {segments.length > 0 && (
        <div className="card">
          <div className="card-title">🗂 Segment-wise Predictions</div>
          <div style={{ overflowX: 'auto' }}>
            <table className="seg-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Time</th>
                  <th>Prediction</th>
                  <th>Confidence</th>
                </tr>
              </thead>
              <tbody>
                {segments.map((seg, i) => {
                  const segAbnormal = mode === 'heart'
                    ? seg.predicted_class === 'Murmur Present'
                    : seg.predicted_class !== 'Normal';
                  return (
                    <tr key={i} className={segAbnormal ? 'abnormal-row' : ''}>
                      <td>{seg.segment_idx + 1}</td>
                      <td style={{ color: '#6b7280' }}>{seg.start_sec.toFixed(1)}s – {seg.end_sec.toFixed(1)}s</td>
                      <td>
                        <span className={getBadgeClass(seg.predicted_class)}>
                          {seg.predicted_class}
                        </span>
                      </td>
                      <td>{(seg.confidence * 100).toFixed(1)}%</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Disclaimer */}
      <div className="disclaimer-bar">
        <span>⚠️</span>
        <div>
          <strong>Disclaimer:</strong> {results.disclaimer} This tool is for academic research and educational purposes only.
          It does not provide medical diagnoses and should not replace clinical evaluation.
        </div>
      </div>
    </div>
  );
}
