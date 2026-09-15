import React, { useState, useRef, useEffect } from 'react';

export default function AudioRecorder({ onAudioReady, mode }) {
  const [isRecording, setIsRecording] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const [errorMsg, setErrorMsg] = useState(null);

  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const timerRef = useRef(null);

  useEffect(() => {
    return () => { if (timerRef.current) clearInterval(timerRef.current); };
  }, []);

  const startRecording = async () => {
    setErrorMsg(null);
    audioChunksRef.current = [];
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mediaRecorder = new MediaRecorder(stream);
      mediaRecorderRef.current = mediaRecorder;

      mediaRecorder.ondataavailable = (e) => {
        if (e.data.size > 0) audioChunksRef.current.push(e.data);
      };

      mediaRecorder.onstop = () => {
        const blob = new Blob(audioChunksRef.current, { type: 'audio/wav' });
        stream.getTracks().forEach(t => t.stop());
        const ts = new Date().toISOString().replace(/[:.]/g, '-');
        onAudioReady(blob, `mic_${mode}_${ts}.wav`);
      };

      mediaRecorder.start(250);
      setIsRecording(true);
      setSeconds(0);
      timerRef.current = setInterval(() => setSeconds(s => s + 1), 1000);
    } catch (err) {
      setErrorMsg(`Microphone error: ${err.message}`);
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
      if (timerRef.current) clearInterval(timerRef.current);
    }
  };

  const fmt = (s) => `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;

  const btnColor = mode === 'heart' ? '#ef4444' : '#3b82f6';

  return (
    <div style={{ textAlign: 'center', padding: '1.5rem 1rem' }}>
      {/* Info notice */}
      <div className="alert-info" style={{ textAlign: 'left', display: 'inline-block', maxWidth: '500px', marginBottom: '1.25rem' }}>
        <strong>Note:</strong> Regular microphones lack the acoustic properties of a medical stethoscope.
        For best results, use pre-recorded dataset samples or an electronic stethoscope.
      </div>

      {/* Timer */}
      <div style={{ marginBottom: '1.25rem' }}>
        <div style={{
          fontSize: '2rem',
          fontWeight: 700,
          fontVariantNumeric: 'tabular-nums',
          color: isRecording ? '#ef4444' : '#374151',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          gap: '0.5rem'
        }}>
          {isRecording && (
            <span style={{
              width: 12, height: 12, borderRadius: '50%', background: '#ef4444',
              display: 'inline-block', animation: 'spin 1.2s linear infinite'
            }} />
          )}
          {fmt(seconds)}
        </div>
        <p style={{ fontSize: '0.82rem', color: '#6b7280', marginTop: '0.3rem' }}>
          {isRecording ? 'Recording... (10–20 seconds recommended)' : 'Ready to record'}
        </p>
      </div>

      {/* Buttons */}
      {!isRecording ? (
        <button
          onClick={startRecording}
          style={{
            padding: '0.65rem 1.75rem',
            borderRadius: '8px',
            background: btnColor,
            color: '#fff',
            fontSize: '0.9rem',
            fontWeight: 600,
            border: 'none',
            cursor: 'pointer'
          }}
        >
          🎙 Start Recording
        </button>
      ) : (
        <button
          onClick={stopRecording}
          style={{
            padding: '0.65rem 1.75rem',
            borderRadius: '8px',
            background: '#ef4444',
            color: '#fff',
            fontSize: '0.9rem',
            fontWeight: 600,
            border: 'none',
            cursor: 'pointer'
          }}
        >
          ⏹ Stop & Save Recording
        </button>
      )}

      {errorMsg && (
        <div className="alert-error" style={{ marginTop: '1rem' }}>
          ⚠️ {errorMsg}
        </div>
      )}
    </div>
  );
}
