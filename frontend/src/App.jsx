import React, { useState, useEffect } from 'react';
import Navbar from './components/Navbar';
import AudioVisualizer from './components/AudioVisualizer';
import SpectrogramViewer from './components/SpectrogramViewer';
import AudioRecorder from './components/AudioRecorder';
import AnalysisResults from './components/AnalysisResults';
import DemoSelector from './components/DemoSelector';

const API_BASE = 'http://127.0.0.1:8000';

export default function App() {
  const [activeMode, setActiveMode] = useState('heart');
  const [inputMethod, setInputMethod] = useState('upload');
  const [architecture, setArchitecture] = useState('resnet18');
  const [selectedFile, setSelectedFile] = useState(null);
  const [audioUrl, setAudioUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [analysisResult, setAnalysisResult] = useState(null);
  const [errorMsg, setErrorMsg] = useState(null);
  const [selectedSegmentIdx, setSelectedSegmentIdx] = useState(0);
  const [darkMode, setDarkMode] = useState(false);

  // Apply theme to body
  useEffect(() => {
    document.body.setAttribute('data-theme', darkMode ? 'dark' : 'light');
  }, [darkMode]);

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    if (file) {
      setSelectedFile(file);
      setAudioUrl(URL.createObjectURL(file));
      setAnalysisResult(null);
      setErrorMsg(null);
    }
  };

  const handleMicAudio = (blob, filename) => {
    const file = new File([blob], filename, { type: 'audio/wav' });
    setSelectedFile(file);
    setAudioUrl(URL.createObjectURL(blob));
    setAnalysisResult(null);
    setErrorMsg(null);
  };

  const handleSelectDemo = async (demo) => {
    setLoading(true);
    setErrorMsg(null);
    setAnalysisResult(null);
    try {
      const res = await fetch(`${API_BASE}/api/demo-audio/${activeMode}/${demo.filename}`);
      if (!res.ok) throw new Error(`Could not fetch demo audio (${res.status})`);
      const blob = await res.blob();
      const file = new File([blob], demo.filename, { type: 'audio/wav' });
      setSelectedFile(file);
      setAudioUrl(URL.createObjectURL(blob));
      await analyzeAudioFile(file);
    } catch (err) {
      setErrorMsg(`Failed to load demo: ${err.message}. Make sure backend is running on port 8000.`);
    } finally {
      setLoading(false);
    }
  };

  const analyzeAudioFile = async (fileToAnalyze) => {
    const targetFile = fileToAnalyze || selectedFile;
    if (!targetFile) {
      setErrorMsg('Please select or record an audio file first.');
      return;
    }
    setLoading(true);
    setErrorMsg(null);

    const formData = new FormData();
    formData.append('file', targetFile);

    try {
      const endpoint = `${API_BASE}/api/analyze/${activeMode}?architecture=${architecture}`;
      const res = await fetch(endpoint, { method: 'POST', body: formData });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Server error ${res.status}`);
      }
      const data = await res.json();
      setAnalysisResult(data);
      setSelectedSegmentIdx(0);
    } catch (err) {
      setErrorMsg(`Analysis failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setSelectedFile(null);
    setAudioUrl(null);
    setAnalysisResult(null);
    setErrorMsg(null);
  };

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
      <Navbar
        activeMode={activeMode}
        setActiveMode={(mode) => { setActiveMode(mode); handleReset(); }}
        darkMode={darkMode}
        setDarkMode={setDarkMode}
      />

      <main className="main-container" style={{ flex: 1 }}>
        {/* Page header — no emojis */}
        <div className="page-header">
          <h2>
            {activeMode === 'heart' ? 'Heart Sound Analysis' : 'Lung Sound Analysis'}
          </h2>
          <p>
            {activeMode === 'heart'
              ? 'Upload or record a heart sound (PCG) to detect murmurs and classify S1/S2 components.'
              : 'Upload or record a lung sound to detect crackles, wheezes, and normal breath patterns.'}
          </p>
        </div>

        {/* Input Card */}
        <div className="card">
          {/* Upload/Record tabs + Model selector — same row */}
          <div className="input-controls-row">
            <div className="toggle-tabs">
              <button
                className={inputMethod === 'upload' ? 'active' : ''}
                onClick={() => setInputMethod('upload')}
              >
                Upload File
              </button>
              <button
                className={inputMethod === 'record' ? 'active' : ''}
                onClick={() => setInputMethod('record')}
              >
                Record Audio
              </button>
            </div>

            <div className="arch-select-row">
              <label htmlFor="arch-select">Model:</label>
              <select
                id="arch-select"
                value={architecture}
                onChange={(e) => setArchitecture(e.target.value)}
              >
                <option value="resnet18">ResNet-18</option>
                <option value="custom_cnn">Custom CNN (4-block)</option>
              </select>
            </div>
          </div>

          {/* Upload or Record */}
          {inputMethod === 'upload' ? (
            <label className={`upload-zone ${selectedFile ? 'has-file' : ''}`}>
              <div className="upload-icon">{selectedFile ? '✅' : '📁'}</div>
              <p>{selectedFile ? selectedFile.name : 'Click to select a WAV, MP3, or FLAC file'}</p>
              <small>
                {selectedFile
                  ? `${(selectedFile.size / 1024).toFixed(1)} KB — ready to analyze`
                  : 'Supports WAV, MP3, FLAC, OGG formats'}
              </small>
              <input type="file" accept="audio/*" onChange={handleFileChange} style={{ display: 'none' }} />
            </label>
          ) : (
            <AudioRecorder onAudioReady={handleMicAudio} mode={activeMode} />
          )}

          {/* Action buttons */}
          <div className="btn-row">
            <button
              className={`btn-primary ${activeMode === 'heart' ? 'heart-btn' : 'lung-btn'}`}
              onClick={() => analyzeAudioFile()}
              disabled={loading || !selectedFile}
            >
              {loading
                ? <span><span className="spin">⏳</span> Analyzing...</span>
                : `Analyze ${activeMode === 'heart' ? 'Heart' : 'Lung'} Sound`}
            </button>

            {selectedFile && (
              <button className="btn-secondary" onClick={handleReset}>
                Clear
              </button>
            )}
          </div>

          {/* Demo samples */}
          <DemoSelector mode={activeMode} onSelectDemo={handleSelectDemo} loading={loading} />

          {/* Error */}
          {errorMsg && (
            <div className="alert-error">
              <span>⚠️</span>
              <span>{errorMsg}</span>
            </div>
          )}
        </div>

        {/* Results */}
        {analysisResult && (
          <div>
            <AudioVisualizer
              waveforms={analysisResult.visualizations?.waveforms}
              audioUrl={audioUrl}
              mode={activeMode}
            />
            <SpectrogramViewer
              spectrogram={analysisResult.visualizations?.spectrogram}
              segments={analysisResult.segment_predictions}
              selectedSegment={selectedSegmentIdx}
              onSelectSegment={setSelectedSegmentIdx}
              mode={activeMode}
            />
            <AnalysisResults results={analysisResult} mode={activeMode} />
          </div>
        )}
      </main>

      <footer className="footer">
        <div>Software-Based Digital Stethoscope — Heart &amp; Lung Sound Analysis</div>
        <div style={{ marginTop: '0.2rem' }}>
          Academic Research Prototype · Patient-Level Data Splitting · ResNet-18 &amp; Custom CNN
        </div>
      </footer>
    </div>
  );
}
