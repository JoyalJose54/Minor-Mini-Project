import React from 'react';

const heartDemos = [
  {
    id: 'demo_heart_normal',
    title: 'Normal Heart Sound',
    desc: 'Clear S1/S2 valve beats, no murmur',
    tag: 'Normal',
    tagStyle: { background: '#dcfce7', color: '#15803d' },
    filename: '49568_AV.wav'
  },
  {
    id: 'demo_heart_murmur',
    title: 'Heart Murmur',
    desc: 'Turbulent noise between S1 and S2',
    tag: 'Murmur Present',
    tagStyle: { background: '#fee2e2', color: '#b91c1c' },
    filename: '9979_TV.wav'
  }
];

const lungDemos = [
  {
    id: 'demo_lung_normal',
    title: 'Normal Breath Sounds',
    desc: 'Smooth laminar airflow sounds',
    tag: 'Normal',
    tagStyle: { background: '#dcfce7', color: '#15803d' },
    filename: '105_1b1_Tc_sc_Meditron.wav'
  },
  {
    id: 'demo_lung_crackles',
    title: 'Crackles',
    desc: 'Explosive discontinuous acoustic bursts',
    tag: 'Crackles',
    tagStyle: { background: '#fef9c3', color: '#a16207' },
    filename: '110_1b1_Pr_sc_Meditron.wav'
  },
  {
    id: 'demo_lung_wheezes',
    title: 'Wheezes',
    desc: 'Continuous musical pitch tones',
    tag: 'Wheezes',
    tagStyle: { background: '#dbeafe', color: '#1d4ed8' },
    filename: '112_1b1_Lr_sc_Meditron.wav'
  },
  {
    id: 'demo_lung_both',
    title: 'Crackles + Wheezes',
    desc: 'Both adventitious sounds present',
    tag: 'Both',
    tagStyle: { background: '#fce7f3', color: '#be185d' },
    filename: '110_1p1_Al_sc_Meditron.wav'
  }
];

export default function DemoSelector({ mode, onSelectDemo, loading }) {
  const demos = mode === 'heart' ? heartDemos : lungDemos;

  return (
    <div>
      <p className="demo-heading">Or try a sample from the test set:</p>
      <div className="demo-grid">
        {demos.map((demo) => (
          <button
            key={demo.id}
            className="demo-card"
            onClick={() => onSelectDemo(demo)}
            disabled={loading}
            style={{ textAlign: 'left', width: '100%' }}
          >
            <span className="demo-tag" style={demo.tagStyle}>{demo.tag}</span>
            <div className="demo-name">{demo.title}</div>
            <div className="demo-desc">{demo.desc}</div>
          </button>
        ))}
      </div>
    </div>
  );
}
