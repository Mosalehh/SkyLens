import { useState, useEffect } from 'react'
import ChromeBar from './shared/ChromeBar'
import CoordReadout from './shared/CoordReadout'
import Icon from './shared/Icon'

function HeroSky() {
  return (
    <svg
      width="100%" height="100%"
      viewBox="0 0 1200 700"
      preserveAspectRatio="xMidYMax slice"
      style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }}
    >
      <defs>
        <radialGradient id="hero-sun" cx="50%" cy="50%" r="50%">
          <stop offset="0%"   stopColor="#F5E0A8" stopOpacity="1" />
          <stop offset="40%"  stopColor="#E8B53C" stopOpacity="0.95" />
          <stop offset="100%" stopColor="#C95B3C" stopOpacity="0" />
        </radialGradient>
        <linearGradient id="hero-ground" x1="0" x2="0" y1="0" y2="1">
          <stop offset="0%"   stopColor="#3F2A1A" stopOpacity="0.85" />
          <stop offset="100%" stopColor="#0B1620" stopOpacity="1" />
        </linearGradient>
      </defs>

      <circle cx="600" cy="520" r="180" fill="url(#hero-sun)" />
      <circle cx="600" cy="520" r="68"  fill="#F2D27A" opacity="0.95" />
      <line x1="0" y1="520" x2="1200" y2="520" stroke="#E8B53C" strokeWidth="0.6" opacity="0.4" />

      {Array.from({ length: 14 }).map((_, i) => {
        const y = 520 + i * 14 + i * i * 0.6
        return <line key={`h${i}`} x1="0" y1={y} x2="1200" y2={y} stroke="#E8B53C" strokeWidth="0.4" opacity={0.4 - i * 0.025} />
      })}
      {Array.from({ length: 21 }).map((_, i) => (
        <line key={`v${i}`} x1={(i - 10) * 30 + 600} y1="520" x2={(i - 10) * 240 + 600} y2="700" stroke="#E8B53C" strokeWidth="0.4" opacity="0.25" />
      ))}
      {[80, 140, 220, 320].map((r, i) => (
        <ellipse key={i} cx="600" cy="520" rx={r * 3} ry={r} fill="none" stroke="#A8BFD4" strokeWidth="0.4" opacity={0.25 - i * 0.04} strokeDasharray="2 4" />
      ))}
      <path d="M0 540 Q 200 530 320 540 T 600 545 T 880 540 T 1200 545 L 1200 700 L 0 700 Z" fill="url(#hero-ground)" opacity="0.7" />
    </svg>
  )
}

function CrossGrid({ size = 120, opacity = 0.04 }) {
  return (
    <div style={{
      position: 'absolute', inset: 0, pointerEvents: 'none',
      backgroundImage: `linear-gradient(rgba(168,191,212,${opacity}) 1px, transparent 1px), linear-gradient(90deg, rgba(168,191,212,${opacity}) 1px, transparent 1px)`,
      backgroundSize: `${size}px ${size}px`,
    }} />
  )
}

function GlyphCamera() {
  return (
    <svg width="96" height="96" viewBox="0 0 96 96" fill="none">
      <defs>
        <radialGradient id="lens-g" cx="50%" cy="50%" r="50%">
          <stop offset="0%"   stopColor="#F2D27A" stopOpacity="0.9" />
          <stop offset="100%" stopColor="#E8B53C" stopOpacity="0" />
        </radialGradient>
      </defs>
      <circle cx="48" cy="48" r="36" fill="none" stroke="#E8B53C" strokeWidth="0.8" opacity="0.5" />
      <circle cx="48" cy="48" r="28" fill="none" stroke="#E8B53C" strokeWidth="0.6" opacity="0.4" strokeDasharray="2 3" />
      <circle cx="48" cy="48" r="22" fill="url(#lens-g)" />
      <circle cx="48" cy="48" r="14" fill="none" stroke="#F2EBDD" strokeWidth="0.8" />
      <circle cx="48" cy="48" r="6"  fill="#F2EBDD" />
      <line x1="48" y1="2"  x2="48" y2="14" stroke="#E8B53C" strokeWidth="0.6" />
      <line x1="48" y1="82" x2="48" y2="94" stroke="#E8B53C" strokeWidth="0.6" />
      <line x1="2"  y1="48" x2="14" y2="48" stroke="#E8B53C" strokeWidth="0.6" />
      <line x1="82" y1="48" x2="94" y2="48" stroke="#E8B53C" strokeWidth="0.6" />
      <path d="M8 8 L8 16 M8 8 L16 8"   stroke="#A8BFD4" strokeWidth="0.6" opacity="0.5" />
      <path d="M88 8 L88 16 M88 8 L80 8" stroke="#A8BFD4" strokeWidth="0.6" opacity="0.5" />
      <path d="M8 88 L8 80 M8 88 L16 88" stroke="#A8BFD4" strokeWidth="0.6" opacity="0.5" />
      <path d="M88 88 L88 80 M88 88 L80 88" stroke="#A8BFD4" strokeWidth="0.6" opacity="0.5" />
    </svg>
  )
}

function GlyphGrid() {
  return (
    <svg width="96" height="96" viewBox="0 0 96 96" fill="none">
      <path d="M22 22 L70 22 L74 38 L70 64 L52 74 L34 70 L22 50 Z" fill="none" stroke="#6B9C5A" strokeWidth="0.8" opacity="0.7" />
      {Array.from({ length: 7 }).map((_, i) => (
        <line key={`gx${i}`} x1={20 + i * 9} y1="20" x2={20 + i * 9} y2="76" stroke="#6B9C5A" strokeWidth="0.3" opacity="0.4" />
      ))}
      {Array.from({ length: 7 }).map((_, i) => (
        <line key={`gy${i}`} x1="20" y1={20 + i * 9} x2="76" y2={20 + i * 9} stroke="#6B9C5A" strokeWidth="0.3" opacity="0.4" />
      ))}
      <rect x="47" y="38" width="9" height="9" fill="#6B9C5A" opacity="0.5" />
      <rect x="47" y="38" width="9" height="9" fill="none" stroke="#6B9C5A" strokeWidth="0.8" />
      <circle cx="51.5" cy="42.5" r="2" fill="#E8B53C" />
      <circle cx="51.5" cy="42.5" r="5" fill="none" stroke="#E8B53C" strokeWidth="0.6" opacity="0.7" />
      <path d="M82 50 L92 50 M88 46 L92 50 L88 54" stroke="#E8B53C" strokeWidth="0.6" fill="none" />
      <path d="M82 60 L92 60 M88 56 L92 60 L88 64" stroke="#E8B53C" strokeWidth="0.6" fill="none" opacity="0.6" />
      <path d="M82 70 L92 70 M88 66 L92 70 L88 74" stroke="#E8B53C" strokeWidth="0.6" fill="none" opacity="0.4" />
      <path d="M8 8 L8 16 M8 8 L16 8"   stroke="#A8BFD4" strokeWidth="0.6" opacity="0.5" />
      <path d="M88 8 L88 16 M88 8 L80 8" stroke="#A8BFD4" strokeWidth="0.6" opacity="0.5" />
      <path d="M8 88 L8 80 M8 88 L16 88" stroke="#A8BFD4" strokeWidth="0.6" opacity="0.5" />
      <path d="M88 88 L88 80 M88 88 L80 88" stroke="#A8BFD4" strokeWidth="0.6" opacity="0.5" />
    </svg>
  )
}

function ModeCard({ kicker, title, subtitle, accent, bullets, glyph, onSelect, idx }) {
  const [hover, setHover] = useState(false)
  return (
    <button
      onClick={onSelect}
      onMouseEnter={() => setHover(true)}
      onMouseLeave={() => setHover(false)}
      className="aero brackets rise"
      style={{
        position: 'relative', textAlign: 'left',
        padding: '40px 36px', cursor: 'pointer', flex: 1, minWidth: 0,
        color: 'inherit',
        borderColor: hover ? accent : 'rgba(168,191,212,0.18)',
        transition: 'all 0.35s cubic-bezier(0.2,0.7,0.2,1)',
        transform: hover ? 'translateY(-4px)' : 'translateY(0)',
        animationDelay: `${0.4 + idx * 0.12}s`,
      }}
    >
      <span className="bk-bl" /><span className="bk-br" />

      <div className="row justify-between items-baseline" style={{ marginBottom: 28 }}>
        <span className="eyebrow" style={{ color: accent }}>{kicker}</span>
        <span className="mono muted" style={{ fontSize: 10.5, letterSpacing: '0.2em' }}>0{idx + 1} / 02</span>
      </div>

      <div style={{ height: 96, marginBottom: 24 }}>{glyph}</div>

      <h2 className="display" style={{ margin: 0, fontSize: 44, color: 'var(--paper)', lineHeight: 1 }}>
        {title}
      </h2>
      <p className="display-italic" style={{ margin: '10px 0 0', fontSize: 19, color: accent, opacity: 0.95 }}>
        {subtitle}
      </p>

      <div className="divider" style={{ margin: '26px 0' }} />

      <ul style={{ listStyle: 'none', padding: 0, margin: 0, display: 'flex', flexDirection: 'column', gap: 8 }}>
        {bullets.map((b, i) => (
          <li key={i} style={{ fontSize: 13, color: 'rgba(242,235,221,0.78)', display: 'flex', gap: 12 }}>
            <span className="mono" style={{ color: accent, opacity: 0.7, fontSize: 11, marginTop: 2 }}>
              {String(i + 1).padStart(2, '0')}
            </span>
            <span>{b}</span>
          </li>
        ))}
      </ul>

      <div className="row items-center justify-between" style={{ marginTop: 32 }}>
        <span className="mono" style={{
          fontSize: 11, letterSpacing: '0.2em', textTransform: 'uppercase',
          color: hover ? accent : 'rgba(242,235,221,0.6)',
          transition: 'all 0.3s',
        }}>Enter Module</span>
        <span style={{
          display: 'inline-flex', alignItems: 'center', justifyContent: 'center',
          width: 38, height: 38,
          border: `1px solid ${hover ? accent : 'rgba(242,235,221,0.4)'}`,
          color: hover ? accent : 'var(--paper)',
          transform: hover ? 'translateX(4px)' : 'translateX(0)',
          transition: 'all 0.3s',
        }}>
          <Icon name="arrow-right" size={16} />
        </span>
      </div>
    </button>
  )
}

export default function Hero({ onSelect }) {
  const [utc, setUtc] = useState('')
  useEffect(() => {
    const tick = () => setUtc(new Date().toISOString().slice(11, 19) + ' UTC')
    tick()
    const id = setInterval(tick, 1000)
    return () => clearInterval(id)
  }, [])

  return (
    <div className="page page-enter" style={{ position: 'relative', minHeight: '100vh', overflow: 'hidden' }}>
      <HeroSky />
      <CrossGrid />

      <ChromeBar />

      <div style={{ position: 'relative', zIndex: 2, maxWidth: 1320, margin: '0 auto', padding: '60px 48px 80px' }}>

        {/* Eyebrow */}
        <div className="row items-center gap-16 rise" style={{ marginBottom: 36 }}>
          <span className="eyebrow" style={{ color: 'var(--solar)' }}>◇ Volume I · An Atmospheric Atlas of the Nile</span>
          <span style={{ flex: 1, height: 1, background: 'rgba(232,181,60,0.3)' }} />
          <span className="mono muted" style={{ fontSize: 10.5, letterSpacing: '0.2em', textTransform: 'uppercase' }}>
            REC 24·06·26
          </span>
        </div>

        {/* Title */}
        <h1 className="display rise d1" style={{ margin: 0, fontSize: 'clamp(64px,11vw,168px)', lineHeight: 0.88, color: 'var(--paper)' }}>
          Reading <span className="display-italic" style={{ color: 'var(--solar)' }}>the&nbsp;sky</span><br />
          before <span className="display-italic" style={{ color: 'var(--chloro)' }}>it&nbsp;speaks.</span>
        </h1>

        {/* Sub-copy */}
        <div className="row gap-32 rise d2" style={{ marginTop: 40, maxWidth: 1100 }}>
          <p className="serif" style={{ margin: 0, fontSize: 19, lineHeight: 1.55, color: 'rgba(242,235,221,0.82)', flex: 2 }}>
            SkyLens fuses ground-level photography, satellite reanalysis, and spatio-temporal deep
            learning to estimate <em style={{ color: 'var(--solar)' }}>PM<sub>2.5</sub></em> — in the
            instant the shutter closes, and seventy-two hours into the future. Two complementary
            instruments. One atmosphere.
          </p>
          <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: 14 }}>
            <CoordReadout label="Coverage"   value="Global · Image · Any sky" />
            <CoordReadout label="Forecast"   value="Egypt · 20×20 · +72 h"    accent="var(--solar)" />
            <CoordReadout label="Models"     value="SkyFuseNet · ST-KAN" />
            <CoordReadout label="Compliance" value="WHO · US-EPA · SDG 3/11"  />
          </div>
        </div>

        {/* Instrument selector */}
        <div className="row items-center rise d3" style={{ marginTop: 80, marginBottom: 28, gap: 16 }}>
          <span className="eyebrow muted">§ 01 &nbsp; Choose an instrument</span>
          <span style={{ flex: 1, height: 1, background: 'rgba(168,191,212,0.16)' }} />
          <span className="mono muted" style={{ fontSize: 10.5, letterSpacing: '0.18em', textTransform: 'uppercase' }}>Two paths · One Sky</span>
        </div>

        <div className="row gap-24" style={{ flexWrap: 'wrap' }}>
          <ModeCard
            idx={0}
            kicker="◐  Now-Cast · SkyFuseNet"
            title="Estimate, from a photograph."
            subtitle="A sky becomes a measurement."
            accent="var(--solar)"
            glyph={<GlyphCamera />}
            bullets={[
              'Upload any sky photograph — no location or sensor data needed.',
              'Multimodal Swin-S transformer fused with sensor context via cross-attention.',
              'Outputs continuous PM₂.₅ (µg/m³), US-EPA AQI index, and health recommendation.',
              'Test MAE 3.03 µg/m³ · R² 0.998 · 82.6% AQI accuracy.',
            ]}
            onSelect={() => onSelect('nowcast')}
          />

          <ModeCard
            idx={1}
            kicker="◑  Forecast · ST-KAN"
            title="Foresee, 72 hours ahead."
            subtitle="The sky as a spatio-temporal field."
            accent="var(--chloro)"
            glyph={<GlyphGrid />}
            bullets={[
              'Spatial CNN → Temporal Transformer → Kolmogorov-Arnold decoder on a 20×20 Egypt grid.',
              '65 features per cell — 56 MERRA-2 aerosols, 9 ERA5 meteorological, 6 cyclic encodings.',
              'Interactive heatmap shows PM₂.₅ intensity across Egypt with 3-hour steps for 3 days.',
              'Cairo RMSE 18.71 µg/m³ — beats LSTM baselines on every horizon.',
            ]}
            onSelect={() => onSelect('forecast')}
          />
        </div>

        {/* Footer telemetry */}
        <div className="row items-center gap-24 rise d4" style={{ marginTop: 60, opacity: 0.7 }}>
          <span className="eyebrow muted">Telemetry</span>
          <span className="mono muted" style={{ fontSize: 11 }}>SwinS·256 + KAN·5g3o · INT8-ready</span>
          <span style={{ flex: 1, height: 1, background: 'rgba(168,191,212,0.12)' }} />
          <span className="mono muted" style={{ fontSize: 11 }}>v1.0 · May 2026</span>
        </div>
      </div>
    </div>
  )
}
