import { useState, useRef, useCallback } from 'react'
import axios from 'axios'
import ChromeBar from './shared/ChromeBar'
import CoordReadout from './shared/CoordReadout'
import Icon from './shared/Icon'
import { pmToAqi, pmToCat, AQI_CATS } from '../utils/aqi'

// ── AQI bar ───────────────────────────────────────────────────────────────────
function AqiBar({ aqi }) {
  const pct = aqi != null ? Math.min(100, (aqi / 500) * 100) : 0
  const widths = [50, 50, 50, 100, 100, 150]
  const total = widths.reduce((a, b) => a + b, 0)
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
      <div style={{ position: 'relative', height: 8, display: 'flex' }}>
        {AQI_CATS.map((c, i) => (
          <div key={i} style={{ flex: widths[i] / total, background: c.color, opacity: 0.45 }} />
        ))}
        {aqi != null && (
          <div style={{
            position: 'absolute', left: `${pct}%`, top: -3, bottom: -3, width: 2,
            background: 'var(--paper)',
            boxShadow: '0 0 6px rgba(242,235,221,0.8)',
            transform: 'translateX(-1px)',
            transition: 'left 0.8s cubic-bezier(0.2,0.7,0.2,1)',
          }} />
        )}
      </div>
      <div className="row justify-between mono" style={{ fontSize: 9, color: 'rgba(242,235,221,0.5)' }}>
        {[0, 50, 100, 150, 200, 300, 500].map(v => <span key={v}>{v}</span>)}
      </div>
    </div>
  )
}

// ── Pipeline strip ────────────────────────────────────────────────────────────
const STAGES = [
  { k: '01', n: 'Image',     t: '224×224' },
  { k: '02', n: 'Swin-S',    t: '7×7×768' },
  { k: '03', n: 'Attn-Pool', t: '→ 256-d' },
  { k: '04', n: 'MLP-Tab',   t: '15→256'  },
  { k: '05', n: 'X-Attn',    t: 'Q·Kᵀ/√d' },
  { k: '06', n: 'Heads',     t: 'reg+cls' },
]

function PipelineStrip({ running }) {
  return (
    <>
      <div className="row items-stretch" style={{ gap: 0 }}>
        {STAGES.map((s, i) => (
          <div key={s.k} style={{
            flex: 1, padding: '10px 12px',
            border: '1px solid rgba(168,191,212,0.18)',
            borderLeft: i === 0 ? '1px solid rgba(168,191,212,0.18)' : 'none',
            position: 'relative',
            background: running ? 'rgba(232,181,60,0.04)' : 'transparent',
          }}>
            <div className="row items-baseline gap-8" style={{ marginBottom: 4 }}>
              <span className="mono" style={{ fontSize: 9, color: 'var(--solar)', letterSpacing: '0.18em' }}>{s.k}</span>
              <span className="serif" style={{ fontSize: 13, color: 'var(--paper)' }}>{s.n}</span>
            </div>
            <span className="mono muted" style={{ fontSize: 9.5 }}>{s.t}</span>
            {running && (
              <div style={{
                position: 'absolute', left: 0, right: 0, bottom: 0, height: 1,
                background: 'var(--solar)',
                animation: `pipeGrow 0.5s ease ${i * 0.18}s both`,
              }} />
            )}
          </div>
        ))}
      </div>
      <style>{`
        @keyframes pipeGrow {
          from { transform: scaleX(0); transform-origin: left; }
          to   { transform: scaleX(1); transform-origin: left; }
        }
        @keyframes inferSweep {
          0%   { transform: translateX(-100%); }
          100% { transform: translateX(100%);  }
        }
        @keyframes sparkle {
          0%   { opacity: 1; transform: scale(0);   }
          50%  { opacity: 1; transform: scale(1.2); }
          100% { opacity: 0; transform: scale(0.8); }
        }
      `}</style>
    </>
  )
}

// ── Drop zone ─────────────────────────────────────────────────────────────────
function DropZone({ file, preview, onFile }) {
  const [dragging, setDragging] = useState(false)
  const inputRef = useRef()

  const handleDrop = useCallback(e => {
    e.preventDefault(); setDragging(false)
    const f = e.dataTransfer.files[0]
    if (f && f.type.startsWith('image/')) onFile(f)
  }, [onFile])

  return (
    <div
      className={`dropzone aero brackets${dragging ? ' active' : ''}`}
      style={{ padding: 0, position: 'relative', cursor: 'pointer', overflow: 'hidden' }}
      onDragOver={e => { e.preventDefault(); setDragging(true) }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
      onClick={() => inputRef.current.click()}
    >
      <span className="bk-bl" /><span className="bk-br" />
      <input
        ref={inputRef}
        type="file" accept="image/*" style={{ display: 'none' }}
        onChange={e => { const f = e.target.files[0]; if (f) onFile(f) }}
      />

      {preview ? (
        <div style={{ position: 'relative', aspectRatio: '4/3', overflow: 'hidden' }}>
          <img src={preview} alt="Sky" style={{ width: '100%', height: '100%', objectFit: 'cover', display: 'block' }} />
          {/* Camera HUD overlay */}
          <div style={{ position: 'absolute', inset: 0, pointerEvents: 'none' }}>
            {/* Corner AF brackets */}
            {[['top:8px;left:8px', 'M0 12 L0 0 L12 0'], ['top:8px;right:8px', 'M12 12 L12 0 L0 0'],
              ['bottom:8px;left:8px', 'M0 0 L0 12 L12 12'], ['bottom:8px;right:8px', 'M12 0 L12 12 L0 12']]
              .map(([pos, d], i) => (
                <svg key={i} width="12" height="12" viewBox="0 0 12 12"
                  style={{ position: 'absolute', ...Object.fromEntries(pos.split(';').map(s => s.split(':').map(x => x.trim()))) }}
                >
                  <path d={d} fill="none" stroke="var(--solar)" strokeWidth="1.2" />
                </svg>
              ))}
            {/* Rule of thirds */}
            {[33.33, 66.66].map(p => (
              <div key={`h${p}`}>
                <div style={{ position: 'absolute', left: 0, right: 0, top: `${p}%`, height: 1, background: 'rgba(232,181,60,0.15)' }} />
                <div style={{ position: 'absolute', top: 0, bottom: 0, left: `${p}%`, width: 1, background: 'rgba(232,181,60,0.15)' }} />
              </div>
            ))}
            {/* EXIF strip */}
            <div style={{
              position: 'absolute', left: 0, right: 0, bottom: 0,
              background: 'linear-gradient(0deg, rgba(11,22,32,0.85), transparent)',
              padding: '18px 10px 6px',
              fontFamily: 'var(--font-mono)', fontSize: 9, letterSpacing: '0.14em',
              color: 'rgba(242,235,221,0.7)', textTransform: 'uppercase',
            }}>
              ◉ VIEWFINDER LIVE · Click to change image
            </div>
          </div>
        </div>
      ) : (
        <div style={{
          aspectRatio: '4/3', display: 'flex', flexDirection: 'column',
          alignItems: 'center', justifyContent: 'center', gap: 16,
          padding: 24,
        }}>
          <div style={{
            width: 64, height: 64,
            border: '1px solid rgba(168,191,212,0.3)',
            display: 'flex', alignItems: 'center', justifyContent: 'center',
            color: 'rgba(168,191,212,0.6)',
          }}>
            <Icon name="camera" size={28} />
          </div>
          <div style={{ textAlign: 'center' }}>
            <p className="serif" style={{ margin: '0 0 6px', fontSize: 16, color: 'var(--paper)' }}>
              Drop a sky photograph here
            </p>
            <p className="mono muted" style={{ margin: 0, fontSize: 10.5, letterSpacing: '0.14em', textTransform: 'uppercase' }}>
              or click to browse · JPG, PNG, WEBP
            </p>
          </div>
          <span className="eyebrow" style={{ color: 'rgba(168,191,212,0.5)', fontSize: 9.5 }}>
            Any sky, any location, any device
          </span>
        </div>
      )}
    </div>
  )
}

// ── Recommendation card ───────────────────────────────────────────────────────
function RecommendationCard({ rec, category, color }) {
  if (!rec) return null
  const riskColors = { None: '#6B9C5A', Low: '#E8B53C', Moderate: '#E08A3C', High: '#C95B3C', 'Very High': '#8B3B7A', Extreme: '#6B2535' }
  const riskColor = riskColors[rec.risk_level] || 'var(--haze)'

  return (
    <div className="aero brackets rise" style={{ padding: 22, borderColor: color + '66' }}>
      <span className="bk-bl" /><span className="bk-br" />

      <div className="row items-baseline justify-between" style={{ marginBottom: 16 }}>
        <span className="eyebrow" style={{ color }}>◇ Health Recommendation</span>
        <span className="mono" style={{ fontSize: 10, padding: '3px 8px', border: `1px solid ${riskColor}`, color: riskColor, letterSpacing: '0.15em', textTransform: 'uppercase' }}>
          Risk: {rec.risk_level}
        </span>
      </div>

      <h3 className="serif" style={{ margin: '0 0 8px', fontSize: 20, color: 'var(--paper)' }}>
        {rec.headline}
      </h3>
      <p className="serif muted" style={{ margin: '0 0 18px', fontSize: 14, lineHeight: 1.6, fontStyle: 'italic' }}>
        {rec.summary}
      </p>

      <div className="divider" style={{ marginBottom: 16 }} />

      <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        {rec.actions.map((action, i) => (
          <div key={i} className="row gap-12" style={{ alignItems: 'flex-start' }}>
            <span className="mono" style={{ fontSize: 10, color, marginTop: 2, flexShrink: 0 }}>
              {String(i + 1).padStart(2, '0')}
            </span>
            <span style={{ fontSize: 13, color: 'rgba(242,235,221,0.82)', lineHeight: 1.5 }}>{action}</span>
          </div>
        ))}
      </div>

      {rec.sensitive_note && (
        <>
          <div className="divider" style={{ margin: '16px 0' }} />
          <div className="row gap-8 items-start">
            <Icon name="info" size={14} />
            <p className="serif muted" style={{ margin: 0, fontSize: 12.5, fontStyle: 'italic', lineHeight: 1.55 }}>
              {rec.sensitive_note}
            </p>
          </div>
        </>
      )}

      <div className="divider" style={{ margin: '14px 0' }} />
      <p className="mono muted" style={{ margin: 0, fontSize: 10, letterSpacing: '0.12em' }}>
        {rec.who_guidance}
      </p>
    </div>
  )
}

// ── Main NowCast ──────────────────────────────────────────────────────────────
export default function NowCast({ onBack }) {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [phase, setPhase] = useState('idle') // idle | running | done | error
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  const handleFile = useCallback(f => {
    setFile(f)
    setPreview(URL.createObjectURL(f))
    setResult(null)
    setPhase('idle')
    setError(null)
  }, [])

  async function runInference() {
    if (!file) return
    setPhase('running')
    setResult(null)
    setError(null)
    try {
      const fd = new FormData()
      fd.append('image', file)
      const res = await axios.post('/api/nowcast', fd, {
        headers: { 'Content-Type': 'multipart/form-data' },
        timeout: 60000,
      })
      setResult(res.data)
      setPhase('done')
    } catch (err) {
      setError(err.response?.data?.detail || 'Inference failed. Please try again.')
      setPhase('error')
    }
  }

  const cat = result ? { name: result.category, color: result.category_color } : null
  const aqi = result?.aqi ?? null

  return (
    <div className="page page-enter" style={{ position: 'relative', minHeight: '100vh' }}>
      <ChromeBar
        onBack={onBack}
        module="Module 01 — Now-Cast"
        stats={['SkyFuseNet · Swin-S', 'MAE 3.03 µg/m³', 'R² 0.998']}
      />

      <div style={{ position: 'relative', zIndex: 2, maxWidth: 1420, margin: '0 auto', padding: '32px 32px 60px' }}>

        {/* Section header */}
        <div className="row items-baseline justify-between rise" style={{ marginBottom: 24 }}>
          <div>
            <span className="eyebrow" style={{ color: 'var(--solar)' }}>§ 01 · Now-Cast</span>
            <h2 className="display" style={{ margin: '10px 0 4px', fontSize: 56, color: 'var(--paper)', lineHeight: 1 }}>
              The <span className="display-italic" style={{ color: 'var(--solar)' }}>SkyFuseNet</span> instrument
            </h2>
            <p className="serif muted" style={{ margin: 0, fontSize: 16, maxWidth: 680 }}>
              A photograph of any sky — anywhere in the world — yields a calibrated estimate of
              ground-level PM<sub>2.5</sub> and a US-EPA AQI reading.
            </p>
          </div>
          <div className="col gap-8 text-right">
            <span className="eyebrow muted">Architecture</span>
            <span className="mono" style={{ fontSize: 12, color: 'var(--solar)' }}>
              Swin-S → Attn-Pool → MLP → X-Attn → 2× Heads
            </span>
            <span className="mono muted" style={{ fontSize: 11 }}>189.5 MB · INT8-ready</span>
          </div>
        </div>

        {/* Three-column layout */}
        <div style={{ display: 'grid', gridTemplateColumns: '380px 1fr 360px', gap: 24, alignItems: 'start' }}>

          {/* ── LEFT: Upload + Run ── */}
          <div className="col gap-20 rise d1">
            <div className="aero brackets" style={{ padding: 22 }}>
              <span className="bk-bl" /><span className="bk-br" />
              <div className="row items-baseline justify-between" style={{ marginBottom: 14 }}>
                <span className="eyebrow" style={{ color: 'var(--solar)' }}>◇ Input · Sky frame</span>
                <span className="mono muted" style={{ fontSize: 10 }}>224×224 · RGB</span>
              </div>
              <DropZone file={file} preview={preview} onFile={handleFile} />
            </div>

            {/* Run button */}
            <button
              onClick={runInference}
              disabled={!file || phase === 'running'}
              style={{
                position: 'relative', display: 'flex', alignItems: 'center', justifyContent: 'center',
                gap: 14, padding: '16px 28px', width: '100%',
                background: !file ? 'rgba(232,181,60,0.1)' : phase === 'running' ? 'rgba(232,181,60,0.85)' : 'var(--solar)',
                color: 'var(--ink)',
                border: '1px solid var(--solar)',
                fontFamily: 'var(--font-mono)', fontSize: 12, letterSpacing: '0.22em', textTransform: 'uppercase',
                cursor: (!file || phase === 'running') ? 'not-allowed' : 'pointer',
                overflow: 'hidden',
                transition: 'background 0.2s',
              }}
            >
              {phase === 'running' && (
                <span style={{
                  position: 'absolute', inset: 0,
                  background: 'linear-gradient(90deg, transparent, rgba(255,255,255,0.5), transparent)',
                  animation: 'inferSweep 1.4s linear infinite',
                }} />
              )}
              <Icon name={phase === 'running' ? 'spark' : 'satellite'} size={16} />
              <span style={{ position: 'relative' }}>
                {phase === 'running' ? 'Inferring…' : phase === 'done' ? 'Run Again' : 'Run Inference'}
              </span>
            </button>

            {error && (
              <div style={{ padding: '12px 16px', border: '1px solid var(--ember)', background: 'rgba(201,91,60,0.1)' }}>
                <span className="mono" style={{ fontSize: 11, color: 'var(--ember)' }}>{error}</span>
              </div>
            )}

            {/* Model info */}
            <div className="paper-panel" style={{ padding: 16 }}>
              <span className="eyebrow" style={{ color: 'var(--ink)', display: 'block', marginBottom: 10 }}>◇ Model card</span>
              <div className="col gap-6" style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--ink)' }}>
                {[['Backbone', 'Swin-S (patch4 window7)'], ['Fusion', 'Cross-Attention (Q=Tab, KV=Img)'],
                  ['Test MAE', '3.03 µg/m³'], ['Test R²', '0.998'], ['AQI Accuracy', '82.57%'],
                  ['Input', 'Sky image · any global location']].map(([k, v]) => (
                  <div key={k} className="row justify-between">
                    <span style={{ opacity: 0.6 }}>{k}</span><span>{v}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* ── CENTER: sky preview + pipeline ── */}
          <div className="col gap-16 rise d2">
            <div className="aero brackets" style={{ padding: 22 }}>
              <span className="bk-bl" /><span className="bk-br" />
              <div className="row items-baseline justify-between" style={{ marginBottom: 14 }}>
                <div>
                  <span className="eyebrow" style={{ color: 'var(--solar)' }}>◐ Viewfinder · Live</span>
                  <h3 className="display" style={{ margin: '4px 0 0', fontSize: 28, color: 'var(--paper)' }}>
                    {file ? file.name.replace(/\.[^.]+$/, '') : 'Awaiting frame…'}
                  </h3>
                </div>
                <span className="mono muted" style={{ fontSize: 10 }}>
                  {file ? `${(file.size / 1024).toFixed(0)} KB` : 'no frame loaded'}
                </span>
              </div>

              {preview ? (
                <div style={{ position: 'relative', overflow: 'hidden', border: '1px solid rgba(168,191,212,0.2)' }}>
                  <img
                    src={preview}
                    alt="Sky"
                    style={{ width: '100%', display: 'block', maxHeight: 400, objectFit: 'cover' }}
                  />
                  {/* Scan animation while running */}
                  {phase === 'running' && (
                    <div style={{
                      position: 'absolute', inset: 0,
                      background: 'linear-gradient(180deg, transparent 0%, rgba(232,181,60,0.22) 50%, transparent 100%)',
                      animation: 'scanLine 2.4s ease-in-out infinite',
                    }} />
                  )}
                  {/* FOCUS LOCKED badge */}
                  {phase === 'done' && (
                    <div style={{
                      position: 'absolute', top: '50%', left: '50%', transform: 'translate(-50%,-50%)',
                      padding: '8px 20px',
                      background: 'rgba(107,156,90,0.9)', border: '1px solid #6B9C5A',
                      fontFamily: 'var(--font-mono)', fontSize: 11, letterSpacing: '0.22em',
                      textTransform: 'uppercase', color: '#fff',
                      animation: 'rise 0.5s ease both',
                    }}>
                      ◉ FOCUS LOCKED
                    </div>
                  )}
                  {/* Corner brackets */}
                  {[{ pos: { top: 8, left: 8 },   d: 'M0 12 L0 0 L12 0'  },
                    { pos: { top: 8, right: 8 },   d: 'M12 12 L12 0 L0 0' },
                    { pos: { bottom: 8, left: 8 }, d: 'M0 0 L0 12 L12 12' },
                    { pos: { bottom: 8, right: 8 },d: 'M12 0 L12 12 L0 12' }].map((m, i) => (
                    <svg key={i} width="12" height="12" viewBox="0 0 12 12" style={{ position: 'absolute', ...m.pos }}>
                      <path d={m.d} fill="none" stroke="var(--solar)" strokeWidth="1.2" />
                    </svg>
                  ))}
                </div>
              ) : (
                <div style={{
                  aspectRatio: '16/9', background: 'rgba(11,22,32,0.6)',
                  border: '1px solid rgba(168,191,212,0.12)',
                  display: 'flex', alignItems: 'center', justifyContent: 'center',
                }}>
                  <span className="mono muted" style={{ fontSize: 11, letterSpacing: '0.2em' }}>
                    NO FRAME LOADED
                  </span>
                </div>
              )}
            </div>

            {/* Pipeline */}
            <div className="aero" style={{ padding: 18 }}>
              <span className="eyebrow muted" style={{ display: 'block', marginBottom: 14 }}>
                ◇ Pipeline · Cross-attention fusion
              </span>
              <PipelineStrip running={phase === 'running'} />
            </div>
          </div>

          {/* ── RIGHT: Results ── */}
          <div className="col gap-16 rise d3">

            {/* PM2.5 big number */}
            <div className="aero brackets" style={{ padding: 24, position: 'relative', overflow: 'hidden', borderColor: cat ? cat.color + '66' : undefined }}>
              <span className="bk-bl" /><span className="bk-br" />
              <div className="row items-baseline justify-between" style={{ marginBottom: 12 }}>
                <span className="eyebrow" style={{ color: cat ? cat.color : 'var(--solar)' }}>Estimate · PM₂.₅</span>
                <span className="mono muted" style={{ fontSize: 10 }}>regression head</span>
              </div>

              <div style={{ minHeight: 110 }}>
                {result ? (
                  <div className="rise">
                    <span className="bignum" style={{ color: 'var(--paper)' }}>
                      {result.pm25.toFixed(1)}<sub>µg/m³</sub>
                    </span>
                  </div>
                ) : (
                  <div className="bignum mono" style={{ color: 'rgba(242,235,221,0.2)' }}>—.—</div>
                )}
              </div>

              <div className="divider" style={{ margin: '12px 0' }} />
              <div className="row gap-16" style={{ flexWrap: 'wrap' }}>
                <CoordReadout label="±MAE (test)"   value="3.03 µg/m³"                   accent="var(--haze)" />
                <CoordReadout label="WHO daily"     value="15 µg/m³"                     accent="var(--chloro)" />
                <CoordReadout label="Confidence"    value={result ? `${result.confidence}%` : '—'} accent="var(--solar)" />
              </div>
            </div>

            {/* AQI verdict */}
            <div className="aero brackets" style={{
              padding: 24,
              borderColor: cat ? cat.color : 'rgba(168,191,212,0.18)',
              transition: 'border-color 0.6s',
            }}>
              <span className="bk-bl" /><span className="bk-br" />
              <div className="row items-baseline justify-between" style={{ marginBottom: 14 }}>
                <span className="eyebrow" style={{ color: cat ? cat.color : 'var(--solar)' }}>
                  Classifier · AQI verdict
                </span>
                <span className="mono muted" style={{ fontSize: 10 }}>EPA piecewise</span>
              </div>

              <div className="row items-baseline gap-16">
                <span className="display" style={{
                  fontSize: 56, lineHeight: 1,
                  color: cat ? cat.color : 'rgba(242,235,221,0.2)',
                  fontFeatureSettings: '"lnum" 1, "tnum" 1',
                }}>
                  {aqi ?? '—'}
                </span>
                <div className="col gap-4">
                  <span className="mono muted" style={{ fontSize: 10, letterSpacing: '0.18em' }}>AQI</span>
                  <span className="display-italic" style={{ fontSize: 20, color: cat ? cat.color : 'rgba(242,235,221,0.2)' }}>
                    {cat ? cat.name : 'awaiting'}
                  </span>
                </div>
              </div>

              <div style={{ marginTop: 18 }}>
                <AqiBar aqi={aqi} />
              </div>
            </div>

            {/* Recommendation */}
            {result?.recommendation ? (
              <RecommendationCard rec={result.recommendation} category={cat?.name} color={cat?.color || 'var(--solar)'} />
            ) : (
              <div className="aero brackets" style={{ padding: 22 }}>
                <span className="bk-bl" /><span className="bk-br" />
                <div style={{ textAlign: 'center', padding: '24px 0' }}>
                  <span className="mono muted" style={{ fontSize: 11, letterSpacing: '0.18em', textTransform: 'uppercase' }}>
                    {phase === 'running' ? 'Computing recommendation…' : 'Run inference to see health guidance'}
                  </span>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>

      <style>{`
        @keyframes scanLine {
          0%, 100% { transform: translateY(-40%); opacity: 0; }
          50%       { transform: translateY(40%);  opacity: 1; }
        }
      `}</style>
    </div>
  )
}
