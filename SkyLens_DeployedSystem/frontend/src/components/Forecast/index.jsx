import { useState, useEffect, useMemo, useCallback } from 'react'
import axios from 'axios'
import ChromeBar from '../shared/ChromeBar'
import CoordReadout from '../shared/CoordReadout'
import Icon from '../shared/Icon'
import EgyptMap from './EgyptMap'
import ForecastChart from './ForecastChart'
import { pmToCat, pmToAqi, AQI_CATS } from '../../utils/aqi'

// ── AQI legend ────────────────────────────────────────────────────────────────
function AqiLegend() {
  return (
    <div className="row gap-6 items-center" style={{ flexWrap: 'wrap' }}>
      {AQI_CATS.map(c => (
        <div key={c.name} className="row items-center gap-6" style={{
          padding: '4px 8px', background: 'rgba(11,22,32,0.5)',
          border: `1px solid ${c.color}`,
        }}>
          <span style={{ width: 8, height: 8, background: c.color, display: 'inline-block', borderRadius: 1 }} />
          <span className="mono" style={{ fontSize: 9, letterSpacing: '0.14em', textTransform: 'uppercase', color: 'rgba(242,235,221,0.85)' }}>
            {c.short}
          </span>
        </div>
      ))}
    </div>
  )
}

// ── City card ─────────────────────────────────────────────────────────────────
function CityCard({ city, hourIdx, selected, onSelect, horizonHours }) {
  const cat = pmToCat(city.pm25_now)
  return (
    <button
      onClick={() => onSelect(city)}
      style={{
        textAlign: 'left', padding: '12px 14px',
        background: selected ? 'rgba(232,181,60,0.07)' : 'transparent',
        border: selected ? '1px solid rgba(232,181,60,0.5)' : '1px solid rgba(168,191,212,0.14)',
        color: 'inherit', cursor: 'pointer',
        transition: 'all 0.2s',
      }}
    >
      <div className="row items-baseline justify-between">
        <span className="serif" style={{ fontSize: 15, color: 'var(--paper)' }}>{city.name}</span>
        <span style={{ width: 8, height: 8, background: cat.color, borderRadius: '50%' }} />
      </div>
      <div className="mono" style={{ fontSize: 20, color: 'var(--paper)', marginTop: 4, fontFeatureSettings: '"lnum" 1, "tnum" 1' }}>
        {city.pm25_now?.toFixed(1)}
        <span style={{ fontSize: 9, marginLeft: 4, color: 'rgba(242,235,221,.5)' }}>µg/m³</span>
      </div>
      <div className="mono" style={{ fontSize: 9, color: cat.color, letterSpacing: '0.14em', textTransform: 'uppercase', marginTop: 2 }}>
        {cat.name}
      </div>

      {/* Sparkline */}
      {city.trajectory_pm25 && (
        <svg viewBox="0 0 100 24" style={{ width: '100%', height: 24, display: 'block', marginTop: 6 }}>
          {(() => {
            const vals = city.trajectory_pm25.filter(v => v != null)
            const max = Math.max(...vals, 60)
            const pts = city.trajectory_pm25.map((v, i) => {
              const x = 2 + (i / 23) * 96
              const y = 22 - ((v ?? 0) / max) * 20
              return [x, y]
            })
            const path = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p[0]} ${p[1]}`).join(' ')
            return (
              <>
                <path d={path} fill="none" stroke={cat.color} strokeWidth="0.7" />
                <circle
                  cx={pts[hourIdx]?.[0]} cy={pts[hourIdx]?.[1]}
                  r="1.5" fill="#F2EBDD" stroke={cat.color} strokeWidth="0.5"
                />
                <line x1={pts[hourIdx]?.[0]} y1="0" x2={pts[hourIdx]?.[0]} y2="24"
                  stroke="rgba(242,235,221,.25)" strokeWidth="0.4" />
              </>
            )
          })()}
        </svg>
      )}
    </button>
  )
}

// ── Temporal scrubber ─────────────────────────────────────────────────────────
function Scrubber({ hourIdx, setHourIdx, playing, setPlaying }) {
  const hours = Array.from({ length: 24 }, (_, i) => (i + 1) * 3)
  return (
    <div className="row items-center gap-16">
      <button
        onClick={() => setPlaying(p => !p)}
        style={{
          width: 44, height: 44, flexShrink: 0,
          background: playing ? 'rgba(107,156,90,0.18)' : 'var(--chloro)',
          color: playing ? 'var(--chloro)' : 'var(--ink)',
          border: '1px solid var(--chloro)',
          display: 'flex', alignItems: 'center', justifyContent: 'center',
        }}
      >
        <Icon name={playing ? 'pause' : 'play'} size={16} />
      </button>

      <div style={{ flex: 1, position: 'relative', height: 44 }}>
        {/* Track */}
        <div style={{ position: 'absolute', top: 21, left: 0, right: 0, height: 2, background: 'rgba(168,191,212,0.2)' }} />
        {/* Filled */}
        <div style={{
          position: 'absolute', top: 21, left: 0,
          width: `${(hourIdx / 23) * 100}%`, height: 2,
          background: 'var(--chloro)',
          transition: 'width 0.35s ease',
        }} />
        {/* Day ticks */}
        {[0, 7, 15, 23].map((i, di) => (
          <div key={i} style={{ position: 'absolute', left: `${(i / 23) * 100}%`, top: 14, transform: 'translateX(-50%)' }}>
            <div style={{ width: 1, height: 12, background: hourIdx >= i ? 'var(--chloro)' : 'rgba(168,191,212,0.4)' }} />
            <span className="mono" style={{
              fontSize: 8, color: 'rgba(242,235,221,0.5)', letterSpacing: '0.14em',
              display: 'block', marginTop: 3, transform: 'translateX(-50%)',
              position: 'absolute', left: '50%', whiteSpace: 'nowrap',
            }}>
              {di === 0 ? 'Now' : `+${hours[i]}h`}
            </span>
          </div>
        ))}
        {/* Step ticks */}
        {hours.map((_, i) => (
          <div key={i} style={{
            position: 'absolute', left: `${(i / 23) * 100}%`, top: 20,
            transform: 'translateX(-50%)', width: 1, height: 4,
            background: 'rgba(168,191,212,0.3)',
          }} />
        ))}
        {/* Diamond thumb */}
        <div style={{
          position: 'absolute',
          left: `${(hourIdx / 23) * 100}%`,
          top: 14, transform: 'translateX(-50%)',
          pointerEvents: 'none',
          transition: 'left 0.35s ease',
        }}>
          <div style={{
            width: 14, height: 14,
            background: 'var(--solar)',
            boxShadow: '0 0 0 4px rgba(232,181,60,0.18)',
            transform: 'rotate(45deg)',
          }} />
        </div>
        {/* Invisible range input */}
        <input
          type="range" min="0" max="23" step="1" value={hourIdx}
          onChange={e => { setHourIdx(+e.target.value); setPlaying(false) }}
          style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', opacity: 0, cursor: 'pointer' }}
        />
      </div>

      <div className="col items-end gap-2" style={{ width: 100, flexShrink: 0 }}>
        <span className="mono" style={{ fontSize: 20, color: 'var(--solar)', letterSpacing: '0.06em' }}>
          T+{((hourIdx + 1) * 3).toString().padStart(2, '0')}h
        </span>
        <span className="mono muted" style={{ fontSize: 10 }}>step {hourIdx + 1}/24</span>
      </div>
    </div>
  )
}

// ── Main Forecast ─────────────────────────────────────────────────────────────
export default function Forecast({ onBack }) {
  const [forecastData, setForecastData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [hourIdx, setHourIdx] = useState(0)
  const [playing, setPlaying] = useState(true)
  const [selectedCity, setSelectedCity] = useState(null)

  // Fetch forecast
  useEffect(() => {
    axios.get('/api/forecast')
      .then(r => {
        setForecastData(r.data)
        if (r.data.cities?.length) setSelectedCity(r.data.cities[0])
        setLoading(false)
      })
      .catch(e => { setError('Failed to load forecast data.'); setLoading(false) })
  }, [])

  // Auto-play
  useEffect(() => {
    if (!playing) return
    const id = setInterval(() => setHourIdx(h => (h + 1) % 24), 700)
    return () => clearInterval(id)
  }, [playing])

  const handleCitySelect = useCallback(city => setSelectedCity(city), [])

  const domainStats = useMemo(() => {
    if (!forecastData) return null
    const grid = forecastData.pm25_forecast[hourIdx]
    let count = 0, sum = 0, maxV = 0, hazardous = 0
    for (const row of grid) for (const v of row) {
      if (v == null) continue
      count++; sum += v
      if (v > maxV) maxV = v
      if (v > 150.4) hazardous++
    }
    return { mean: count ? sum / count : 0, max: maxV, hazardous, count }
  }, [forecastData, hourIdx])

  const cityNow = useMemo(() => {
    if (!selectedCity || !forecastData) return selectedCity
    const c = forecastData.cities.find(c => c.name === selectedCity.name)
    if (!c) return selectedCity
    return { ...c, pm25_now: c.trajectory_pm25[hourIdx], aqi_now: c.trajectory_aqi[hourIdx] }
  }, [forecastData, selectedCity, hourIdx])

  const selectedCat = cityNow ? pmToCat(cityNow.pm25_now) : null

  const timeLabel = useMemo(() => {
    if (!forecastData) return ''
    try {
      const base = new Date(forecastData.base_time)
      const t = new Date(base.getTime() + (hourIdx + 1) * 3 * 3600 * 1000)
      return t.toISOString().slice(0, 16).replace('T', ' · ') + ' UTC'
    } catch { return `T+${(hourIdx + 1) * 3}h` }
  }, [forecastData, hourIdx])

  if (loading) return (
    <div className="page page-enter" style={{ minHeight: '100vh', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
      <div className="col items-center gap-16">
        <span className="live-dot" />
        <span className="mono muted" style={{ fontSize: 12, letterSpacing: '0.2em', textTransform: 'uppercase' }}>Loading forecast…</span>
      </div>
    </div>
  )

  if (error) return (
    <div className="page page-enter" style={{ minHeight: '100vh', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
      <span className="mono" style={{ color: 'var(--ember)', fontSize: 13 }}>{error}</span>
    </div>
  )

  return (
    <div className="page page-enter" style={{ position: 'relative', minHeight: '100vh' }}>
      <ChromeBar
        onBack={onBack}
        module="Module 02 — Forecast"
        stats={['ST-KAN · CNN+Transformer+KAN', 'Cairo RMSE 18.71 µg/m³', '+3h → +72h']}
      />

      <div style={{ position: 'relative', zIndex: 2, maxWidth: 1480, margin: '0 auto', padding: '32px 32px 60px' }}>

        {/* Title row */}
        <div className="row items-baseline justify-between rise" style={{ marginBottom: 24 }}>
          <div>
            <span className="eyebrow" style={{ color: 'var(--chloro)' }}>§ 02 · Forecast</span>
            <h2 className="display" style={{ margin: '10px 0 4px', fontSize: 56, color: 'var(--paper)', lineHeight: 1 }}>
              The <span className="display-italic" style={{ color: 'var(--chloro)' }}>ST-KAN</span> instrument
            </h2>
            <p className="serif muted" style={{ margin: 0, fontSize: 16, maxWidth: 720 }}>
              MERRA-2 aerosols and ERA5 meteorology flow through a spatial CNN, a per-cell
              Transformer, and a Kolmogorov-Arnold decoder — projecting PM<sub>2.5</sub> across
              Egypt, three hours at a time, for three days.
            </p>
          </div>
          <div className="col gap-8 text-right">
            <span className="eyebrow muted">Architecture</span>
            <span className="mono" style={{ fontSize: 12, color: 'var(--chloro)' }}>
              CNN(3×3) → Transformer(2L·4H) → KAN(5g·o3)
            </span>
            <span className="mono muted" style={{ fontSize: 11 }}>316.8K params · 2× T4</span>
          </div>
        </div>

        {/* Main grid */}
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 420px', gap: 24, alignItems: 'start' }}>

          {/* LEFT: Map + scrubber + cities */}
          <div className="col gap-16 rise d1">

            {/* Map panel */}
            <div className="aero brackets" style={{ padding: 22 }}>
              <span className="bk-bl" /><span className="bk-br" />

              <div className="row items-baseline justify-between" style={{ marginBottom: 14 }}>
                <div>
                  <span className="eyebrow" style={{ color: 'var(--chloro)' }}>
                    ◐ Domain forecast · T+{((hourIdx + 1) * 3).toString().padStart(2, '0')}h
                  </span>
                  <h3 className="display" style={{ margin: '4px 0 0', fontSize: 24, color: 'var(--paper)' }}>
                    {timeLabel}
                  </h3>
                </div>
                {domainStats && (
                  <div className="col gap-6 items-end">
                    <CoordReadout label="Domain mean" value={`${domainStats.mean.toFixed(1)} µg/m³`} accent="var(--paper)" />
                    <CoordReadout
                      label="Cells > USG"
                      value={`${domainStats.hazardous} / ${domainStats.count}`}
                      accent={domainStats.hazardous > 30 ? 'var(--ember)' : 'var(--chloro)'}
                    />
                  </div>
                )}
              </div>

              {/* Leaflet map */}
              <div style={{ background: '#0B1620', border: '1px solid rgba(168,191,212,0.18)', height: 460 }}>
                <EgyptMap
                  forecastData={forecastData}
                  hourIdx={hourIdx}
                  onCitySelect={handleCitySelect}
                  selectedCity={selectedCity}
                />
              </div>

              {/* AQI legend */}
              <div className="row items-center justify-between" style={{ marginTop: 14 }}>
                <span className="eyebrow muted">US-EPA AQI · click any marker</span>
                <AqiLegend />
              </div>
            </div>

            {/* Scrubber */}
            <div className="aero" style={{ padding: 22 }}>
              <div className="row items-center justify-between" style={{ marginBottom: 14 }}>
                <span className="eyebrow" style={{ color: 'var(--chloro)' }}>◇ Temporal control</span>
                <span className="mono muted" style={{ fontSize: 11 }}>24 steps × 3 h · LOOKBACK 56</span>
              </div>
              <Scrubber hourIdx={hourIdx} setHourIdx={setHourIdx} playing={playing} setPlaying={setPlaying} />
            </div>

            {/* City cards strip */}
            {forecastData?.cities && (
              <div className="aero brackets" style={{ padding: 22 }}>
                <span className="bk-bl" /><span className="bk-br" />
                <div className="row items-baseline justify-between" style={{ marginBottom: 14 }}>
                  <span className="eyebrow" style={{ color: 'var(--chloro)' }}>◇ Per-city trajectory</span>
                  <span className="mono muted" style={{ fontSize: 11 }}>µg/m³</span>
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 10 }}>
                  {forecastData.cities.map(city => (
                    <CityCard
                      key={city.name}
                      city={{ ...city, pm25_now: city.trajectory_pm25[hourIdx], aqi_now: city.trajectory_aqi[hourIdx] }}
                      hourIdx={hourIdx}
                      selected={selectedCity?.name === city.name}
                      onSelect={handleCitySelect}
                      horizonHours={forecastData.horizon_hours}
                    />
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* RIGHT: Cell detail */}
          <div className="col gap-16 rise d2">

            {/* Big number */}
            <div className="aero brackets" style={{ padding: 24, borderColor: selectedCat?.color || 'rgba(168,191,212,0.18)', transition: 'border-color 0.5s' }}>
              <span className="bk-bl" /><span className="bk-br" />

              <div className="row items-baseline justify-between" style={{ marginBottom: 12 }}>
                <span className="eyebrow" style={{ color: selectedCat?.color || 'var(--chloro)' }}>◇ Cell focus</span>
                <span className="mono muted" style={{ fontSize: 10 }}>
                  {cityNow ? `${cityNow.lat?.toFixed(2)}°N · ${cityNow.lon?.toFixed(2)}°E` : '—'}
                </span>
              </div>

              <h3 className="display" style={{ margin: '4px 0 0', fontSize: 36, color: 'var(--paper)', lineHeight: 1 }}>
                {cityNow?.name || 'Select a city'}
              </h3>
              <p className="display-italic" style={{ margin: '6px 0 16px', color: selectedCat?.color || 'var(--haze)', fontSize: 16 }}>
                {cityNow?.char || 'Click a city marker or card'}
              </p>

              <div className="row items-baseline gap-16">
                <span className="bignum" style={{ color: 'var(--paper)', fontSize: 72 }}>
                  {cityNow?.pm25_now?.toFixed(1) ?? '—'}
                  {cityNow && <sub>µg/m³</sub>}
                </span>
              </div>

              <div className="divider" style={{ margin: '14px 0' }} />

              <div className="row items-baseline gap-24" style={{ flexWrap: 'wrap' }}>
                <CoordReadout label="AQI"       value={cityNow?.aqi_now ?? '—'}           accent={selectedCat?.color} />
                <CoordReadout label="Verdict"   value={selectedCat?.name ?? '—'}          accent={selectedCat?.color} />
                <CoordReadout label="±RMSE"     value="Cairo 18.71 µg/m³"                 accent="var(--haze)" />
              </div>
            </div>

            {/* 72h chart */}
            {cityNow && forecastData && (
              <div className="aero brackets" style={{ padding: 22 }}>
                <span className="bk-bl" /><span className="bk-br" />
                <div className="row items-baseline justify-between" style={{ marginBottom: 14 }}>
                  <span className="eyebrow" style={{ color: 'var(--chloro)' }}>◇ 72-hour trajectory</span>
                  <span className="mono muted" style={{ fontSize: 10 }}>24 × 3h steps</span>
                </div>
                <ForecastChart
                  trajectoryPm={cityNow.trajectory_pm25}
                  hourIdx={hourIdx}
                  cityLabel={cityNow.name}
                  horizonHours={forecastData.horizon_hours}
                />
              </div>
            )}

            {/* KAN feature attribution */}
            <div className="aero brackets" style={{ padding: 22 }}>
              <span className="bk-bl" /><span className="bk-br" />
              <div className="row items-baseline justify-between" style={{ marginBottom: 14 }}>
                <span className="eyebrow" style={{ color: 'var(--chloro)' }}>◇ KAN top splines · driving features</span>
                <span className="mono muted" style={{ fontSize: 10 }}>nonlinear · max 0.085</span>
              </div>
              <div className="col gap-10">
                {[
                  { d: '16', n: 'DUSMASS25',   imp: 0.228 },
                  { d: '46', n: 'BLH × NO₂',  imp: 0.184 },
                  { d: '08', n: 'u10 × SO₄',  imp: 0.151 },
                  { d: '33', n: 'doy_sin/cos', imp: 0.119 },
                  { d: '21', n: 'BCSMASS',     imp: 0.097 },
                ].map((row, i) => (
                  <div key={row.d} className="row items-center gap-12">
                    <span className="mono" style={{ fontSize: 10, color: 'var(--solar)', width: 24 }}>d{row.d}</span>
                    <span className="serif" style={{ fontSize: 14, color: 'var(--paper)', width: 110 }}>{row.n}</span>
                    <div style={{ flex: 1, height: 7, background: 'rgba(168,191,212,0.12)' }}>
                      <div style={{
                        height: '100%', width: `${(row.imp / 0.228) * 100}%`,
                        background: 'linear-gradient(90deg, var(--chloro), var(--solar))',
                        animation: `barGrow 0.8s cubic-bezier(0.2,0.7,0.2,1) ${i * 0.08}s both`,
                      }} />
                    </div>
                    <span className="mono" style={{ fontSize: 10, color: 'rgba(242,235,221,0.7)', width: 36, textAlign: 'right' }}>
                      {row.imp.toFixed(3)}
                    </span>
                  </div>
                ))}
              </div>
            </div>

            {/* Provenance */}
            <div className="paper-panel" style={{ padding: 18 }}>
              <span className="eyebrow" style={{ color: 'var(--ink)', display: 'block', marginBottom: 12 }}>◇ Provenance · this forecast</span>
              <div className="col gap-6" style={{ fontFamily: 'var(--font-mono)', fontSize: 11, color: 'var(--ink)' }}>
                {[
                  ['MERRA-2', 'M2T1NXAER · 56 vars · 3h'],
                  ['ERA5',    '9 vars · 0.25° → 0.5°'],
                  ['Lookback','168 h · 56 steps'],
                  ['Horizon', '72 h · 24 steps'],
                  ['Grid',    '20×20 · ~50 km/cell'],
                  ['Test set','Oct 2024 – Jun 2025'],
                ].map(([k, v]) => (
                  <div key={k} className="row justify-between">
                    <span style={{ opacity: 0.6 }}>{k}</span><span>{v}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>

      <style>{`
        @keyframes barGrow {
          from { transform: scaleX(0); transform-origin: left; }
          to   { transform: scaleX(1); transform-origin: left; }
        }
      `}</style>
    </div>
  )
}
