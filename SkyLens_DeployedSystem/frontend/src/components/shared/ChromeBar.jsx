import { useState, useEffect } from 'react'
import Icon from './Icon'

export default function ChromeBar({ onBack, module, stats = [] }) {
  const [utc, setUtc] = useState('')
  useEffect(() => {
    const tick = () => setUtc(new Date().toISOString().slice(11, 19) + ' UTC')
    tick()
    const id = setInterval(tick, 1000)
    return () => clearInterval(id)
  }, [])

  return (
    <div className="chrome-bar">
      {onBack ? (
        <button
          onClick={onBack}
          className="row items-center gap-12"
          style={{ background: 'transparent', border: 'none', color: 'var(--paper)' }}
        >
          <Icon name="back" size={16} />
          <span className="mono" style={{ fontSize: 10.5, letterSpacing: '0.2em', textTransform: 'uppercase' }}>
            Sky<em style={{ fontStyle: 'italic', color: 'var(--solar)' }}>Lens</em> · return
          </span>
        </button>
      ) : (
        <div className="brand">
          <span className="mark">Sky<em>Lens</em></span>
          <span className="mono muted" style={{ fontSize: 10, letterSpacing: '0.2em', textTransform: 'uppercase' }}>
            · Atmospheric Intelligence
          </span>
        </div>
      )}

      <div className="meta">
        {module && <span><span className="live-dot" /> &nbsp; {module}</span>}
        {stats.map((s, i) => <span key={i}>{s}</span>)}
        <span>{utc}</span>
        {!onBack && <span>BUE</span>}
      </div>
    </div>
  )
}
