export default function CoordReadout({ label, value, accent }) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
      <span className="eyebrow muted">{label}</span>
      <span className="mono" style={{ fontSize: 13, color: accent || 'var(--paper)' }}>
        {value ?? '—'}
      </span>
    </div>
  )
}
