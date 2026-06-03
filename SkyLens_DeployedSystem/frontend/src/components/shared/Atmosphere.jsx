export default function Atmosphere() {
  return (
    <div className="atmosphere">
      <svg
        style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', opacity: 0.14, mixBlendMode: 'screen', pointerEvents: 'none' }}
        viewBox="0 0 1600 900"
        preserveAspectRatio="xMidYMid slice"
      >
        {Array.from({ length: 22 }).map((_, i) => (
          <ellipse
            key={i}
            cx="50%" cy="100%"
            rx={200 + i * 70} ry={60 + i * 20}
            fill="none"
            stroke="#E8B53C"
            strokeWidth={i % 5 === 0 ? 0.6 : 0.3}
            strokeDasharray={i % 3 === 0 ? undefined : '2 3'}
          />
        ))}
      </svg>
    </div>
  )
}
