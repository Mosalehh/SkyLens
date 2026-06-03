export default function Icon({ name, size = 14 }) {
  const p = { width: size, height: size, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', strokeWidth: '1.4', strokeLinecap: 'round', strokeLinejoin: 'round' }
  switch (name) {
    case 'arrow-right': return <svg {...p}><line x1="4" y1="12" x2="20" y2="12"/><polyline points="14 6 20 12 14 18"/></svg>
    case 'back':        return <svg {...p}><path d="M19 12H6"/><polyline points="11 6 5 12 11 18"/></svg>
    case 'upload':      return <svg {...p}><path d="M12 3v13"/><polyline points="7 8 12 3 17 8"/><path d="M4 17v3h16v-3"/></svg>
    case 'camera':      return <svg {...p}><path d="M3 8h3l2-3h8l2 3h3v11H3z"/><circle cx="12" cy="13" r="3.5"/></svg>
    case 'satellite':   return <svg {...p}><polygon points="3 9 9 3 15 9 9 15"/><line x1="9" y1="15" x2="15" y2="21"/><path d="M15 21q3 0 6-3"/><path d="M12 12q3 0 6-3"/></svg>
    case 'spark':       return <svg {...p}><path d="M12 3v6M12 15v6M3 12h6M15 12h6M5.6 5.6l4.2 4.2M14.2 14.2l4.2 4.2M5.6 18.4l4.2-4.2M14.2 9.8l4.2-4.2"/></svg>
    case 'play':        return <svg {...p}><polygon points="6 4 20 12 6 20 6 4" fill="currentColor"/></svg>
    case 'pause':       return <svg {...p}><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>
    case 'map':         return <svg {...p}><polygon points="3 6 9 4 15 6 21 4 21 18 15 20 9 18 3 20"/><line x1="9" y1="4" x2="9" y2="18"/><line x1="15" y1="6" x2="15" y2="20"/></svg>
    case 'info':        return <svg {...p}><circle cx="12" cy="12" r="9"/><line x1="12" y1="11" x2="12" y2="17"/><circle cx="12" cy="7.5" r="0.6" fill="currentColor"/></svg>
    case 'check':       return <svg {...p}><polyline points="20 6 9 17 4 12"/></svg>
    case 'x':           return <svg {...p}><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
    case 'wind':        return <svg {...p}><path d="M3 8h11a3 3 0 1 0-3-3"/><path d="M3 14h15a3 3 0 1 1-3 3"/><path d="M3 11h7"/></svg>
    default:            return null
  }
}
