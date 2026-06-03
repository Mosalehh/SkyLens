import { ResponsiveContainer, AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ReferenceLine } from 'recharts'
import { aqiToCat, pmToCat } from '../../utils/aqi'

const AQI_BANDS = [
  { y: 0,     y2: 12,   color: '#6B9C5A', label: 'Good'    },
  { y: 12,    y2: 35.4, color: '#E8B53C', label: 'Mod'     },
  { y: 35.4,  y2: 55.4, color: '#E08A3C', label: 'USG'     },
  { y: 55.4,  y2: 150,  color: '#C95B3C', label: 'Bad'     },
  { y: 150,   y2: 250,  color: '#8B3B7A', label: 'V-Bad'   },
]

function CustomTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  const pm = payload[0]?.value
  const cat = pm != null ? pmToCat(pm) : null
  return (
    <div style={{
      background: 'rgba(20,32,43,0.95)', border: `1px solid ${cat?.color || 'rgba(168,191,212,.3)'}`,
      padding: '10px 14px', fontFamily: 'var(--font-mono)', fontSize: 11,
    }}>
      <div style={{ color: 'rgba(242,235,221,.55)', marginBottom: 4, letterSpacing: '0.12em' }}>{label}</div>
      <div style={{ color: cat?.color || '#F2EBDD', fontSize: 16, fontFamily: 'var(--font-display)' }}>
        {pm?.toFixed(1)} µg/m³
      </div>
      {cat && <div style={{ color: cat.color, fontSize: 10, marginTop: 2, textTransform: 'uppercase', letterSpacing: '0.15em' }}>{cat.name}</div>}
    </div>
  )
}

export default function ForecastChart({ trajectoryPm, hourIdx, cityLabel, horizonHours }) {
  if (!trajectoryPm?.length) return null

  const data = trajectoryPm.map((pm, i) => ({
    h: `+${horizonHours[i]}h`,
    pm: pm != null ? +pm.toFixed(2) : null,
    idx: i,
  }))

  const maxVal = Math.max(...trajectoryPm.filter(Boolean), 80)
  const domain = [0, Math.ceil(maxVal * 1.15)]

  return (
    <div style={{ width: '100%' }}>
      <ResponsiveContainer width="100%" height={180}>
        <AreaChart data={data} margin={{ top: 8, right: 8, left: -24, bottom: 0 }}>
          <defs>
            <linearGradient id="pmGrad" x1="0" x2="0" y1="0" y2="1">
              <stop offset="0%"   stopColor="#E8B53C" stopOpacity={0.5} />
              <stop offset="100%" stopColor="#E8B53C" stopOpacity={0}   />
            </linearGradient>
          </defs>

          {/* AQI background bands */}
          {AQI_BANDS.map(b => (
            <CartesianGrid key={b.label} horizontal={false} vertical={false} />
          ))}

          <CartesianGrid strokeDasharray="2 4" stroke="rgba(168,191,212,0.1)" />

          <XAxis
            dataKey="h"
            interval={3}
            tick={{ fontFamily: 'var(--font-mono)', fontSize: 9, fill: 'rgba(168,191,212,0.5)', letterSpacing: '0.1em' }}
            axisLine={{ stroke: 'rgba(168,191,212,0.15)' }}
            tickLine={false}
          />
          <YAxis
            domain={domain}
            tick={{ fontFamily: 'var(--font-mono)', fontSize: 9, fill: 'rgba(168,191,212,0.5)' }}
            axisLine={false} tickLine={false}
          />

          <Tooltip content={<CustomTooltip />} />

          {/* Day separators */}
          {[8, 16].map(i => (
            <ReferenceLine
              key={i} x={`+${horizonHours[i]}h`}
              stroke="rgba(168,191,212,0.2)" strokeDasharray="3 3"
              label={{ value: `D${i === 8 ? 2 : 3}`, position: 'insideTopRight', fill: 'rgba(168,191,212,0.5)', fontSize: 9 }}
            />
          ))}

          {/* Current time */}
          <ReferenceLine
            x={`+${horizonHours[hourIdx]}h`}
            stroke="rgba(242,235,221,0.6)" strokeWidth={1}
          />

          <Area
            type="monotone"
            dataKey="pm"
            stroke="#E8B53C"
            strokeWidth={1.5}
            fill="url(#pmGrad)"
            dot={(props) => {
              const { cx, cy, index } = props
              if (index !== hourIdx) return <circle key={index} cx={cx} cy={cy} r={2} fill="#E8B53C" fillOpacity={0.5} />
              return <circle key={index} cx={cx} cy={cy} r={5} fill="#F2EBDD" stroke="#E8B53C" strokeWidth={1.5} />
            }}
            activeDot={{ r: 5, fill: '#F2EBDD', stroke: '#E8B53C', strokeWidth: 1.5 }}
          />
        </AreaChart>
      </ResponsiveContainer>

      <div className="row justify-between mono" style={{ marginTop: 6, fontSize: 9, color: 'rgba(168,191,212,0.5)' }}>
        <span>+3h</span>
        <span style={{ color: 'rgba(242,235,221,0.4)' }}>72-hour forecast · {cityLabel}</span>
        <span>+72h</span>
      </div>
    </div>
  )
}
