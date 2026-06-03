export const AQI_CATS = [
  { name: 'Good',                           short: 'GOOD', color: '#6B9C5A', maxPm: 12.0,   maxAqi: 50  },
  { name: 'Moderate',                       short: 'MOD',  color: '#E8B53C', maxPm: 35.4,   maxAqi: 100 },
  { name: 'Unhealthy for Sensitive Groups', short: 'USG',  color: '#E08A3C', maxPm: 55.4,   maxAqi: 150 },
  { name: 'Unhealthy',                      short: 'BAD',  color: '#C95B3C', maxPm: 150.4,  maxAqi: 200 },
  { name: 'Very Unhealthy',                 short: 'VBAD', color: '#8B3B7A', maxPm: 250.4,  maxAqi: 300 },
  { name: 'Hazardous',                      short: 'HAZ',  color: '#6B2535', maxPm: 500.0,  maxAqi: 500 },
]

const BP = [
  [0,     12.0,   0,  50],
  [12.1,  35.4,  51, 100],
  [35.5,  55.4, 101, 150],
  [55.5, 150.4, 151, 200],
  [150.5, 250.4, 201, 300],
  [250.5, 500.4, 301, 500],
]

export function pmToAqi(pm) {
  if (pm == null) return null
  pm = Math.max(0, Math.min(pm, 500.4))
  for (const [bpl, bph, il, ih] of BP) {
    if (pm >= bpl && pm <= bph)
      return Math.round((ih - il) / (bph - bpl) * (pm - bpl) + il)
  }
  return 500
}

export function pmToCat(pm) {
  if (pm == null) return null
  for (const cat of AQI_CATS) {
    if (pm <= cat.maxPm) return cat
  }
  return AQI_CATS[AQI_CATS.length - 1]
}

export function aqiToCat(aqi) {
  if (aqi == null) return null
  for (const cat of AQI_CATS) {
    if (aqi <= cat.maxAqi) return cat
  }
  return AQI_CATS[AQI_CATS.length - 1]
}
