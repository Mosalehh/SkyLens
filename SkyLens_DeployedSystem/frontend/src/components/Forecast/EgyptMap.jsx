import { useEffect, useRef } from 'react'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'

// ── AQI colour ramp (smooth linear interpolation between breakpoints) ────────
const COLOR_STOPS = [
  [0,    [107, 156,  90]],  // Good        #6B9C5A
  [12,   [232, 181,  60]],  // Moderate    #E8B53C
  [35.4, [224, 138,  60]],  // USG         #E08A3C
  [55.4, [201,  91,  60]],  // Unhealthy   #C95B3C
  [150.4,[139,  59, 122]],  // Very bad    #8B3B7A
  [250.4,[107,  37,  53]],  // Hazardous   #6B2535
  [500,  [107,  37,  53]],
]

function pmToRgb(pm) {
  for (let i = 0; i < COLOR_STOPS.length - 1; i++) {
    const [lo, clo] = COLOR_STOPS[i]
    const [hi, chi] = COLOR_STOPS[i + 1]
    if (pm <= hi) {
      const t = Math.max(0, Math.min(1, (pm - lo) / (hi - lo)))
      return [
        Math.round(clo[0] + t * (chi[0] - clo[0])),
        Math.round(clo[1] + t * (chi[1] - clo[1])),
        Math.round(clo[2] + t * (chi[2] - clo[2])),
      ]
    }
  }
  return [107, 37, 53]
}

// ── Fill null (sea) cells with IDW from nearest valid cells ──────────────────
function fillGrid(pmGrid) {
  const R = pmGrid.length, C = pmGrid[0].length
  const valid = []
  for (let r = 0; r < R; r++)
    for (let c = 0; c < C; c++)
      if (pmGrid[r][c] != null) valid.push([r, c, pmGrid[r][c]])

  return pmGrid.map((row, r) =>
    row.map((v, c) => {
      if (v != null) return v
      // Inverse-distance weighted average of the 4 nearest valid cells
      const ranked = valid
        .map(([vr, vc, val]) => ({ d2: (r - vr) ** 2 + (c - vc) ** 2, val }))
        .sort((a, b) => a.d2 - b.d2)
        .slice(0, 4)
      const wsum = ranked.reduce((s, x) => s + 1 / (x.d2 || 0.001), 0)
      return ranked.reduce((s, x) => s + x.val / (x.d2 || 0.001), 0) / wsum
    })
  )
}

// ── Bilinear interpolation over the filled 20×20 grid ───────────────────────
function bilinear(filled, gridLats, gridLons, lat, lon) {
  const DLAT = 0.5, DLON = 0.625
  const rf = (lat - gridLats[0]) / DLAT
  const cf = (lon - gridLons[0]) / DLON
  const r0 = Math.max(0, Math.min(18, Math.floor(rf)))
  const c0 = Math.max(0, Math.min(18, Math.floor(cf)))
  const r1 = r0 + 1, c1 = c0 + 1
  const tr = rf - r0, tc = cf - c0
  return (
    filled[r0][c0] * (1 - tr) * (1 - tc) +
    filled[r1][c0] *      tr  * (1 - tc) +
    filled[r0][c1] * (1 - tr) *      tc  +
    filled[r1][c1] *      tr  *      tc
  )
}

// ── Single-pass separable box blur ───────────────────────────────────────────
function boxBlur(data, W, H, r) {
  const tmp = new Uint8ClampedArray(data.length)
  // horizontal
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let rr = 0, g = 0, b = 0, a = 0, n = 0
      for (let dx = -r; dx <= r; dx++) {
        const nx = Math.max(0, Math.min(W - 1, x + dx))
        const i = (y * W + nx) * 4
        rr += data[i]; g += data[i + 1]; b += data[i + 2]; a += data[i + 3]; n++
      }
      const i = (y * W + x) * 4
      tmp[i] = rr / n; tmp[i+1] = g / n; tmp[i+2] = b / n; tmp[i+3] = a / n
    }
  }
  const out = new Uint8ClampedArray(data.length)
  // vertical
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let rr = 0, g = 0, b = 0, a = 0, n = 0
      for (let dy = -r; dy <= r; dy++) {
        const ny = Math.max(0, Math.min(H - 1, y + dy))
        const i = (ny * W + x) * 4
        rr += tmp[i]; g += tmp[i + 1]; b += tmp[i + 2]; a += tmp[i + 3]; n++
      }
      const i = (y * W + x) * 4
      out[i] = rr / n; out[i+1] = g / n; out[i+2] = b / n; out[i+3] = a / n
    }
  }
  return out
}

// ── Build the interpolated heatmap PNG ───────────────────────────────────────
// Canvas covers the full grid extent (including half-cell padding at each edge)
const LAT_S = 21.75, LAT_N = 31.75   // 22.0 ± 0.25
const LON_W = 24.69, LON_E = 37.19   // 25.0-0.31 … 36.875+0.31
const CANVAS_W = 600, CANVAS_H = 600

function buildHeatDataUrl(pmGrid, gridLats, gridLons) {
  const filled = fillGrid(pmGrid)
  const canvas = document.createElement('canvas')
  canvas.width = CANVAS_W; canvas.height = CANVAS_H
  const ctx = canvas.getContext('2d')
  const imgData = ctx.createImageData(CANVAS_W, CANVAS_H)

  for (let py = 0; py < CANVAS_H; py++) {
    // py=0 → LAT_N (north), py=H-1 → LAT_S (south)
    const lat = LAT_N - (py / (CANVAS_H - 1)) * (LAT_N - LAT_S)
    for (let px = 0; px < CANVAS_W; px++) {
      const lon = LON_W + (px / (CANVAS_W - 1)) * (LON_E - LON_W)
      const pm = bilinear(filled, gridLats, gridLons, lat, lon)
      const [r, g, b] = pmToRgb(pm)
      const i = (py * CANVAS_W + px) * 4
      imgData.data[i] = r; imgData.data[i+1] = g; imgData.data[i+2] = b
      imgData.data[i+3] = 172  // ~67% opacity
    }
  }

  // Two-pass box blur (radius 6) → smooth IQAir-like gradients
  const blurred = boxBlur(imgData.data, CANVAS_W, CANVAS_H, 6)
  const smoothed = new ImageData(new Uint8ClampedArray(blurred), CANVAS_W, CANVAS_H)
  ctx.putImageData(smoothed, 0, 0)
  return canvas.toDataURL('image/png')
}

// ── City icon ────────────────────────────────────────────────────────────────
const AQI_CATS = [
  { name: 'Good',      color: '#6B9C5A', maxPm: 12   },
  { name: 'Mod',       color: '#E8B53C', maxPm: 35.4 },
  { name: 'USG',       color: '#E08A3C', maxPm: 55.4 },
  { name: 'Unhealthy', color: '#C95B3C', maxPm: 150.4},
  { name: 'V-Bad',     color: '#8B3B7A', maxPm: 250.4},
  { name: 'Hazardous', color: '#6B2535', maxPm: 500  },
]
function getCat(pm) {
  for (const c of AQI_CATS) if (pm <= c.maxPm) return c
  return AQI_CATS[AQI_CATS.length - 1]
}

function cityIcon(color, selected) {
  const sz = selected ? 14 : 10, anchor = sz / 2
  return L.divIcon({
    className: '',
    html: `<div style="
      width:${sz}px;height:${sz}px;border-radius:50%;
      background:${color};border:2px solid #F2EBDD;
      box-shadow:0 0 0 ${selected ? 4 : 2}px ${color}66,0 2px 8px rgba(0,0,0,.6);
      transition:all .25s
    "></div>`,
    iconSize: [sz, sz], iconAnchor: [anchor, anchor],
  })
}

// ── Component ────────────────────────────────────────────────────────────────
export default function EgyptMap({ forecastData, hourIdx, onCitySelect, selectedCity }) {
  const containerRef  = useRef(null)
  const mapRef        = useRef(null)
  const overlayRef    = useRef(null)
  const markersRef    = useRef([])

  // Init Leaflet map once
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return

    const map = L.map(containerRef.current, {
      center: [27.0, 30.5],
      zoom: 6,
      zoomControl: true,
      attributionControl: false,
      maxBounds: [[18, 20], [36, 42]],
    })

    // Base: dark tiles WITHOUT labels
    L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_nolabels/{z}/{x}/{y}{r}.png', {
      subdomains: 'abcd', maxZoom: 19,
    }).addTo(map)

    // Heatmap pane sits above base tiles but below labels
    map.createPane('heatmap')
    map.getPane('heatmap').style.zIndex = 300
    map.getPane('heatmap').style.pointerEvents = 'none'

    // Marker pane
    map.createPane('cityMarkers')
    map.getPane('cityMarkers').style.zIndex = 400

    // Labels pane — topmost, pointerEvents off so map stays interactive
    map.createPane('labels')
    map.getPane('labels').style.zIndex = 450
    map.getPane('labels').style.pointerEvents = 'none'

    L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_only_labels/{z}/{x}/{y}{r}.png', {
      subdomains: 'abcd', maxZoom: 19, pane: 'labels',
    }).addTo(map)

    // Subtle Egypt bounding rectangle
    L.rectangle([[22, 25], [31.5, 37]], {
      color: 'rgba(168,191,212,0.20)', weight: 1, fill: false, dashArray: '4 4',
    }).addTo(map)

    mapRef.current = map
    return () => { map.remove(); mapRef.current = null }
  }, [])

  // Rebuild heatmap canvas whenever hour or data changes
  useEffect(() => {
    const map = mapRef.current
    if (!map || !forecastData) return

    const { pm25_forecast, grid_lats, grid_lons, cities } = forecastData
    const pmGrid = pm25_forecast[hourIdx]

    // Remove old overlay
    if (overlayRef.current) { map.removeLayer(overlayRef.current); overlayRef.current = null }

    // Build smooth canvas → PNG data URL
    const dataUrl = buildHeatDataUrl(pmGrid, grid_lats, grid_lons)

    const overlay = L.imageOverlay(dataUrl, [[LAT_S, LON_W], [LAT_N, LON_E]], {
      opacity: 1,
      pane: 'heatmap',
      interactive: false,
    })
    overlay.addTo(map)
    overlayRef.current = overlay

    // City markers
    markersRef.current.forEach(m => map.removeLayer(m))
    markersRef.current = []

    if (cities) {
      cities.forEach(city => {
        const isSelected = selectedCity?.name === city.name
        const cat = getCat(city.pm25_now)
        const marker = L.marker([city.lat, city.lon], {
          icon: cityIcon(cat.color, isSelected),
          pane: 'cityMarkers',
        })
          .bindPopup(`
            <div style="font-family:monospace;min-width:160px">
              <div style="font-size:14px;color:#F2EBDD;margin-bottom:6px;font-family:serif">${city.name}</div>
              <div style="color:${cat.color};font-size:11px;letter-spacing:.1em;text-transform:uppercase;margin-bottom:6px">${cat.name}</div>
              <div style="font-size:11px;color:rgba(242,235,221,.7)">PM₂.₅ <b style="color:#F2EBDD">${city.pm25_now?.toFixed(1)} µg/m³</b></div>
              <div style="font-size:11px;color:rgba(242,235,221,.7)">AQI <b style="color:#F2EBDD">${city.aqi_now}</b></div>
              <div style="font-size:10px;color:rgba(242,235,221,.5);margin-top:4px;font-style:italic">${city.char}</div>
            </div>
          `, { className: '' })
          .on('click', () => onCitySelect(city))
          .addTo(map)
        markersRef.current.push(marker)
      })
    }
  }, [forecastData, hourIdx, selectedCity, onCitySelect])

  return (
    <div
      ref={containerRef}
      style={{ width: '100%', height: '100%', minHeight: 480, borderRadius: 0 }}
    />
  )
}
