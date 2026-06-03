import { useState } from 'react'
import Atmosphere from './components/shared/Atmosphere'
import Hero from './components/Hero'
import NowCast from './components/NowCast'
import Forecast from './components/Forecast/index'

export default function App() {
  const [mode, setMode] = useState('hero') // hero | nowcast | forecast

  return (
    <div style={{ position: 'relative', minHeight: '100vh' }}>
      <Atmosphere />
      {mode === 'hero'     && <Hero     onSelect={setMode} />}
      {mode === 'nowcast'  && <NowCast  onBack={() => setMode('hero')} />}
      {mode === 'forecast' && <Forecast onBack={() => setMode('hero')} />}
    </div>
  )
}
