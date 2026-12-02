import { useEffect, useState } from 'react'
import { getShots, type ShotsInfo } from './api'
import { Criticality } from './Criticality'
import { Live } from './Live'
import { Results } from './Results'

const TABS = ['Live reconstruction', 'Sensor criticality', 'Results'] as const

export default function App() {
  const [info, setInfo] = useState<ShotsInfo | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [tab, setTab] = useState<(typeof TABS)[number]>(TABS[0])
  useEffect(() => { getShots().then(setInfo).catch((e: Error) => setErr(e.message)) }, [])
  return (
    <>
      <header className="top">
        <h1>Tokamak flux reconstruction <span>from sparse, failing sensors</span></h1>
        <nav role="tablist">
          {TABS.map((t) => <button key={t} role="tab" aria-selected={tab === t} onClick={() => setTab(t)}>{t}</button>)}
        </nav>
        {info && <span className={`mode ${info.mode}`}>{info.mode === 'live' ? 'LIVE · CPU inference' : 'REPLAY'}</span>}
      </header>
      <main>
        {err && <p className="fail" role="alert">Cannot reach the backend: {err}</p>}
        {!info && !err && <p className="muted">Loading…</p>}
        {info && tab === 'Live reconstruction' && <Live info={info} />}
        {info && tab === 'Sensor criticality' && <Criticality />}
        {info && tab === 'Results' && <Results />}
      </main>
    </>
  )
}
