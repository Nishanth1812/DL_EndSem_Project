import { useEffect, useState } from 'react'
import { getShots, type ShotsInfo } from './api'
import { Criticality } from './Criticality'
import { DataView } from './DataView'
import { Live } from './Live'
import { Results } from './Results'
import { prefetch } from './useJson'

const TABS = ['Live reconstruction', 'Sensor criticality', 'Results', 'Shot data'] as const

export default function App() {
  const [info, setInfo] = useState<ShotsInfo | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [tab, setTab] = useState<(typeof TABS)[number]>(TABS[0])
  useEffect(() => {
    getShots().then(setInfo).catch((e: Error) => setErr(e.message))
    prefetch('criticality').catch(() => {}); prefetch('results').catch(() => {}); prefetch('models').catch(() => {})
  }, [])
  return (
    <>
      <header className="top">
        <h1>Tokamak flux reconstruction from sparse, failing sensors</h1>
        <nav role="tablist">
          {TABS.map((t) => <button key={t} role="tab" aria-selected={tab === t} onClick={() => setTab(t)}>{t}</button>)}
        </nav>
        {info && <span className={`mode ${info.mode}`}>{info.mode === 'live' ? 'Live on CPU' : 'Replay'}</span>}
      </header>
      <main>
        {err && <p className="fail" role="alert">Cannot reach the backend: {err}</p>}
        {!info && !err && <p className="muted">Loading…</p>}
        {info && <div hidden={tab !== 'Live reconstruction'}><Live info={info} /></div>}
        <div hidden={tab !== 'Sensor criticality'}><Criticality /></div>
        <div hidden={tab !== 'Results'}><Results /></div>
        {tab === 'Shot data' && <DataView />}
      </main>
    </>
  )
}
