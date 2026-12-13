import { useEffect, useMemo, useState } from 'react'
import { infer, type InferResponse, type Module4, type ShotsInfo } from './api'
import { deadCount, toggleBranch, toggleProbe, type Dead } from './health'
import { Heatmap } from './Heatmap'
import { BranchList, Vessel } from './Vessel'

const LIMIT_MS = 5
type Slot = { res: InferResponse | null; err: string | null; busy: boolean }
const empty: Slot = { res: null, err: null, busy: true }

function useInfer(channel: string, shot: number, window: number, dead: Dead, model: 'plain' | 'failure_aware', mitigate: boolean) {
  const [slot, setSlot] = useState<Slot>(empty)
  useEffect(() => {
    setSlot((s) => ({ ...s, busy: true, err: null }))
    const t = setTimeout(() => {
      infer(channel, { shot, window, dead, model, mitigate })
        .then((res) => res && setSlot({ res, err: null, busy: false }))
        .catch((e: Error) => setSlot((s) => ({ ...s, err: e.message, busy: false })))
    }, 120) // debounce: rapid clicks send one request; the server cannot cancel work already started
    return () => clearTimeout(t)
  }, [channel, shot, window, dead, model, mitigate])
  return slot
}

const errText = (r: InferResponse | null) =>
  !r ? '…' : r.boundary_error_cm === null ? 'no closed boundary' : `${r.boundary_error_cm.toFixed(2)} cm`

function Card({ title, sub, slot, range, geom, truth, children }: {
  title: string; sub: string; slot: Slot; range: [number, number]; geom: ShotsInfo['geom']; truth: InferResponse | null; children?: React.ReactNode
}) {
  const r = slot.res
  return (
    <section className="card" aria-busy={slot.busy}>
      <header><h3>{title}</h3><span className="sub">{sub}</span></header>
      <Heatmap psi={truth && r ? (title === 'EFIT truth' ? truth.true_psi : r.pred_psi) : null} range={range} geom={geom}
        truthContour={truth?.true_contour ?? []} predContour={title === 'EFIT truth' ? undefined : r?.pred_contour} label={title} />
      {title !== 'EFIT truth' && (
        <p className={`err ${r?.boundary_error_cm == null ? 'none' : ''}`}>
          <span>boundary error</span><b>{errText(r)}</b>
        </p>
      )}
      {slot.err && <p className="fail" role="alert">{slot.err}</p>}
      {children}
    </section>
  )
}

function Module4Panel({ m }: { m: Module4 | null }) {
  if (!m) return <aside className="m4"><h3>Module 4</h3><p className="muted">Waiting for the first result…</p></aside>
  return (
    <aside className="m4">
      <h3>Module 4: adaptive mitigation</h3>
      <dl>
        <dt>Detected faults</dt><dd>{m.faults.length ? <>{m.faults.slice(0, 2).join('; ')}{m.faults.length > 2 && ` (+${m.faults.length - 2} more)`}</> : 'none'}</dd>
        <dt>Route chosen</dt><dd className="mono">{m.route}</dd>
        <dt>Boundary uncertainty</dt><dd>±{m.delta_cm.toFixed(1)} cm</dd>
        <dt>Latency</dt><dd>{m.latency_ms.total.toFixed(0)} ms <span className="muted">/ target {LIMIT_MS}</span></dd>
      </dl>
      <div className="status">
        <div className={`st ${m.confidence.toLowerCase()}`}>
          <span>Confidence</span><b><i />{m.confidence[0] + m.confidence.slice(1).toLowerCase()}</b>
          {m.confidence === 'ABSTAIN' && <small>Too uncertain to act</small>}
        </div>
        <div className={`st ${m.abort_alarm ? 'alarm' : 'high'}`} role={m.abort_alarm ? 'alert' : undefined}>
          <span>Abort alarm</span><b><i />{m.abort_alarm ? 'Raised' : 'Clear'}</b>
          {m.abort_alarm && <small>Boundary may reach the wall</small>}
        </div>
      </div>
    </aside>
  )
}

export function Live({ info }: { info: ShotsInfo }) {
  const first = info.shots.find((s) => s.baseline_healthy) ?? info.shots[0] // demo opens on a shot whose clean baseline is sound
  const [shot, setShot] = useState(first.shot)
  const [window, setWindow] = useState(first.windows[Math.min(10, first.windows.length - 1)])
  const [dead, setDead] = useState<Dead>(() => info.branches.map(() => []))
  const [hot, setHot] = useState<number | null>(null) // sensor group under the cursor in the list
  const [scenario, setScenario] = useState<string | null>('Clean')
  const cur = info.shots.find((s) => s.shot === shot)!
  const edit = (d: Dead) => { setDead(d); setScenario(null) }

  const plain = useInfer('plain', shot, window, dead, 'plain', false)
  const fa = useInfer('fa', shot, window, dead, 'failure_aware', true)
  const truth = fa.res ?? plain.res
  const range = useMemo<[number, number]>(() => {
    const flat = truth?.true_psi.flat() ?? [0, 1]
    return [Math.min(...flat), Math.max(...flat)]
  }, [truth])
  const live = info.mode === 'live'
  const n = deadCount(dead)

  return (
    <div className="live">
      {!live && <p className="banner" role="status">Replay mode. These are saved results for the preset shots and scenarios, so individual probes can't be switched off.</p>}
      <div className="controls">
        <label>Shot
          <select value={shot} onChange={(e) => { const s = info.shots.find((x) => x.shot === +e.target.value)!; setShot(s.shot); setWindow(s.windows[0]) }}>
            {info.shots.map((s) => <option key={s.shot} value={s.shot}>{s.shot}{s.baseline_healthy ? '' : ' (weak baseline)'}</option>)}
          </select>
        </label>
        <label>Time window
          <select value={window} onChange={(e) => setWindow(+e.target.value)}>
            {cur.windows.map((w) => <option key={w} value={w}>#{w}</option>)}
          </select>
        </label>
        <div className="presets" role="group" aria-label="Failure scenarios">
          {info.scenarios.map((s) => (
            <button key={s.name} className={scenario === s.name ? 'on' : ''}
              onClick={() => { setDead(s.dead); setScenario(s.name) }}>{s.name}</button>
          ))}
        </div>
      </div>
      <div className="grid">
        <div className="side">
          <Vessel branches={info.branches} dead={dead} hot={hot} onProbe={(b, p) => live && edit(toggleProbe(dead, b, p))} />
          <BranchList branches={info.branches} dead={dead} onHot={setHot}
            onBranch={(b) => live && edit(toggleBranch(dead, b, info.branches[b].n_probes))} />
          <p className="muted small">{n} of {info.branches.reduce((a, b) => a + b.n_probes, 0)} channels switched off</p>
        </div>
        <div className="maps">
          <Card title="EFIT truth" sub="reference" slot={fa} range={range} geom={info.geom} truth={truth} />
          <Card title="Baseline model" sub="no failure handling" slot={plain} range={range} geom={info.geom} truth={truth} />
          <Card title="Failure-aware + Module 4" sub={fa.res ? `${info.mode === 'live' ? 'live, ' : ''}${fa.res.infer_ms.toFixed(0)} ms` : ''}
            slot={fa} range={range} geom={info.geom} truth={truth} />
          <p className="legend"><i className="w" /> EFIT boundary <i className="a" /> predicted boundary</p>
        </div>
        <Module4Panel m={fa.res?.module4 ?? null} />
      </div>
    </div>
  )
}
