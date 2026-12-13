import { useEffect, useMemo, useState } from 'react'
import { getJson } from './api'
import { Heatmap } from './Heatmap'
import { useJson } from './useJson'

type Sig = { t: number[]; v: (number | null)[] | (number | null)[][] }
type Shot = {
  shot: number; n_steps: number; eq_time: number[]; psi_range: [number, number] | null
  ip: Sig; flux_loops: Sig; ccbv: Sig; pf_coils: Sig; solenoid: Sig; unused: string[]
}
type Step = { psi: number[][]; contour: number[][][] }

// EFIT grid: R 0.06..1.98 m in 0.03 m steps, Z -2..2 m (65 x 65)
const GEOM = { r0: 0.06, dr: 0.03, z0: -2, dz: 4 / 64 }
const rows = (s: Sig) => (Array.isArray(s.v[0]) ? (s.v as (number | null)[][]) : [s.v as (number | null)[]])

/** Line chart of one or more signals against time; `mark` draws the selected EFIT time. */
function Lines({ title, unit, series, mark }: { title: string; unit: string; series: Sig[]; mark: number | null }) {
  const W = 380, H = 170, L = 44, B = 20
  const g = useMemo(() => {
    const all = series.flatMap((s) => rows(s).map((r) => ({ t: s.t, r })))
    const vals = all.flatMap((x) => x.r.filter((v): v is number => v !== null))
    const ts = series.flatMap((s) => [s.t[0], s.t[s.t.length - 1]])
    const [t0, t1, lo, hi] = [Math.min(...ts), Math.max(...ts), Math.min(...vals), Math.max(...vals)]
    const X = (t: number) => L + ((t - t0) / (t1 - t0 || 1)) * (W - L - 6)
    const Y = (v: number) => 6 + (1 - (v - lo) / (hi - lo || 1)) * (H - B - 10)
    const paths = all.map(({ t, r }) => r.map((v, i) => (v === null ? '' : `${r[i - 1] == null ? 'M' : 'L'}${X(t[i]).toFixed(1)},${Y(v).toFixed(1)}`)).join(''))
    return { paths, X, t0, t1, lo, hi }
  }, [series])
  const many = g.paths.length > 8
  return (
    <section className="card">
      <h3>{title} <span className="muted small">{unit}</span></h3>
      <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label={title}>
        {g.paths.map((d, i) => (
          <path key={i} d={d} fill="none" strokeWidth="1" stroke={many || g.paths.length === 1 ? '#d9d9d9' : `hsl(${(i * 137) % 360} 60% 65%)`} opacity={many ? 0.5 : 1} />
        ))}
        {mark !== null && mark >= g.t0 && mark <= g.t1 && <line x1={g.X(mark)} x2={g.X(mark)} y1="4" y2={H - B} stroke="var(--accent)" strokeDasharray="3 3" />}
        <text x={L - 5} y="12" textAnchor="end">{g.hi.toPrecision(3)}</text>
        <text x={L - 5} y={H - B} textAnchor="end">{g.lo.toPrecision(3)}</text>
        <text x={L} y={H - 4}>{g.t0.toFixed(2)} s</text>
        <text x={W - 6} y={H - 4} textAnchor="end">{g.t1.toFixed(2)} s</text>
      </svg>
    </section>
  )
}

export function DataView() {
  const { data: list } = useJson<number[]>('data/shots')
  const [shot, setShot] = useState<number | null>(null)
  const [step, setStep] = useState(0)
  const [map, setMap] = useState<Step | null>(null)
  const id = shot ?? (list ? (list.includes(20509) ? 20509 : list[0]) : null)
  const { data: d, err } = useJson<Shot>(id === null ? 'data/shots' : `data/${id}`)
  const cur = d && d.shot === id ? d : null // useJson keeps the previous shot's data until the new one arrives

  useEffect(() => { if (cur) setStep(Math.floor(cur.n_steps / 2)) }, [id, cur?.n_steps])
  useEffect(() => {
    if (!cur || !cur.n_steps) return setMap(null)
    let live = true
    const t = setTimeout(() => getJson(`data/${id}/psi/${step}`).then((m: Step) => live && setMap(m)).catch(() => live && setMap(null)), 50)
    return () => { live = false; clearTimeout(t) }
  }, [id, step, cur?.n_steps])

  if (err) return <p className="fail" role="alert">{err}</p>
  if (!list) return <p className="muted">Loading…</p>
  if (!list.length) return <p className="muted">No shots found in the data folder.</p>
  const mark = cur && cur.n_steps ? cur.eq_time[Math.min(step, cur.n_steps - 1)] : null
  return (
    <div className="dataview">
      <div className="controls">
        <label>Shot
          <select value={id ?? ''} onChange={(e) => setShot(+e.target.value)}>{list.map((s) => <option key={s}>{s}</option>)}</select>
        </label>
        {cur && cur.n_steps > 0 && (
          <label>Flux map time{mark !== null && ` (${mark.toFixed(3)} s)`}
            <input type="range" min={0} max={cur.n_steps - 1} value={step} onChange={(e) => setStep(+e.target.value)} />
          </label>
        )}
      </div>
      {!cur ? <p className="muted">Loading…</p> : (
        <div className="data-grid">
          <div className="charts">
            <Lines title="Plasma current" unit="kA" series={[cur.ip]} mark={mark} />
            <Lines title="Flux loops (15)" unit="" series={[cur.flux_loops]} mark={mark} />
            <Lines title="CCBV pickup coils (40)" unit="" series={[cur.ccbv]} mark={mark} />
            <Lines title="PF coils and solenoid" unit="kA" series={[cur.pf_coils, cur.solenoid]} mark={mark} />
          </div>
          <section className="card map">
            <h3>EFIT flux map</h3>
            {cur.psi_range && map ? (
              <div className="tall">
                <Heatmap psi={map.psi} range={cur.psi_range} geom={GEOM} truthContour={map.contour} label="EFIT flux map" />
              </div>
            ) : <p className="muted small">This shot has no EFIT flux map stored, so only the sensor signals are shown.</p>}
            {map && !map.contour.length && <p className="muted small">The plasma boundary is not stored for this shot.</p>}
            <p className="muted small">The flux map is what the model learns to reproduce from the signals on the left. Data: <span className="mono">data/{id}.zarr</span>.{cur.unused.length > 0 && ` Also in the file but not used: ${cur.unused.join(', ').replaceAll('_', ' ')}.`}</p>
          </section>
        </div>
      )}
    </div>
  )
}
