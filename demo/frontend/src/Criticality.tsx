import { useJson } from './useJson'

type Fit = { n_available: number; value: number } | null
type Crit = {
  tolerance_note: string; primary_tolerance: string
  group: { names: string[]; counts: number[]; shapley: number[]; shapley_test: number[] }
  min_set: { per_tolerance: Record<string, { tol: number; lazy_greedy: Fit; groups_greedy: Fit }> }
}

const NAMES: Record<string, string> = {
  flux_loop: 'Flux loops', ccbv: 'Pickup CCBV', obr: 'Pickup OBR', obv: 'Pickup OBV',
  saddle_v: 'Saddle loops', coil_i: 'PF coil currents', solenoid_i: 'Solenoid current', ip: 'Plasma current',
}

export function Criticality() {
  const { data: d, err } = useJson<Crit>('criticality')
  if (err) return <p className="fail" role="alert">{err}</p>
  if (!d) return <p className="muted">Loading…</p>
  const g = d.group.shapley_test
  const max = Math.max(...g)
  const order = d.group.names.map((_, i) => i).sort((a, b) => g[b] - g[a])
  const tol = d.min_set.per_tolerance[d.primary_tolerance]
  return (
    <div className="page">
      <section className="card">
        <h3>Which sensor groups matter most?</h3>
        <p className="muted small">How much the boundary error grows (cm) when this group of sensors is lost. Longer bar = more critical.</p>
        {order.map((i) => (
          <div className="hbar" key={i}>
            <span>{NAMES[d.group.names[i]] ?? d.group.names[i]} <em>×{d.group.counts[i]}</em></span>
            <div><i className="tst" style={{ width: `${Math.max(0, g[i]) / max * 100}%` }} /></div>
            <b>{g[i].toFixed(1)} cm</b>
          </div>
        ))}
      </section>
      <section className="card">
        <h3>Minimal sensor set</h3>
        {tol && (
          <p>Boundary error stays within <b>{tol.tol.toFixed(2)} cm</b> (1.25 × the clean error) with:{' '}
            {tol.groups_greedy && <>keep <b>{tol.groups_greedy.n_available} of 8 groups</b> ({tol.groups_greedy.value.toFixed(2)} cm)</>}
            {tol.lazy_greedy && <>, or <b>{tol.lazy_greedy.n_available} of 115 individual sensors</b> ({tol.lazy_greedy.value.toFixed(2)} cm)</>}.
          </p>
        )}
      </section>
    </div>
  )
}
