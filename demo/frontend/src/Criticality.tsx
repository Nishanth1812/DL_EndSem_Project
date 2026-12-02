import { useJson } from './useJson'

type Fit = { n_available: number; value: number } | null
type Crit = {
  tolerance_note: string; primary_tolerance: string
  group: { names: string[]; counts: number[]; shapley: number[]; shapley_test: number[] }
  sensor: {
    worst_k_greedy: Record<string, { value: number; names: string[] }>
    random_k: Record<string, { mean: number; p90: number }>
  }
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
  const max = Math.max(...d.group.shapley, ...d.group.shapley_test)
  const order = d.group.names.map((_, i) => i).sort((a, b) => d.group.shapley[b] - d.group.shapley[a])
  const ks = Object.keys(d.sensor.worst_k_greedy)
  const tol = d.min_set.per_tolerance[d.primary_tolerance]
  return (
    <div className="page">
      <section className="card">
        <h3>Which sensor groups matter most?</h3>
        <p className="muted small">Shapley value = average increase in boundary error (cm) when the group is lost, over all failure combinations. Validation shots vs held-out test shots.</p>
        {order.map((i) => (
          <div className="hbar" key={i}>
            <span>{NAMES[d.group.names[i]] ?? d.group.names[i]} <em>×{d.group.counts[i]}</em></span>
            <div>
              <i className="val" style={{ width: `${Math.max(0, d.group.shapley[i]) / max * 100}%` }} />
              <i className="tst" style={{ width: `${Math.max(0, d.group.shapley_test[i]) / max * 100}%` }} />
            </div>
            <b>{d.group.shapley[i].toFixed(1)} / {d.group.shapley_test[i].toFixed(1)}</b>
          </div>
        ))}
        <p className="legend"><i className="sw val" /> validation <i className="sw tst" /> test</p>
      </section>
      <section className="card">
        <h3>Worst-case sensor loss vs random loss</h3>
        <p className="muted small">Boundary error (cm) when k individual sensors fail. Adversarially chosen sensors hurt far more than random ones, so knowing which are critical matters.</p>
        <table>
          <thead><tr><th>k failed</th><th>Worst case (greedy)</th><th>Random mean</th><th>Most critical sensors</th></tr></thead>
          <tbody>
            {ks.map((k) => (
              <tr key={k}>
                <td>{k}</td><td><b>{d.sensor.worst_k_greedy[k].value.toFixed(1)}</b></td>
                <td>{d.sensor.random_k[k]?.mean.toFixed(1) ?? '–'}</td>
                <td className="mono">{d.sensor.worst_k_greedy[k].names.join(', ')}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
      <section className="card">
        <h3>Minimal sensor set</h3>
        <p className="muted small">{d.tolerance_note}</p>
        {tol && (
          <p>To stay within <b>{tol.tol.toFixed(2)} cm</b> boundary error:{' '}
            {tol.groups_greedy && <>keep <b>{tol.groups_greedy.n_available} of 8 groups</b> ({tol.groups_greedy.value.toFixed(2)} cm)</>}
            {tol.lazy_greedy && <>, or <b>{tol.lazy_greedy.n_available} of 115 individual sensors</b> ({tol.lazy_greedy.value.toFixed(2)} cm)</>}.
          </p>
        )}
      </section>
    </div>
  )
}
