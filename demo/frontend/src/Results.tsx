import { useJson } from './useJson'

type Row = { boundary_mean_cm: number; nrmse: number }
type Res = {
  adaptive: Record<string, Row | number>
  oracle: Record<string, Row>
  _meta: { device: string; latency: string; note: string }
}

const LABEL: Record<string, string> = {
  clean: 'Clean (no failure)', channel_loss_6: '6 sensors lost', group_loss: 'Whole magnetics group lost',
  temporal_gap_40: 'Temporal gap (40% of window missing)', pre_disruption_25: 'Pre-disruption (last 25% of window missing)',
}

export function Results() {
  const { data: d, err } = useJson<Res>('results')
  if (err) return <p className="fail" role="alert">{err}</p>
  if (!d) return <p className="muted">Loading…</p>
  const rows = Object.keys(LABEL).filter((k) => typeof d.adaptive[k] === 'object')
  return (
    <div className="page">
      <section className="card">
        <h3>Adaptive mitigation vs oracle routing</h3>
        <p className="muted small">Mean boundary error (cm, EFIT-referenced) on held-out windows. Adaptive = our system finds the fault itself. Oracle = it is told the fault (best case).</p>
        <table>
          <thead><tr><th>Scenario</th><th>Adaptive</th><th>Oracle</th></tr></thead>
          <tbody>
            {rows.map((k) => {
              const a = (d.adaptive[k] as Row).boundary_mean_cm, o = d.oracle[k].boundary_mean_cm
              return (
                <tr key={k}>
                  <td>{LABEL[k]}</td><td><b>{a.toFixed(2)}</b></td><td>{o.toFixed(2)}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </section>
      <p className="muted small">One checkpoint, one seed, CPU only. All errors are above the 2 cm design target.</p>
    </div>
  )
}
