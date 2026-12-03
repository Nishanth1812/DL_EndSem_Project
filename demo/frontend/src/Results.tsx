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
        <p className="muted small">Mean boundary error (cm, EFIT-referenced) on held-out windows. The oracle is told the true fault type; the adaptive module has to detect it.</p>
        <table>
          <thead><tr><th>Scenario</th><th>Adaptive</th><th>Oracle</th><th>Gap</th></tr></thead>
          <tbody>
            {rows.map((k) => {
              const a = (d.adaptive[k] as Row).boundary_mean_cm, o = d.oracle[k].boundary_mean_cm
              return (
                <tr key={k}>
                  <td>{LABEL[k]}</td><td><b>{a.toFixed(2)}</b></td><td>{o.toFixed(2)}</td>
                  <td className={a - o > 0.5 ? 'worse' : ''}>{a - o >= 0 ? '+' : ''}{(a - o).toFixed(2)}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
        <p className="muted small">Cycle latency (median): <b>{(d.adaptive.latency_ms as number).toFixed(1)} ms</b>. {d._meta.latency}</p>
      </section>
      <section className="card">
        <h3>Caveats</h3>
        <ul className="notes">
          <li>{d._meta.note}</li>
          <li>Latency measured on {d._meta.device}.</li>
        </ul>
      </section>
    </div>
  )
}
