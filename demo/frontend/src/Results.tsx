import { useJson } from './useJson'

type Row = { boundary_mean_cm: number }
type Res = { adaptive: Record<string, Row | number> }

const LABEL: Record<string, string> = {
  clean: 'Clean (no failure): reference', channel_loss_6: '6 sensors lost', group_loss: 'Whole magnetics group lost',
  temporal_gap_40: 'Temporal gap (40% of window missing)', pre_disruption_25: 'Pre-disruption (last 25% of window missing)',
}

export function Results() {
  const { data: d, err } = useJson<Res>('results')
  if (err) return <p className="fail" role="alert">{err}</p>
  if (!d) return <p className="muted">Loading…</p>
  const rows = Object.keys(LABEL).filter((k) => typeof d.adaptive[k] === 'object')
  const clean = (d.adaptive.clean as Row).boundary_mean_cm
  return (
    <div className="page">
      <section className="card">
        <h3>Boundary error under sensor failures</h3>
        <p className="muted small">Mean distance (cm) between the predicted and the true plasma boundary, on held-out windows, with our full system. Lower is better. The clean row is the reference.</p>
        <table>
          <thead><tr><th>Scenario</th><th>Error (cm)</th><th>Worse than clean by</th></tr></thead>
          <tbody>
            {rows.map((k) => {
              const e = (d.adaptive[k] as Row).boundary_mean_cm
              return (
                <tr key={k}>
                  <td>{LABEL[k]}</td><td><b>{e.toFixed(2)}</b></td>
                  <td className="muted">{k === 'clean' ? '–' : `+${(e - clean).toFixed(2)} cm`}</td>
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
