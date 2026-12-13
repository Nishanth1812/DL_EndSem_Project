import { useJson } from './useJson'

type Row = { boundary_mean_cm: number }
type Res = { adaptive: Record<string, Row | number> }

const LABEL: Record<string, string> = {
  clean: 'Clean (no failure): reference', channel_loss_6: '6 sensors lost', group_loss: 'Whole magnetics group lost',
  temporal_gap_40: 'Temporal gap (40% of window missing)', pre_disruption_25: 'Pre-disruption (last 25% of window missing)',
}

const MODELS: Record<string, string> = {
  mlp_fa_v3: 'MLP (used in the live demo)', cnn_mlp_mask_pinn_s1: 'MLP + physics loss', lstm_fa: 'LSTM',
  cnn_lstm_mask_s1: 'CNN-LSTM', transformer_mask_s1: 'Transformer', transformer_mask_pinn_s1: 'Transformer + physics loss',
}
const COLS: [string, string][] = [['clean', 'Clean'], ['channel_loss_6', '6 sensors lost'], ['group_loss', 'Magnetics group lost'], ['temporal_gap_40', '40% gap'], ['pre_disruption_25', 'Last 25% missing']]

/** One row per backbone; the best (lowest) error in each column is bold. */
function Backbones() {
  const { data: m } = useJson<Record<string, Record<string, number>>>('models')
  if (!m) return null
  const ids = Object.keys(MODELS).filter((k) => m[k])
  const best = (c: string) => Math.min(...ids.map((k) => m[k][c]))
  return (
    <section className="card">
      <h3>Comparison across model backbones</h3>
      <p className="muted small">Boundary error (cm) with the same failure handling on each backbone. Lowest per column in bold.</p>
      <table>
        <thead><tr><th>Backbone</th>{COLS.map(([, l]) => <th key={l}>{l}</th>)}</tr></thead>
        <tbody>
          {ids.map((k) => (
            <tr key={k}>
              <td>{MODELS[k]}</td>
              {COLS.map(([c]) => <td key={c}>{m[k][c] === best(c) ? <b>{m[k][c].toFixed(2)}</b> : m[k][c].toFixed(2)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  )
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
      <Backbones />
      <p className="muted small">One checkpoint and one seed per model, CPU only. All errors are above the 2 cm design target.</p>
    </div>
  )
}
