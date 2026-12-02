import type { Branch } from './api'
import type { Dead } from './health'

// Schematic ring layout (not to scale): which ring each branch sits on, outermost first. Branches 6 and 7 are single channels.
const RING: Record<number, number> = { 1: 0.98, 3: 0.9, 2: 0.82, 0: 0.7, 4: 0.6, 5: 0.5 }
const D = (rx: number, ry: number, a: number) => {
  // D-shaped vessel: flat inboard side, rounded outboard side
  const x = Math.cos(a), y = Math.sin(a)
  return [150 + rx * (x < 0 ? x * 0.55 : x), 170 + ry * y] as const
}

type Props = { branches: Branch[]; dead: Dead; onProbe: (b: number, p: number) => void }

export function Vessel({ branches, dead, onProbe }: Props) {
  return (
    <svg viewBox="0 0 300 340" className="vessel" role="group" aria-label="Sensor layout (schematic)">
      <path d="M150 12 C 245 12, 290 80, 290 170 C 290 260, 245 328, 150 328 L 80 328 C 70 250, 70 90, 80 12 Z"
        fill="#dfe5ea" stroke="#9aa7b2" strokeWidth="1.5" />
      {Object.entries(RING).map(([b, k]) => {
        const br = branches[+b]
        if (!br) return null
        return Array.from({ length: br.n_probes }, (_, p) => {
          const [x, y] = D(120 * k, 150 * k, (2 * Math.PI * (p + 0.5)) / br.n_probes - Math.PI / 2)
          const off = dead[+b]?.includes(p)
          return (
            <circle key={`${b}-${p}`} cx={x} cy={y} r={off ? 4.2 : 3.4} className={off ? 'probe off' : 'probe'}
              tabIndex={0} role="switch" aria-checked={!off} aria-label={`${br.name} probe ${p + 1}`}
              onClick={() => onProbe(+b, p)} onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && onProbe(+b, p)}>
              <title>{`${br.name} #${p + 1}${off ? ' (dead)' : ''}`}</title>
            </circle>
          )
        })
      })}
      {[6, 7].map((b, i) => {
        const br = branches[b]
        if (!br) return null
        const off = dead[b]?.includes(0)
        return (
          <g key={b} className={off ? 'core off' : 'core'} transform={`translate(${i ? 190 : 125}, 170)`} tabIndex={0} role="switch"
            aria-checked={!off} aria-label={br.name} onClick={() => onProbe(b, 0)}
            onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && onProbe(b, 0)}>
            <circle r="13" /><text textAnchor="middle" dy="4">{i ? 'Ip' : 'Sol'}</text>
          </g>
        )
      })}
      <title>Schematic of the 115 magnetic channels around the vessel. Click a dot to switch a channel off.</title>
    </svg>
  )
}

/** Legend rows: one toggle per sensor group. */
export function BranchList({ branches, dead, onBranch }: { branches: Branch[]; dead: Dead; onBranch: (b: number) => void }) {
  return (
    <ul className="branches">
      {branches.map((br, b) => {
        const n = dead[b]?.length ?? 0
        const state = n === 0 ? 'ok' : n >= br.n_probes ? 'off' : 'part'
        return (
          <li key={b}>
            <button className={`branch ${state}`} onClick={() => onBranch(b)} aria-pressed={state === 'off'}>
              <span>{br.name}</span>
              <span className="count">{br.n_probes - n}/{br.n_probes}</span>
            </button>
          </li>
        )
      })}
    </ul>
  )
}
