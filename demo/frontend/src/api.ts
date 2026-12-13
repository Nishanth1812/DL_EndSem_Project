import type { Dead } from './health'

export type Branch = { name: string; n_probes: number }
export type Scenario = { name: string; dead: Dead }
export type Geom = { r0: number; dr: number; z0: number; dz: number }
export type ShotsInfo = {
  mode: 'live' | 'replay'
  branches: Branch[]
  shots: { shot: number; windows: number[]; baseline_healthy: boolean }[]
  scenarios: Scenario[]
  geom: Geom
}
export type Module4 = {
  faults: string[]
  route: string
  delta_cm: number
  confidence: 'HIGH' | 'LOW' | 'ABSTAIN'
  abort_alarm: boolean
  clearance_cm: number
  latency_ms: Record<string, number>
}
export type InferResponse = {
  mode: 'live' | 'replay'
  true_psi: number[][]
  pred_psi: number[][]
  true_contour: number[][][]
  pred_contour: number[][][]
  boundary_error_cm: number | null
  boundary_ok: boolean
  module4: Module4 | null
  infer_ms: number
}
export type InferReq = { shot: number; window: number; dead: Dead; model: 'plain' | 'failure_aware'; mitigate: boolean }

export class ApiError extends Error {}

export const getShots = (): Promise<ShotsInfo> => fetch('shots').then((r) => r.json())
export const getJson = (path: string) => fetch(path).then((r) => r.json())

// One in-flight request per channel: a newer request aborts the older one, and a superseded call resolves to null
const inflight = new Map<string, AbortController>()
export async function infer(channel: string, req: InferReq): Promise<InferResponse | null> {
  inflight.get(channel)?.abort()
  const ac = new AbortController()
  inflight.set(channel, ac)
  try {
    const r = await fetch('infer', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
      signal: ac.signal,
    })
    if (!r.ok) throw new ApiError(((await r.json().catch(() => ({}))) as { detail?: string }).detail ?? `HTTP ${r.status}`)
    const out = (await r.json()) as InferResponse
    return ac.signal.aborted ? null : out
  } catch (e) {
    if (ac.signal.aborted) return null
    throw e
  }
}
