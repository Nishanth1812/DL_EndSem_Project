import { useEffect, useRef } from 'react'
import type { Geom } from './api'

const STOPS = ['#000004', '#2d1160', '#721f81', '#b73779', '#f1605d', '#feb078', '#fcfdbf'].map((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)))
const LUT = Array.from({ length: 256 }, (_, n) => {
  const x = (n / 255) * 0.9999 * (STOPS.length - 1)
  const i = Math.floor(x), f = x - i
  return STOPS[i].map((c, k) => Math.round(c + (STOPS[i + 1][k] - c) * f))
})
const color = (t: number) => LUT[Math.round(Math.min(1, Math.max(0, t)) * 255)]
const N = 65
let img: HTMLCanvasElement | null = null // shared 65x65 offscreen canvas

type Props = {
  psi: number[][] | null
  range: [number, number]
  geom: Geom
  truthContour: number[][][]
  predContour?: number[][][]
  label: string
}

/** 65x65 flux map drawn on a canvas (z up), with the EFIT boundary (white) and the predicted boundary (amber, dashed). */
export function Heatmap({ psi, range, geom, truthContour, predContour, label }: Props) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const cv = ref.current
    if (!cv) return
    const ctx = cv.getContext('2d')!
    const S = cv.width / N
    ctx.clearRect(0, 0, cv.width, cv.height)
    if (!psi) return
    const [lo, hi] = range
    img ??= Object.assign(document.createElement('canvas'), { width: N, height: N })
    const ictx = img.getContext('2d')!
    const d = ictx.createImageData(N, N)
    for (let r = 0; r < N; r++)
      for (let c = 0; c < N; c++) {
        const [R, G, B] = color((psi[r][c] - lo) / (hi - lo || 1))
        const o = ((N - 1 - r) * N + c) * 4
        d.data[o] = R; d.data[o + 1] = G; d.data[o + 2] = B; d.data[o + 3] = 255
      }
    ictx.putImageData(d, 0, 0)
    ctx.imageSmoothingEnabled = true
    ctx.drawImage(img, 0, 0, cv.width, cv.height)
    const draw = (segs: number[][][], stroke: string, dash: number[]) => {
      ctx.strokeStyle = stroke; ctx.lineWidth = 2.2; ctx.setLineDash(dash)
      for (const seg of segs) {
        ctx.beginPath()
        seg.forEach(([R, Z], i) => {
          const x = ((R - geom.r0) / geom.dr + 0.5) * S, y = (N - 1 - (Z - geom.z0) / geom.dz + 0.5) * S
          i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)
        })
        ctx.stroke()
      }
    }
    draw(truthContour, '#ffffff', [])
    if (predContour) draw(predContour, '#2ee6a6', [7, 5])
  }, [psi, range, geom, truthContour, predContour])
  return (
    <canvas ref={ref} width={455} height={455} className="heat" role="img"
      aria-label={`${label}: flux map with plasma boundary`} />
  )
}
