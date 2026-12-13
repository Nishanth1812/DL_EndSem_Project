export type Dead = number[][]

const without = (xs: number[], p: number) => xs.filter((x) => x !== p)

/** Kill every probe of branch b, or revive the branch if it is already fully dead. Never mutates `dead`. */
export function toggleBranch(dead: Dead, b: number, nProbes: number): Dead {
  const all = dead[b].length >= nProbes
  return dead.map((d, i) => (i !== b ? d : all ? [] : Array.from({ length: nProbes }, (_, k) => k)))
}

/** Kill or revive one probe. Never mutates `dead`. */
export function toggleProbe(dead: Dead, b: number, p: number): Dead {
  return dead.map((d, i) => (i !== b ? d : d.includes(p) ? without(d, p) : [...d, p].sort((a, c) => a - c)))
}

export const deadCount = (dead: Dead) => dead.reduce((n, d) => n + d.length, 0)
