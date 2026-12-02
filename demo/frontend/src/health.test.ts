import { describe, expect, it } from 'vitest'
import { deadCount, toggleBranch, toggleProbe } from './health'

const none = [[], [], []]

describe('health', () => {
  it('kills then revives a branch', () => {
    const killed = toggleBranch(none, 1, 4)
    expect(killed[1]).toEqual([0, 1, 2, 3])
    expect(toggleBranch(killed, 1, 4)[1]).toEqual([])
  })
  it('does not mutate its input', () => {
    const src = [[1], [], []]
    toggleProbe(src, 0, 2)
    toggleBranch(src, 2, 3)
    expect(src).toEqual([[1], [], []])
  })
  it('toggles single probes in sorted order', () => {
    const a = toggleProbe(toggleProbe(none, 0, 5), 0, 2)
    expect(a[0]).toEqual([2, 5])
    expect(toggleProbe(a, 0, 2)[0]).toEqual([5])
  })
  it('completes a branch when the last probe dies, so toggleBranch then revives it', () => {
    let d = toggleProbe(toggleProbe(none, 2, 0), 2, 1)
    expect(toggleBranch(d, 2, 2)[2]).toEqual([])
    expect(deadCount(d)).toBe(2)
  })
})
