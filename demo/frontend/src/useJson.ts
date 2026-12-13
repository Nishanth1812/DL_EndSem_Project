import { useEffect, useState } from 'react'
import { getJson } from './api'

// Each endpoint is fetched once per page load; `prefetch` warms it before the tab is opened.
const cache = new Map<string, Promise<unknown>>()
export const prefetch = (path: string) => {
  if (!cache.has(path)) cache.set(path, getJson(path).catch((e) => { cache.delete(path); throw e }))
  return cache.get(path)!
}

/** `err` is set instead of throwing so a bad endpoint cannot blank the page. */
export function useJson<T>(path: string) {
  const [data, setData] = useState<T | null>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => { prefetch(path).then((d) => setData(d as T)).catch((e: Error) => setErr(e.message)) }, [path])
  return { data, err }
}
