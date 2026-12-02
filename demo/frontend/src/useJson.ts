import { useEffect, useState } from 'react'
import { getJson } from './api'

/** Fetch a JSON endpoint once; `err` is set instead of throwing so a bad endpoint cannot blank the page. */
export function useJson<T>(path: string) {
  const [data, setData] = useState<T | null>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => { getJson(path).then(setData).catch((e: Error) => setErr(e.message)) }, [path])
  return { data, err }
}
