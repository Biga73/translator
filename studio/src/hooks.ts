import { useEffect, useRef, useState } from 'react'
import { api, Job } from './api'

const TERMINAL = new Set(['done', 'error', 'cancelled'])

export function useJob(jobId: string | null, onDone?: (job: Job) => void) {
  const [job, setJob] = useState<Job | null>(null)
  const cursor = useRef(0)
  const done = useRef(onDone)
  done.current = onDone

  useEffect(() => {
    cursor.current = 0
    setJob(null)
    if (!jobId) return
    let stopped = false

    const tick = async () => {
      try {
        const next = await api.job(jobId, cursor.current)
        if (stopped) return
        cursor.current = next.next
        setJob((previous) =>
          previous
            ? { ...next, lines: [...previous.lines, ...next.lines].slice(-1500) }
            : next,
        )
        if (TERMINAL.has(next.status)) {
          stopped = true
          done.current?.(next)
        }
      } catch {
        /* a transient server hiccup — the next tick retries */
      }
    }

    tick()
    const timer = setInterval(() => {
      if (!stopped) tick()
    }, 900)
    return () => {
      stopped = true
      clearInterval(timer)
    }
  }, [jobId])

  return job
}

export function useInterval(callback: () => void, ms: number, enabled = true) {
  const saved = useRef(callback)
  saved.current = callback
  useEffect(() => {
    if (!enabled) return
    const timer = setInterval(() => saved.current(), ms)
    return () => clearInterval(timer)
  }, [ms, enabled])
}

export function useNow(interval = 1000) {
  const [now, setNow] = useState(Date.now())
  useInterval(() => setNow(Date.now()), interval)
  return now
}
