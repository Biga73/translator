import { useEffect, useRef, useState } from 'react'
import { api, isGone, Job } from './api'
import { useT } from './i18n'

const TERMINAL = new Set(['done', 'error', 'cancelled'])

export function useJob(jobId: string | null, onDone?: (job: Job) => void) {
  const [job, setJob] = useState<Job | null>(null)
  const latest = useRef<Job | null>(null)
  const cursor = useRef(0)
  const done = useRef(onDone)
  done.current = onDone
  // переводчик — в ref: смена языка не должна перезапускать опрос задачи
  const t = useT('queue')
  const gone = useRef(t)
  gone.current = t

  useEffect(() => {
    cursor.current = 0
    latest.current = null
    setJob(null)
    if (!jobId) return
    let stopped = false
    let busy = false

    const tick = async () => {
      // interval не ждёт ответа: два чтения с одним курсором приходят в
      // обратном порядке и дублируют строки, поэтому пока ответ в пути — пропускаем
      if (busy) return
      busy = true
      try {
        const next = await api.job(jobId, cursor.current)
        if (stopped) return
        cursor.current = next.next
        const merged = latest.current
          ? { ...next, lines: [...latest.current.lines, ...next.lines].slice(-1500) }
          : next
        latest.current = merged
        setJob(merged)
        if (TERMINAL.has(next.status)) {
          stopped = true
          done.current?.(next)
        }
      } catch (error) {
        if (isGone(error)) {
          // задача исчезла (сервер студии перезапущен): бесконечный опрос 404
          // только жжёт сеть — останавливаемся и показываем ошибку вместо
          // вечного «выполняется»
          stopped = true
          const previous = latest.current
          if (previous) {
            const ended = { ...previous, status: 'error' as const, error: gone.current('jobGone') }
            latest.current = ended
            setJob(ended)
            done.current?.(ended)
          }
        }
        /* прочие ошибки — временный сбой, следующий тик повторит */
      } finally {
        busy = false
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
