import { useEffect, useRef, useState } from 'react'
import { api, errText, Job } from '../api'
import { IconPause } from './icons-extra'
import { Btn, Pill, Spinner, cx, formatDuration, jobStatusMeta } from '../ui'
import { useT } from '../i18n'

const TONE: Record<string, string> = {
  info: 'text-slate-400',
  ok: 'text-emerald-300/90',
  warn: 'text-amber-300',
  error: 'text-rose-300',
}

export function JobLog({
  job,
  title,
  height = 'h-64',
  empty,
}: {
  job: Job | null
  title?: string
  height?: string
  empty?: string
}) {
  const t = useT('queue')
  const box = useRef<HTMLDivElement>(null)
  const [follow, setFollow] = useState(true)
  const [busy, setBusy] = useState(false)
  const [report, setReport] = useState('')
  const lines = job?.lines ?? []
  // буфер хвоста ограничен, длина перестаёт меняться — следим за id последней строки
  const lastLineId = lines.length ? lines[lines.length - 1].i : 0

  useEffect(() => {
    if (follow && box.current) box.current.scrollTop = box.current.scrollHeight
  }, [lastLineId, follow])

  useEffect(() => setReport(''), [job?.id])

  async function sendIssue() {
    if (!job) return
    setBusy(true)
    setReport(t('reportBusy'))
    try {
      const res = await api.jobIssue(job.id)
      setReport(res.opened ? t('reportOpened') : t('reportNotOpened', { url: res.url }))
    } catch (error) {
      setReport(errText(error))
    } finally {
      setBusy(false)
    }
  }

  const meta = job ? jobStatusMeta(job.status) : null

  return (
    <section className="overflow-hidden rounded-2xl border border-white/[0.06] bg-ink-850/80 shadow-card backdrop-blur-sm">
      <header className="flex items-center gap-2.5 border-b border-white/[0.05] px-4 py-2.5">
        <div className="flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full bg-rose-400/70" />
          <span className="h-2 w-2 rounded-full bg-amber-400/70" />
          <span className="h-2 w-2 rounded-full bg-emerald-400/70" />
        </div>
        <span className="ml-1 text-[11.5px] font-medium text-slate-400">{title ?? t('logTitle')}</span>
        {meta && (
          <Pill tone={meta.tone} pulse={meta.pulse}>
            {meta.label}
          </Pill>
        )}
        {job?.status === 'running' && <Spinner className="h-3 w-3 text-violet-300" />}
        <div className="ml-auto flex items-center gap-2">
          {job && <span className="font-mono text-[10.5px] text-slate-600">{formatDuration(job.elapsed)}</span>}
          <button
            onClick={() => setFollow((value) => !value)}
            className={cx(
              'rounded-md p-1 transition',
              follow ? 'text-violet-300 hover:bg-white/5' : 'text-slate-600 hover:bg-white/5 hover:text-slate-400',
            )}
            title={follow ? t('followOn') : t('followOff')}
          >
            <IconPause className="h-3.5 w-3.5" />
          </button>
        </div>
      </header>
      <div
        ref={box}
        className={cx('log-scroll overflow-y-auto bg-ink-950/70 px-4 py-3 font-mono text-[11px] leading-[1.7]', height)}
      >
        {lines.length === 0 && <p className="text-slate-600">{empty ?? t('logEmpty')}</p>}
        {lines.map((line) => (
          <div key={line.i} className={cx('whitespace-pre-wrap break-words', TONE[line.tone] ?? TONE.info)}>
            {line.t}
          </div>
        ))}
      </div>
      {job?.error && (
        <footer className="border-t border-white/[0.05] bg-rose-500/[0.06] px-4 py-2.5">
          <div className="flex flex-wrap items-center gap-2.5">
            <Btn variant="danger" size="sm" onClick={sendIssue} disabled={busy}>
              {t('reportButton')}
            </Btn>
            <span className="min-w-0 flex-1 break-words font-mono text-[10.5px] leading-snug text-rose-200/70">
              {job.error.split('\n')[0]}
            </span>
          </div>
          {report && (
            <p className="mt-1.5 break-words text-[11px] leading-snug text-slate-400">
              {busy ? <Spinner className="mr-1.5 inline h-3 w-3 text-rose-300" /> : null}
              {report}
            </p>
          )}
        </footer>
      )}
    </section>
  )
}
