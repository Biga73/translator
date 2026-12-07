import { useState } from 'react'
import { api, errText, Job } from '../api'
import { IconBrain, IconChevronDown, IconClock, IconList, IconX } from '../icons'
import { Btn, Card, Pill, Spinner, cx, formatEta, plural } from '../ui'

type Notify = (kind: 'ok' | 'err' | 'info' | 'warn', text: string) => void

// Оценка берётся из прошлого прогона той же книги; без него очередь не предсказуема.
function estimate(job: Job): number | null {
  const value = job.meta?.estimate_seconds
  return typeof value === 'number' && value > 0 ? value : null
}

function plannedTotal(active: Job | null, queue: Job[]): { seconds: number; known: boolean } {
  let seconds = 0
  let known = true
  if (active) {
    const eta = active.progress?.eta
    if (typeof eta === 'number' && eta > 0) seconds += eta
    else if (active.progress?.total) known = false
  }
  for (const job of queue) {
    const value = estimate(job)
    if (value == null) known = false
    else seconds += value
  }
  return { seconds, known }
}

function finishTime(seconds: number): string {
  const date = new Date(Date.now() + seconds * 1000)
  return date.toLocaleTimeString('ru-RU', { hour: '2-digit', minute: '2-digit' })
}

export default function QueuePanel({
  active,
  queue,
  notify,
  onOpen,
  onChanged,
  compact = false,
}: {
  active: Job | null
  queue: Job[]
  notify: Notify
  onOpen: (id: string) => void
  onChanged: () => void
  compact?: boolean
}) {
  const [busy, setBusy] = useState('')

  const run = async (key: string, action: () => Promise<unknown>, done: string) => {
    setBusy(key)
    try {
      await action()
      notify('info', done)
      onChanged()
    } catch (error) {
      notify('err', errText(error))
    } finally {
      setBusy('')
    }
  }

  const total = plannedTotal(active, queue)

  if (compact) {
    return (
      <div className="space-y-1.5">
        {queue.map((job, index) => (
          <div
            key={job.id}
            className="flex items-center gap-2 rounded-lg border border-white/[0.05] bg-white/[0.02] px-2.5 py-1.5"
          >
            <span className="w-3 shrink-0 text-right font-mono text-[9.5px] text-slate-600">{index + 2}</span>
            <button
              onClick={() => onOpen(job.book_id)}
              className="min-w-0 flex-1 truncate text-left text-[10.5px] text-slate-400 transition hover:text-slate-200"
            >
              {job.book_title}
            </button>
            {job.meta?.build_memory && job.meta?.memory_missing && (
              <IconBrain className="h-3 w-3 shrink-0 text-violet-300/70" />
            )}
            <span className="shrink-0 font-mono text-[9.5px] text-slate-600">
              {estimate(job) ? formatEta(estimate(job)) : '—'}
            </span>
            <button
              onClick={() => run(`x${job.id}`, () => api.queueRemove(job.id), 'Снята из очереди')}
              className="shrink-0 rounded p-0.5 text-slate-600 transition hover:bg-white/5 hover:text-rose-300"
              title="Снять с очереди"
            >
              {busy === `x${job.id}` ? <Spinner className="h-3 w-3" /> : <IconX className="h-3 w-3" />}
            </button>
          </div>
        ))}
      </div>
    )
  }

  return (
    <Card
      title="Очередь на ночь"
      subtitle={
        queue.length
          ? `${queue.length} ${plural(queue.length, ['книга', 'книги', 'книг'])} ждут своей очереди`
          : 'Книги переводятся по одной: модель и видеопамять не делятся'
      }
      right={
        queue.length > 0 ? (
          <Btn
            size="sm"
            variant="soft"
            onClick={() => run('clear', () => api.queueClear(), 'Очередь очищена')}
            disabled={busy === 'clear'}
          >
            Очистить очередь
          </Btn>
        ) : undefined
      }
    >
      {active && (
        <div className="flex items-center gap-3 rounded-xl border border-violet-400/20 bg-violet-500/[0.07] px-3 py-2.5">
          <Spinner className="h-3.5 w-3.5 shrink-0 text-violet-300" />
          <button
            onClick={() => onOpen(active.book_id)}
            className="min-w-0 flex-1 truncate text-left text-[12px] font-medium text-slate-100 hover:text-white"
          >
            {active.book_title}
          </button>
          <span className="shrink-0 text-[10px] uppercase tracking-[0.12em] text-violet-300/80">
            {active.progress?.stage === 'memory' ? 'память' : 'перевод'}
          </span>
          <span className="shrink-0 font-mono text-[10px] text-slate-400">
            {active.progress?.total
              ? `${active.progress.done ?? 0}/${active.progress.total}`
              : 'подготовка'}
          </span>
          <span className="shrink-0 font-mono text-[10px] text-slate-500">
            {formatEta(active.progress?.eta)}
          </span>
        </div>
      )}

      {queue.length === 0 ? (
        <p className="mt-3 text-[11.5px] leading-relaxed text-slate-600">
          Отметьте книги в библиотеке и нажмите «В очередь» — ночью они переведутся одна за другой,
          каждая с памятью книги, аудитом и исправлением ошибок.
        </p>
      ) : (
        <div className="mt-3 space-y-1.5">
          {queue.map((job, index) => (
            <div
              key={job.id}
              className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-xl border border-white/[0.05] bg-white/[0.02] px-3 py-2"
            >
              <span className="w-4 shrink-0 text-right font-mono text-[10.5px] text-slate-600">{index + 2}</span>
              <button
                onClick={() => onOpen(job.book_id)}
                className="min-w-0 flex-1 truncate text-left text-[12px] text-slate-200 transition hover:text-white"
              >
                {job.book_title}
              </button>
              {job.meta?.build_memory && job.meta?.memory_missing && (
                <Pill tone="violet" dot={false}>
                  <IconBrain className="h-3 w-3" /> + память
                </Pill>
              )}
              {job.meta?.model && <span className="font-mono text-[10px] text-slate-600">{job.meta.model}</span>}
              {job.meta?.chapters ? (
                <span className="text-[10px] text-slate-600">{job.meta.chapters} гл.</span>
              ) : null}
              <span className="inline-flex items-center gap-1 font-mono text-[10.5px] text-slate-500">
                <IconClock className="h-3 w-3" />
                {estimate(job) ? formatEta(estimate(job)) : 'нет прошлого прогона'}
              </span>
              <span className="ml-auto flex shrink-0 items-center gap-1">
                <button
                  onClick={() => run(`u${job.id}`, () => api.queueMove(job.id, -1), 'Порядок обновлён')}
                  disabled={index === 0 || busy === `u${job.id}`}
                  className="rounded-md p-1 text-slate-600 transition enabled:hover:bg-white/5 enabled:hover:text-slate-300 disabled:opacity-30"
                  title="Выше"
                >
                  <IconChevronDown className="h-3.5 w-3.5 rotate-180" />
                </button>
                <button
                  onClick={() => run(`d${job.id}`, () => api.queueMove(job.id, 1), 'Порядок обновлён')}
                  disabled={index === queue.length - 1 || busy === `d${job.id}`}
                  className="rounded-md p-1 text-slate-600 transition enabled:hover:bg-white/5 enabled:hover:text-slate-300 disabled:opacity-30"
                  title="Ниже"
                >
                  <IconChevronDown className="h-3.5 w-3.5" />
                </button>
                <button
                  onClick={() => run(`x${job.id}`, () => api.queueRemove(job.id), 'Снята из очереди')}
                  disabled={busy === `x${job.id}`}
                  className="rounded-md p-1 text-slate-600 transition hover:bg-white/5 hover:text-rose-300"
                  title="Снять с очереди"
                >
                  {busy === `x${job.id}` ? <Spinner className="h-3.5 w-3.5" /> : <IconX className="h-3.5 w-3.5" />}
                </button>
              </span>
            </div>
          ))}

          <div className={cx('mt-3 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px]', total.known ? 'text-slate-500' : 'text-amber-300/80')}>
            <IconList className="h-3.5 w-3.5" />
            {total.known ? (
              <span>
                всего ≈ {formatEta(total.seconds)} — к <span className="tabular-nums text-slate-300">{finishTime(total.seconds)}</span>
              </span>
            ) : (
              <span>
                часть книг переводится впервые — время по прошлому прогону неизвестно.
                {total.seconds > 0 ? ` Остальное ≈ ${formatEta(total.seconds)}.` : ''}
              </span>
            )}
            <span className="text-slate-600">· Студию не закрывать: очередь живёт в её процессе</span>
          </div>
        </div>
      )}
    </Card>
  )
}
