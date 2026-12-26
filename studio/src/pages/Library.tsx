import { useEffect, useMemo, useState } from 'react'
import { api, Book, Bootstrap, errText, Job, llamaUsable } from '../api'
import { Cover } from '../Cover'
import QueuePanel from '../components/QueuePanel'
import {
  IconAlertCircle,
  IconBook,
  IconCheck,
  IconCheckCircle,
  IconDatabase,
  IconFolder,
  IconList,
  IconPlus,
  IconSearch,
  IconSparkles,
} from '../icons'
import { Bar, Banner, Btn, Card, EmptyState, Pill, Skeleton, Spinner, cx, formatBytes, pct, statusMeta } from '../ui'
import { useNumberFormatter, useT } from '../i18n'

type Notify = (kind: 'ok' | 'err' | 'info' | 'warn', text: string) => void

// Кэш на уровне модуля: возврат из карточки книги не ждёт /api/library,
// список показывается сразу и обновляется ответом сервера.
let cachedBooks: Book[] | null = null

export default function Library({
  bootstrap,
  active,
  queue,
  onOpen,
  notify,
  onChanged,
}: {
  bootstrap: Bootstrap
  active: Job | null
  queue: Job[]
  onOpen: (id: string) => void
  notify: Notify
  onChanged: () => void
}) {
  const t = useT('library')
  const tc = useT('common')
  const formatNumber = useNumberFormatter()
  const [books, setBooks] = useState<Book[] | null>(cachedBooks)
  const [query, setQuery] = useState('')
  const [importing, setImporting] = useState(false)
  const [picked, setPicked] = useState<Set<string>>(new Set())
  const [skipDone, setSkipDone] = useState(true)
  const [queueing, setQueueing] = useState(false)

  const load = () =>
    api
      .library()
      .then((data) => {
        cachedBooks = data.books
        setBooks(data.books)
      })
      .catch((error) => notify('err', errText(error)))

  useEffect(() => {
    load()
  }, [])

  const importBook = async () => {
    setImporting(true)
    try {
      const { path } = await api.pick()
      if (!path) return
      const result = await api.importBook(path)
      // Тот же файл под другим именем не копируется: книга уже в библиотеке.
      notify(
        result.duplicate ? 'warn' : 'ok',
        result.duplicate
          ? t('bookExists', { title: result.book.title })
          : t('bookAdded', { title: result.book.title }),
      )
      await load()
      onChanged()
    } catch (error) {
      notify('err', errText(error))
    } finally {
      setImporting(false)
    }
  }

  // Порядок задаёт сервер: сначала непереведённые и требующие правки,
  // внутри — по дате добавления файла. Здесь только поиск.
  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase()
    if (!needle) return books ?? []
    return (books ?? []).filter((book) =>
      `${book.title} ${book.author} ${book.path}`.toLowerCase().includes(needle),
    )
  }, [books, query])

  // Занятые книги нельзя поставить второй раз — они уже переводятся или ждут.
  const busyIds = useMemo(() => {
    const ids = new Set(queue.map((job) => job.book_id))
    if (active) ids.add(active.book_id)
    return ids
  }, [active, queue])

  const toggle = (id: string) =>
    setPicked((current) => {
      const next = new Set(current)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })

  const pickUntranslated = () =>
    setPicked(new Set(filtered.filter((book) => book.status !== 'translated' && !busyIds.has(book.id)).map((book) => book.id)))

  const chosen = useMemo(() => [...picked].filter((id) => !busyIds.has(id)), [picked, busyIds])

  const enqueue = async () => {
    setQueueing(true)
    try {
      const result = await api.queueAdd(chosen, {
        model: bootstrap.config.model,
        chapters: null,
        think: false,
        source_lang: bootstrap.config.source_lang,
        target_lang: bootstrap.config.target_lang,
        auto_audit: true,
        auto_fix: true,
        build_memory: true,
        memory_fresh: false,
        skip_done: skipDone,
      })
      const skipped = result.skipped.length
      notify(
        result.queued.length ? 'ok' : 'warn',
        result.queued.length
          ? t('queuedCount', { n: result.queued.length, skipped })
          : t('queueNothing', { reason: result.skipped[0]?.reason ?? t('queueReasonBusy') }),
      )
      setPicked(new Set())
      onChanged()
    } catch (error) {
      notify('err', errText(error))
    } finally {
      setQueueing(false)
    }
  }

  return (
    <div className="mx-auto max-w-[1180px] space-y-7 animate-fadeIn">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-white">{t('pageTitle')}</h1>
          <p className="mt-1 text-[13px] text-slate-500">{t('pageHint')}</p>
        </div>
        <Btn variant="primary" onClick={importBook} disabled={importing} className="h-10 px-4">
          {importing ? <Spinner /> : <IconPlus className="h-4 w-4" />}
          {t('addBook')}
        </Btn>
      </header>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <MiniStat
          icon={<IconBook className="h-4 w-4" />}
          label={t('statBooks')}
          value={bootstrap.counts.books}
          hint={t('statWithMemory', { n: bootstrap.counts.memory })}
        />
        <MiniStat
          icon={<IconCheckCircle className="h-4 w-4" />}
          label={t('statTranslated')}
          value={bootstrap.counts.translated}
          hint={t('statTranslatedHint')}
          tone="text-emerald-300"
        />
        <MiniStat
          icon={<IconAlertCircle className="h-4 w-4" />}
          label={t('statAttention')}
          value={bootstrap.counts.attention}
          hint={t('statAttentionHint')}
          tone={bootstrap.counts.attention ? 'text-amber-300' : 'text-slate-100'}
        />
        <MiniStat
          icon={<IconDatabase className="h-4 w-4" />}
          label={t('statTm')}
          value={formatNumber(bootstrap.tm_records)}
          hint={t('statTmHint')}
          tone="text-sky-300"
        />
      </div>

      {(active || queue.length > 0) && (
        <QueuePanel active={active} queue={queue} notify={notify} onOpen={onOpen} onChanged={onChanged} />
      )}

      <div className="flex flex-wrap items-center gap-3">
        <div className="relative min-w-[240px] flex-1">
          <IconSearch className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-600" />
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder={t('searchPlaceholder')}
            className="h-10 w-full rounded-xl border border-white/[0.07] bg-ink-850/70 pl-9 pr-3 text-sm text-slate-200 outline-none transition placeholder:text-slate-600 focus:border-violet-400/50 focus:ring-2 focus:ring-violet-500/15"
          />
        </div>
        <span className="text-[11px] text-slate-600">{t('filesLocation')}</span>
      </div>

      <div className="flex flex-wrap items-center gap-2.5 rounded-2xl border border-white/[0.06] bg-ink-800/60 px-4 py-3">
        <span className="inline-flex items-center gap-2 text-[11.5px] text-slate-400">
          <IconList className="h-3.5 w-3.5 text-slate-600" />
          {t('nightQueue')}
        </span>
        {chosen.length > 0 ? (
          <span className="text-[11.5px] text-slate-500">{t('selectedCount', { n: chosen.length })}</span>
        ) : (
          <span className="text-[11.5px] text-slate-600">{t('pickHint')}</span>
        )}
        <label className="ml-auto inline-flex cursor-pointer items-center gap-1.5 text-[11px] text-slate-500">
          <input
            type="checkbox"
            checked={skipDone}
            onChange={(event) => setSkipDone(event.target.checked)}
            className="h-3.5 w-3.5 rounded border-white/20 bg-ink-850 accent-violet-400"
          />
          {t('skipDone')}
        </label>
        <Btn size="sm" onClick={pickUntranslated} disabled={!filtered.length}>
          {t('selectUntranslated')}
        </Btn>
        {picked.size > 0 && (
          <Btn size="sm" onClick={() => setPicked(new Set())}>
            {t('clearSelection')}
          </Btn>
        )}
        <Btn
          size="sm"
          variant="primary"
          onClick={enqueue}
          disabled={!chosen.length || queueing || !llamaUsable(bootstrap.llama)}
          title={
            llamaUsable(bootstrap.llama)
              ? t('enqueueTooltip')
              : t('enqueueBlocked')
          }
        >
          {queueing ? <Spinner className="h-3.5 w-3.5" /> : <IconList className="h-3.5 w-3.5" />}
          {t('enqueueButton', { n: chosen.length })}
        </Btn>
      </div>

      {books === null && (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
          {Array.from({ length: 6 }).map((_, index) => (
            <Skeleton key={index} className="h-[132px]" />
          ))}
        </div>
      )}

      {books !== null && filtered.length === 0 && (
        <EmptyState
          icon={<IconFolder className="h-5 w-5" />}
          title={query ? t('emptySearchTitle') : t('emptyLibraryTitle')}
          text={query ? t('emptySearchText') : t('emptyLibraryText')}
          action={
            !query && (
              <Btn variant="primary" onClick={importBook} disabled={importing}>
                <IconPlus className="h-3.5 w-3.5" /> {t('addBook')}
              </Btn>
            )
          }
        />
      )}

      {filtered.length > 0 && (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
          {filtered.map((book) => (
            <BookCard
              key={book.id}
              book={book}
              onOpen={onOpen}
              picked={picked.has(book.id)}
              onToggle={() => toggle(book.id)}
              queued={busyIds.has(book.id)}
            />
          ))}
        </div>
      )}
    </div>
  )
}

function MiniStat({
  icon,
  label,
  value,
  hint,
  tone = 'text-slate-100',
}: {
  icon: React.ReactNode
  label: string
  value: React.ReactNode
  hint: string
  tone?: string
}) {
  return (
    <div className="relative overflow-hidden rounded-2xl border border-white/[0.06] bg-ink-800/60 px-4 py-3.5 shadow-card">
      <div className="pointer-events-none absolute -right-6 -top-8 h-20 w-20 rounded-full bg-violet-500/10 blur-2xl" />
      <div className="flex items-center justify-between text-slate-600">
        <span className="text-[10px] font-semibold uppercase tracking-[0.14em]">{label}</span>
        {icon}
      </div>
      <div className={cx('mt-2 text-2xl font-semibold tabular-nums tracking-tight', tone)}>{value}</div>
      <div className="mt-0.5 text-[10.5px] text-slate-600">{hint}</div>
    </div>
  )
}

function BookCard({
  book,
  onOpen,
  picked,
  onToggle,
  queued,
}: {
  book: Book
  onOpen: (id: string) => void
  picked: boolean
  onToggle: () => void
  queued: boolean
}) {
  const t = useT('library')
  const tc = useT('common')
  const formatNumber = useNumberFormatter()
  const status = statusMeta(book.status)
  const coverage = book.status === 'translated'
    ? 100
    : book.run?.stats?.segments
      ? pct((book.run.stats.cached ?? 0) + (book.run.stats.translated ?? 0), book.run.stats.segments)
      : 0
  const errors = book.audit?.errors ?? 0
  const warnings = book.audit?.warnings ?? 0

  return (
    <Card
      pad={false}
      className="group cursor-pointer overflow-hidden transition duration-300 hover:-translate-y-0.5 hover:border-violet-400/25 hover:bg-ink-750/90 hover:shadow-lift"
    >
      <button onClick={() => onOpen(book.id)} className="w-full p-4 text-left">
        <div className="flex gap-3.5">
          <div className="cover-shine rounded-lg">
            <Cover id={book.id} tag={book.cover_tag} title={book.title} size="md" />
          </div>
          <div className="min-w-0 flex-1">
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <h3 className="line-clamp-2 text-[13.5px] font-semibold leading-snug text-slate-100 group-hover:text-white">
                  {book.title}
                </h3>
                <p className="mt-0.5 truncate text-[11px] text-slate-500">{book.author || t('authorUnknown')}</p>
              </div>
              <Pill tone={status.tone} pulse={status.pulse}>
                {status.label}
              </Pill>
            </div>

            <div className="mt-2.5 flex flex-wrap items-center gap-1.5 text-[10px] text-slate-600">
              <span className="rounded-md border border-white/[0.06] bg-white/[0.03] px-1.5 py-0.5 font-mono text-slate-400">
                {book.source_lang}→{book.target_lang}
              </span>
              <span>{formatBytes(book.size)}</span>
              {book.blocks ? (
                <span>· {t('blocksCount', { n: book.blocks, nFmt: formatNumber(book.blocks) })}</span>
              ) : null}
              {book.chapters ? <span>· {t('chaptersShort', { n: book.chapters })}</span> : null}
            </div>
          </div>
        </div>

        <div className="mt-3.5">
          <div className="mb-1.5 flex items-center justify-between text-[10.5px]">
            <span className="text-slate-600">
              {book.output ? t('progressReady') : book.run ? t('progressRunning') : t('progressNone')}
            </span>
            <span className="tabular-nums text-slate-500">{coverage}%</span>
          </div>
          <Bar value={coverage} max={100} tone={coverage === 100 ? 'green' : 'violet'} />
        </div>
      </button>

      <footer className="flex min-h-[38px] items-center gap-2 border-t border-white/[0.045] px-4 py-2">
        <button
          onClick={onToggle}
          disabled={queued}
          title={queued ? t('queuedTooltip') : t('pickTooltip')}
          className={cx(
            'inline-flex shrink-0 items-center gap-1.5 rounded-lg border px-2 py-1 text-[10.5px] transition',
            queued
              ? 'cursor-default border-violet-400/25 bg-violet-500/10 text-violet-200/80'
              : picked
                ? 'border-violet-400/40 bg-violet-500/15 text-violet-100'
                : 'border-white/[0.07] text-slate-500 hover:border-white/15 hover:text-slate-300',
          )}
        >
          <span
            className={cx(
              'flex h-3 w-3 items-center justify-center rounded-[4px] border',
              picked || queued ? 'border-violet-300/70 bg-violet-400/25' : 'border-white/20',
            )}
          >
            {(picked || queued) && <IconCheck className="h-2 w-2" />}
          </span>
          {queued ? tc('queued') : t('addToQueue')}
        </button>
        {errors > 0 ? (
          <Pill tone="red" dot={false}>
            <IconAlertCircle className="h-3 w-3" /> {t('auditErrors', { n: errors })}
          </Pill>
        ) : book.output ? (
          <Pill tone="green" dot={false}>
            <IconCheckCircle className="h-3 w-3" /> {t('auditPassed')}
          </Pill>
        ) : (
          <span className="text-[10.5px] text-slate-600">{t('auditNotRun')}</span>
        )}
        {warnings > 0 && <span className="text-[10.5px] text-amber-300/80">{t('auditWarnings', { n: warnings })}</span>}
        {book.memory && (
          <span className="ml-auto inline-flex items-center gap-1 text-[10.5px] text-violet-300/80">
            <IconSparkles className="h-3 w-3" /> {t('memoryBadge')}
          </span>
        )}
      </footer>
    </Card>
  )
}
