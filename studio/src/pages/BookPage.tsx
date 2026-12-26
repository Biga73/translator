import { useEffect, useRef, useState } from 'react'
import { api, BookDetail, Bootstrap, errText, isGone, Job, llamaUsable, ModelInfo } from '../api'
import { Cover } from '../Cover'
import { useInterval, useJob } from '../hooks'
import { IconAlertCircle, IconArrowLeft, IconBrain, IconFolder, IconList, IconShield, IconSparkles } from '../icons'
import {
  Bar,
  Btn,
  Card,
  Pill,
  Skeleton,
  Spinner,
  Tabs,
  cx,
  formatBytes,
  formatDate,
  pct,
  statusMeta,
} from '../ui'
import { useNumberFormatter, useT } from '../i18n'
import TranslateTab, { RunOptions } from './TranslateTab'
import QualityTab from './QualityTab'
import MemoryTab from './MemoryTab'

type Notify = (kind: 'ok' | 'err' | 'info' | 'warn', text: string) => void
type TabKey = 'translate' | 'quality' | 'memory'

// Последняя карточка книги живёт между переходами: при возврате страница
// рисуется сразу из кэша, а свежие данные приходят следом.
const detailCache = new Map<string, BookDetail>()

function initialTab(): TabKey {
  const value = window.location.hash.replace(/^#/, '').split('/')[3]
  return value === 'quality' || value === 'memory' ? value : 'translate'
}

export default function BookPage({
  id,
  bootstrap,
  active,
  notify,
  onBack,
  onRefresh,
}: {
  id: string
  bootstrap: Bootstrap
  active: Job | null
  notify: Notify
  onBack: () => void
  onRefresh: () => void
}) {
  const t = useT('book')
  const tc = useT('common')
  const formatNumber = useNumberFormatter()
  const [detail, setDetail] = useState<BookDetail | null>(() => detailCache.get(id) ?? null)
  const [error, setError] = useState('')
  const [tab, setTab] = useState<TabKey>(initialTab)
  const [autoTab, setAutoTab] = useState(true)
  const [jobId, setJobId] = useState<string | null>(null)
  const [options, setOptions] = useState<RunOptions>({
    model: bootstrap.config.model,
    chapters: null,
    think: false,
    sourceLang: bootstrap.config.source_lang,
    targetLang: bootstrap.config.target_lang,
    autoAudit: true,
    autoFix: true,
    buildMemory: true,
  })
  const pairBook = useRef('')

  const load = async (quiet = false) => {
    try {
      const next = await api.book(id)
      detailCache.set(id, next)
      setDetail(next)
      setError('')
      if (next.job) setJobId(next.job.id)
      if (pairBook.current !== next.book.id) {
        pairBook.current = next.book.id
        setOptions((prev) => ({
          ...prev,
          sourceLang: next.book.source_lang,
          targetLang: next.book.target_lang,
        }))
      }
    } catch (err) {
      // 404 — книга удалена или ещё не сканирована: показываем ошибку и выбрасываем
      // кэш, иначе карточка переведённой книги висит после её удаления. Сетевую
      // ошибку при наличии кэша переживаем молча: данные на экране не устарели.
      if (isGone(err)) {
        detailCache.delete(id)
        setDetail(null)
        setError(errText(err))
      } else if (!detailCache.has(id)) {
        setError(errText(err))
      }
    }
  }

  useEffect(() => {
    setDetail(detailCache.get(id) ?? null)
    setError('')
    setJobId(null)
    setAutoTab(true)
    load()
  }, [id])

  useEffect(() => {
    if (!detail || !autoTab) return
    const explicit = window.location.hash.replace(/^#/, '').split('/')[3]
    if (!explicit) {
      const activeHere = active && active.book_id === id && ['queued', 'running', 'stopping'].includes(active.status)
      const kind = activeHere ? active.kind : detail.job?.kind
      if (kind === 'memory') setTab('memory')
      else if (kind === 'audit' || kind === 'fix') setTab('quality')
      else setTab('translate')
    }
    setAutoTab(false)
  }, [detail, autoTab, active, id])

  useEffect(() => {
    setOptions((current) => ({ ...current, model: current.model || bootstrap.config.model }))
  }, [bootstrap.config.model])

  useEffect(() => {
    if (active && active.book_id === id) setJobId(active.id)
  }, [active?.id, active?.book_id, id])

  const job = useJob(jobId, (finished) => {
    load(true)
    onRefresh()
    if (finished.status === 'done') {
      if (finished.kind === 'translate') {
        const autoFix = finished.result?.auto_fix as
          | {
              before: { errors: number }
              after: { errors: number }
              changed: number | null
              blocks: number | null
            }
          | null
          | undefined
        notify(
          'ok',
          autoFix
            ? t('toastTranslateDoneErrors', { before: autoFix.before.errors, after: autoFix.after.errors }) +
                (autoFix.changed != null
                  ? t('toastChangedBlocks', { changed: autoFix.changed, blocks: autoFix.blocks ?? 0 })
                  : '')
            : t('toastTranslateSaved'),
        )
      }
      if (finished.kind === 'audit') notify('ok', t('toastAuditDone'))
      if (finished.kind === 'fix') {
        const lastFix = finished.result?.last_fix as
          | { before: { errors: number }; after: { errors: number }; changed: number | null; blocks: number }
          | undefined
        notify(
          'ok',
          lastFix
            ? t('toastFixDoneErrors', { before: lastFix.before.errors, after: lastFix.after.errors }) +
              (lastFix.changed != null
                ? t('toastChangedBlocks', { changed: lastFix.changed, blocks: lastFix.blocks })
                : '')
            : t('toastFixDone'),
        )
      }
      if (finished.kind === 'memory') notify('ok', t('toastMemoryUpdated'))
    }
    if (finished.status === 'error') notify('err', finished.error || t('toastJobFailed'))
  })

  const running = !!job && ['queued', 'running', 'stopping'].includes(job.status)
  const othersBusy = !!active && active.book_id !== id
  const llama = bootstrap.llama
  const models: ModelInfo[] = llama.models

  useInterval(() => load(true), 15000, running)

  const changeTab = (key: TabKey) => {
    setTab(key)
    history.replaceState(null, '', `#/book/${id}/${key}`)
  }

  const startTranslate = async (enqueue = false) => {
    if (options.sourceLang === options.targetLang) {
      notify('err', t('errSameLanguages'))
      return
    }
    const intoQueue = enqueue || othersBusy
    try {
      const created = await api.translate(id, {
        model: options.model,
        chapters: options.chapters,
        think: options.think,
        source_lang: options.sourceLang,
        target_lang: options.targetLang,
        auto_audit: options.autoAudit,
        auto_fix: options.autoFix,
        build_memory: options.buildMemory,
        memory_fresh: false,
        enqueue: intoQueue,
      })
      setJobId(created.id)
      changeTab('translate')
      notify(
        'info',
        intoQueue
          ? t('infoQueued')
          : options.buildMemory && !detail?.book.memory
            ? t('infoMemoryThenTranslate')
            : t('infoTranslateStarted'),
      )
    } catch (err) {
      notify('err', errText(err))
    }
  }

  const startAudit = async () => {
    try {
      const created = await api.runAudit(id)
      setJobId(created.id)
      changeTab('quality')
      notify('info', t('infoAuditStarted'))
    } catch (err) {
      notify('err', errText(err))
    }
  }

  const startFix = async (body: Parameters<typeof api.fix>[1]) => {
    try {
      const created = await api.fix(id, body)
      setJobId(created.id)
      changeTab('quality')
      notify('info', body.dry_run ? t('infoFixDryStarted') : t('infoFixStarted'))
    } catch (err) {
      notify('err', errText(err))
    }
  }

  const startMemory = async (body: Parameters<typeof api.buildMemory>[1]) => {
    try {
      const created = await api.buildMemory(id, body)
      setJobId(created.id)
      changeTab('memory')
      notify('info', t('infoMemoryStarted'))
    } catch (err) {
      notify('err', errText(err))
    }
  }

  const stop = async () => {
    if (!job) return
    try {
      await api.stopJob(job.id)
      notify('warn', t('warnStoppingAfterChunk'))
    } catch (err) {
      notify('err', errText(err))
    }
  }

  const reveal = async (target: 'output' | 'folder') => {
    try {
      await api.openBook(id, target)
    } catch (err) {
      notify('err', errText(err))
    }
  }

  if (error) {
    return (
      <div className="mx-auto max-w-xl py-16 text-center">
        <p className="text-sm text-rose-300">{error}</p>
        <Btn className="mt-4" onClick={onBack}>
          <IconArrowLeft className="h-4 w-4" /> {t('backToLibrary')}
        </Btn>
      </div>
    )
  }

  if (!detail) {
    return (
      <div className="mx-auto max-w-[1180px] space-y-4">
        <Skeleton className="h-8 w-40" />
        <Skeleton className="h-[210px]" />
        <Skeleton className="h-10 w-72" />
        <Skeleton className="h-[420px]" />
      </div>
    )
  }

  const book = detail.book
  const status = statusMeta(book.status)
  const coverage = pct(detail.totals.translated, detail.totals.blocks)
  const auditErrors = detail.audit?.errors ?? 0
  const auditWarnings = detail.audit?.warnings ?? 0
  const memory = detail.memory
  const memCount = (memory?.characters.length ?? 0) + (memory?.terms.length ?? 0)
  const memoryNeeded = !memory && !detail.output.path

  const tabs: { key: TabKey; label: string; count?: number; tone?: 'green' | 'red' | 'amber' | 'violet' }[] = [
    { key: 'memory', label: tc('memory'), count: memCount || undefined, tone: 'violet' },
    { key: 'translate', label: tc('translate') },
    {
      key: 'quality',
      label: t('tabQuality'),
      count: detail.audit ? auditErrors + auditWarnings : undefined,
      tone: auditErrors ? 'red' : 'amber',
    },
  ]

  return (
    <div className="mx-auto max-w-[1360px] space-y-5 animate-fadeIn">
      <div className="flex items-center gap-2 text-[12px] text-slate-600">
        <button onClick={onBack} className="inline-flex items-center gap-1.5 rounded-lg px-2 py-1 transition hover:bg-white/5 hover:text-slate-300">
          <IconArrowLeft className="h-3.5 w-3.5" /> {t('breadcrumbLibrary')}
        </button>
        <span className="text-slate-700">/</span>
        <span className="truncate text-slate-500">{book.title}</span>
      </div>

      <Card className="relative overflow-hidden" pad={false}>
        <div className="pointer-events-none absolute inset-x-0 top-0 h-40 bg-gradient-to-br from-violet-600/[0.12] via-indigo-600/[0.05] to-transparent" />
        <div className="relative flex flex-col gap-5 p-5 md:flex-row">
          <div className="cover-shine rounded-lg">
            <Cover id={book.id} tag={book.cover_tag} title={book.title} size="xl" rounded="rounded-lg" />
          </div>

          <div className="min-w-0 flex-1">
            <div className="flex flex-col gap-3 sm:flex-row sm:flex-wrap sm:items-start sm:gap-x-4 sm:gap-y-2">
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-2">
                  <Pill tone={status.tone} pulse={status.pulse}>{status.label}</Pill>
                  {book.memory ? (
                    <Pill tone="violet" dot={false}>
                      <IconSparkles className="h-3 w-3" /> {t('pillMemory')}
                    </Pill>
                  ) : (
                    <Pill tone="amber" dot={false}>
                      <IconBrain className="h-3 w-3" /> {t('pillMemoryPending')}
                    </Pill>
                  )}
                  {detail.queued && (
                    <Pill tone="violet" dot={false}>
                      <IconList className="h-3 w-3" /> {tc('queued')}
                    </Pill>
                  )}
                  {othersBusy && !detail.queued && <Pill tone="amber">{t('pillModelBusy')}</Pill>}
                </div>
                <h1 className="mt-2.5 text-[22px] font-semibold leading-tight tracking-tight text-white">{book.title}</h1>
                <p className="mt-1 text-[13px] text-slate-500">{book.author || t('authorUnknown')}</p>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <Btn size="sm" onClick={() => reveal('folder')} title={t('titleOpenFolder')}>
                  <IconFolder className="h-3.5 w-3.5" /> {t('folder')}
                </Btn>
                {detail.output.path && (
                  <Btn size="sm" variant="soft" onClick={() => reveal('output')}>
                    <IconSparkles className="h-3.5 w-3.5" /> {t('openBook')}
                  </Btn>
                )}
                {detail.output.path ? (
                  <Btn size="sm" variant="primary" onClick={startAudit} disabled={running || othersBusy}>
                    {running && job?.kind === 'audit' ? <Spinner className="h-3.5 w-3.5" /> : <IconShield className="h-3.5 w-3.5" />}
                    {t('auditButton')}
                  </Btn>
                ) : (
                  <Btn
                    size="sm"
                    variant="primary"
                    onClick={() => startTranslate()}
                    disabled={running || !llamaUsable(llama)}
                    title={othersBusy ? t('hintQueueTranslate') : t('hintFullRun')}
                  >
                    {running && job?.kind === 'translate' ? (
                      <Spinner className="h-3.5 w-3.5" />
                    ) : (
                      <IconSparkles className="h-3.5 w-3.5" />
                    )}
                    {running && job?.kind === 'translate'
                      ? job?.progress?.stage === 'memory'
                        ? t('stageCollectMemory')
                        : t('stageTranslating')
                      : othersBusy
                        ? t('queueForTranslate')
                        : detail.totals.translated > 0
                          ? t('continueTranslate')
                          : t('translateButton')}
                  </Btn>
                )}
              </div>
            </div>

            <div className="mt-4 grid grid-cols-2 gap-x-6 gap-y-2 text-[11.5px] sm:grid-cols-4">
              <Meta label={t('metaChapters')} value={formatNumber(detail.totals.chapters)} />
              <Meta label={t('metaBlocks')} value={formatNumber(detail.totals.blocks)} />
              <Meta label={t('metaMemory')} value={`${coverage}%`} hint={t('hintBlocks', { n: detail.totals.translated })} />
              <Meta label={t('metaFile')} value={formatBytes(book.size)} hint={`${book.source_lang} → ${book.target_lang}`} />
            </div>

            <div className="mt-4 max-w-xl">
              <div className="mb-1.5 flex items-center justify-between text-[10.5px] text-slate-600">
                <span>{t('coverageLabel')}</span>
                <span className="tabular-nums">{coverage}%</span>
              </div>
              <Bar value={coverage} max={100} tone={coverage === 100 ? 'green' : 'violet'} />
            </div>

            <div className="mt-4 flex flex-wrap items-center gap-x-4 gap-y-1 text-[10.5px] text-slate-600">
              {detail.output.path ? (
                <>
                  <span className="inline-flex items-center gap-1">
                    <IconSparkles className="h-3 w-3 text-emerald-400/70" />
                    {t('outputLine', { size: formatBytes(detail.output.size), time: formatDate(detail.output.time) })}
                  </span>
                  {detail.audit && (
                    <span className={cx('inline-flex items-center gap-1', auditErrors ? 'text-rose-300' : 'text-emerald-300')}>
                      <IconAlertCircle className="h-3 w-3" />
                      {t('auditSummary', { errors: auditErrors, warnings: auditWarnings })}
                    </span>
                  )}
                </>
              ) : memoryNeeded ? (
                <span className={options.buildMemory ? 'text-slate-500' : 'text-amber-300/70'}>
                  {options.buildMemory ? t('firstRunMemoryHint') : t('memoryOffHint')}
                </span>
              ) : (
                <span>{t('noTranslationYet')}</span>
              )}
              {book.run?.model && <span className="font-mono">{book.run.model}</span>}
              {memory && (
                <span className="inline-flex items-center gap-1 text-violet-300/80">
                  <IconBrain className="h-3 w-3" /> {t('memoryCounts', { names: memory.characters.length, terms: memory.terms.length })}
                </span>
              )}
            </div>
          </div>
        </div>
      </Card>

      <div className="flex flex-wrap items-center justify-between gap-3">
        <Tabs tabs={tabs} value={tab} onChange={changeTab} />
        {job && (
          <span className="font-mono text-[10.5px] text-slate-600">
            {job.kind === 'translate' ? t('kindTranslate') : job.kind === 'audit' ? t('kindAudit') : job.kind === 'fix' ? t('kindFix') : t('kindMemory')} · {job.status}
          </span>
        )}
      </div>

      {tab === 'translate' && (
        <TranslateTab
          detail={detail}
          job={job}
          models={models}
          languages={bootstrap.config.languages}
          llama={llama}
          options={options}
          onOptions={setOptions}
          onStart={startTranslate}
          onStop={stop}
          busy={othersBusy}
          onMemory={() => changeTab('memory')}
        />
      )}

      {tab === 'quality' && (
        <QualityTab
          detail={detail}
          job={job}
          models={models}
          llama={llama}
          config={bootstrap.config}
          busy={othersBusy}
          onAudit={startAudit}
          onFix={startFix}
          onStop={stop}
          onGoTranslate={() => changeTab('translate')}
        />
      )}

      {tab === 'memory' && (
        <MemoryTab
          detail={detail}
          job={job}
          models={models}
          llama={llama}
          config={bootstrap.config}
          busy={othersBusy}
          onBuild={startMemory}
          onStop={stop}
          notify={notify}
        />
      )}
    </div>
  )
}

function Meta({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div>
      <div className="text-[10px] uppercase tracking-[0.12em] text-slate-600">{label}</div>
      <div className="mt-0.5 font-medium text-slate-200">{value}</div>
      {hint && <div className="text-[10px] text-slate-600">{hint}</div>}
    </div>
  )
}
