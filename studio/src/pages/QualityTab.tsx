import { memo, useCallback, useEffect, useMemo, useState } from 'react'
import { api, AuditReport, BookDetail, Bootstrap, errText, Finding, GlossaryStat, Job, LlamaState, ModelInfo, modelRunnable } from '../api'
import { JobLog } from '../components/JobLog'
import { IconAlertCircle, IconCheck, IconCheckCircle, IconRefresh, IconSearch, IconShield, IconWand } from '../icons'
import { IconFilter, IconStopCircle } from '../components/icons-extra'
import {
  Bar,
  Banner,
  Btn,
  Card,
  EmptyState,
  Field,
  Pill,
  Spinner,
  Stat,
  Switch,
  cx,
  formatDate,
  inputCls,
  pct,
} from '../ui'
import { useNumberFormatter, useT } from '../i18n'

type Group = {
  key: string
  chapter: number
  block: number
  severity: 'error' | 'warning'
  kinds: string[]
  findings: Finding[]
}

type TermRow = GlossaryStat & { missed: number; renamed: number }

type FixBody = {
  keys: string[]
  severity?: string
  kinds?: string[]
  model?: string
  think?: boolean | null
  dry_run?: boolean
}

function groupFindings(report: AuditReport): Group[] {  const map = new Map<string, Group>()
  for (const finding of report.findings) {
    const key = `${finding.chapter}:${finding.block}`
    const existing = map.get(key)
    if (existing) {
      existing.findings.push(finding)
      if (finding.severity === 'error') existing.severity = 'error'
      if (!existing.kinds.includes(finding.kind)) existing.kinds.push(finding.kind)
    } else {
      map.set(key, {
        key,
        chapter: finding.chapter,
        block: finding.block,
        severity: finding.severity,
        kinds: [finding.kind],
        findings: [finding],
      })
    }
  }
  return [...map.values()].sort(
    (a, b) => a.chapter - b.chapter || a.block - b.block,
  )
}

export default function QualityTab({
  detail,
  job,
  models,
  llama,
  config,
  busy,
  onAudit,
  onFix,
  onStop,
  onGoTranslate,
}: {
  detail: BookDetail
  job: Job | null
  models: ModelInfo[]
  llama: LlamaState
  config: Bootstrap['config']
  busy: boolean
  onAudit: () => void
  onFix: (body: FixBody) => void
  onStop: () => void
  onGoTranslate: () => void
}) {
  const report = detail.audit
  const t = useT('quality')
  const tc = useT('common')
  const formatNumber = useNumberFormatter()
  const [severity, setSeverity] = useState<'all' | 'error' | 'warning'>('all')
  const [kind, setKind] = useState('all')
  const [query, setQuery] = useState('')
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [fixModel, setFixModel] = useState('')
  // правка идёт моделью: пустой выбор = модель из конфига
  const chosenModel = fixModel || config.model
  const canFix = modelRunnable(llama, chosenModel)
  const [think, setThink] = useState<'auto' | 'on' | 'off'>('auto')
  const [dryRun, setDryRun] = useState(false)
  const [issueBusy, setIssueBusy] = useState(false)
  const [issueMsg, setIssueMsg] = useState('')

  const reportQuality = useCallback(
    async (keys: string[]) => {
      setIssueBusy(true)
      setIssueMsg(t('issuePreparing'))
      try {
        const res = await api.qualityIssue(detail.book.id, keys)
        setIssueMsg(
          res.opened
            ? t('issueOpened', { n: res.count })
            : t('issueLink', { url: res.url }),
        )
      } catch (error) {
        setIssueMsg(errText(error))
      } finally {
        setIssueBusy(false)
      }
    },
    [detail.book.id, t],
  )
  const reportOne = useCallback((key: string) => reportQuality([key]), [reportQuality])

  const running = !!job && ['queued', 'running', 'stopping'].includes(job.status)
  const fixRunning = running && job?.kind === 'fix'
  const auditRunning = running && job?.kind === 'audit'
  const lastFix = detail.last_fix
  const unchanged = useMemo(
    () => new Set((lastFix?.unchanged_blocks ?? []).map(([chapter, block]) => `${chapter}:${block}`)),
    [lastFix],
  )
  const residual = useMemo(() => new Set(lastFix?.keys ?? []), [lastFix])

  // Версия набора замечаний для сброса выбора: одни и те же счётчики при других
  // координатах (новый аудит после правки) не должны сохранять старый выбор,
  // а обновление детали страницы каждые 15 с не должно его снимать.
  const findingsVersion = useMemo(
    () =>
      report
        ? report.findings
            .map((finding) => `${finding.chapter}:${finding.block}:${finding.kind}:${finding.severity}`)
            .join('|')
        : '',
    [report],
  )

  useEffect(() => {
    setSelected(new Set())
    setIssueMsg('')
  }, [detail.book.id, findingsVersion, lastFix?.time])

  useEffect(() => {
    setFixModel((current) => current || detail.book.run?.model || '')
  }, [detail.book.run?.model])

  const groups = useMemo(() => (report ? groupFindings(report) : []), [report])
  const kinds = useMemo(() => [...new Set(groups.flatMap((group) => group.kinds))].sort(), [groups])

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase()
    return groups.filter((group) => {
      // смешанная группа (ошибка и предупреждение на одном блоке) видна
      // в обоих фильтрах: скрывать её из предупреждений — терять замечания
      if (severity !== 'all' && !group.findings.some((finding) => finding.severity === severity))
        return false
      if (kind !== 'all' && !group.kinds.includes(kind)) return false
      if (!needle) return true
      return group.findings.some((finding) =>
        `${finding.kind} ${finding.detail} ${finding.source} ${finding.target}`.toLowerCase().includes(needle),
      )
    })
  }, [groups, severity, kind, query])

  const toggle = useCallback((key: string) => {
    setSelected((current) => {
      const next = new Set(current)
      if (next.has(key)) next.delete(key)
      else next.add(key)
      return next
    })
  }, [])

  const allFilteredSelected = filtered.length > 0 && filtered.every((group) => selected.has(group.key))
  const toggleAll = () => {
    setSelected((current) => {
      const next = new Set(current)
      if (allFilteredSelected) filtered.forEach((group) => next.delete(group.key))
      else filtered.forEach((group) => next.add(group.key))
      return next
    })
  }

  // Клик по термину — тот же поиск по списку замечаний: исходник термина стоит
  // в формулировке пропуска, поэтому фильтр остаётся видимым и правится руками.
  // Повторный клик снимает его.
  const pickTerm = useCallback((original: string) => {
    setQuery((current) => (current.trim() === original ? '' : original))
    setSeverity((current) => (current === 'error' ? 'all' : current))
  }, [])

  const startFix = () =>
    onFix({
      keys: [...selected],
      severity: 'all',
      model: fixModel || undefined,
      think: think === 'auto' ? null : think === 'on',
      dry_run: dryRun,
    })

  if (!detail.output.path) {
    return (
      <EmptyState
        icon={<IconShield className="h-5 w-5" />}
        title={t('noOutputTitle')}
        text={t('noOutputText')}
        action={
          <Btn variant="primary" onClick={onGoTranslate}>
            {t('goTranslate')}
          </Btn>
        }
      />
    )
  }

  return (
    <div className="grid gap-4 xl:grid-cols-[1fr_360px]">
      <div className="space-y-4">
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <Stat
            label={t('errorsLabel')}
            value={report?.errors ?? 0}
            tone={report?.errors ? 'text-rose-300' : 'text-emerald-300'}
            icon={<IconAlertCircle className="h-3.5 w-3.5" />}
            hint={t('errorsHint')}
          />
          <Stat
            label={t('warningsLabel')}
            value={report?.warnings ?? 0}
            tone={report?.warnings ? 'text-amber-300' : 'text-slate-100'}
            hint={t('warningsHint')}
          />
          <Stat
            label={t('checkedBlocks')}
            value={formatNumber(report?.checked_blocks ?? 0)}
            hint={report ? t('checkedBlocksOf', { n: formatNumber(report.source_blocks) }) : t('auditNotRun')}
          />
          <Stat
            label={tc('glossary')}
            value={report ? `${Math.round(report.glossary_coverage * 100)}%` : '—'}
            tone={
              report && report.glossary_coverage < 0.8 ? 'text-amber-300' : 'text-emerald-300'
            }
            hint={t('glossaryHint')}
          />
        </div>

        {lastFix && !fixRunning && (
          <Card className="border-violet-400/20 bg-violet-500/[0.045]">
            <div className="flex items-start gap-3">
              <span className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-violet-500/15 text-violet-300">
                <IconWand className="h-4 w-4" />
              </span>
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                  <span className="text-[12.5px] font-medium text-slate-200">{t('lastFixTitle')}</span>
                  <span className="text-[10.5px] text-slate-600">{formatDate(lastFix.time)}</span>
                  <span className="text-[10.5px] text-slate-500">
                    {t('blocksCount', { n: lastFix.blocks })}
                    {lastFix.translated != null && t('retranslated', { n: lastFix.translated })}
                    {lastFix.changed != null && t('changedBlocks', { n: lastFix.changed })}
                  </span>
                </div>
                <div className="mt-1.5 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-slate-500">
                  <span>
                    {t('errorsWord')}{' '}
                    <span className="tabular-nums text-slate-300">{lastFix.before.errors}</span> →{' '}
                    <span
                      className={cx(
                        'tabular-nums',
                        lastFix.after.errors ? 'text-rose-300' : 'text-emerald-300',
                      )}
                    >
                      {lastFix.after.errors}
                    </span>
                  </span>
                  <span>
                    {t('warningsWord')}{' '}
                    <span className="tabular-nums text-slate-300">{lastFix.before.warnings}</span> →{' '}
                    <span className="tabular-nums text-slate-300">{lastFix.after.warnings}</span>
                  </span>
                </div>
                {lastFix.unchanged_blocks.length > 0 && (
                  <p className="mt-1.5 text-[10.5px] leading-relaxed text-amber-200/70">
                    {t('unchangedNote', { n: lastFix.unchanged_blocks.length })}
                  </p>
                )}
              </div>
            </div>
          </Card>
        )}

        {!report ? (
          <Card title={t('auditCardTitle')} subtitle={t('auditCardSubtitle')}>
            <div className="flex flex-wrap items-center gap-3">
              <Btn variant="primary" onClick={onAudit} disabled={running || busy}>
                {auditRunning ? <Spinner /> : <IconShield className="h-4 w-4" />}
                {auditRunning ? t('auditRunning') : t('auditStart')}
              </Btn>
              <p className="text-[11px] text-slate-600">
                {t('auditSavedNote')}
              </p>
            </div>
          </Card>
        ) : (
          <Card pad={false} className="overflow-hidden">
            <div className="flex flex-wrap items-center gap-2 border-b border-white/[0.05] px-4 py-3">
              <div className="flex items-center gap-1 rounded-lg border border-white/[0.06] bg-ink-900/70 p-0.5">
                {(
                  [
                    ['all', t('filterAll'), report.errors + report.warnings],
                    ['error', t('errorsLabel'), report.errors],
                    ['warning', t('filterWarnings'), report.warnings],
                  ] as const
                ).map(([key, label, count]) => (
                  <button
                    key={key}
                    onClick={() => setSeverity(key)}
                    className={cx(
                      'rounded-md px-2.5 py-1 text-[11px] font-medium transition',
                      severity === key ? 'bg-white/[0.09] text-white' : 'text-slate-500 hover:text-slate-300',
                    )}
                  >
                    {label} <span className="ml-0.5 tabular-nums text-slate-600">{count}</span>
                  </button>
                ))}
              </div>

              <div className="relative min-w-[150px]">
                <IconFilter className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-600" />
                <select
                  value={kind}
                  onChange={(event) => setKind(event.target.value)}
                  className="h-8 w-full appearance-none rounded-lg border border-white/[0.07] bg-ink-850/80 pl-8 pr-7 text-[11.5px] text-slate-300 outline-none focus:border-violet-400/50"
                >
                  <option value="all">{t('kindAny')}</option>
                  {kinds.map((item) => (
                    <option key={item} value={item}>
                      {item}
                    </option>
                  ))}
                </select>
              </div>

              <div className="relative min-w-[180px] flex-1">
                <IconSearch className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-600" />
                <input
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  placeholder={t('searchPlaceholder')}
                  className="h-8 w-full rounded-lg border border-white/[0.07] bg-ink-850/80 pl-8 pr-3 text-[11.5px] text-slate-200 outline-none placeholder:text-slate-600 focus:border-violet-400/50"
                />
              </div>

              <Btn
                variant="ghost"
                size="sm"
                className="ml-auto"
                disabled={issueBusy || !filtered.length}
                onClick={() =>
                  reportQuality(selected.size ? [...selected] : filtered.map((group) => group.key))
                }
                title={t('issueHint')}
              >
                {issueBusy ? (
                  <Spinner className="h-3.5 w-3.5" />
                ) : (
                  <IconAlertCircle className="h-3.5 w-3.5" />
                )}
                {t('issueButton', { n: selected.size || filtered.length })}
              </Btn>

              <button
                onClick={toggleAll}
                disabled={!filtered.length}
                className="rounded-lg px-2 py-1 text-[11px] text-slate-500 transition hover:bg-white/5 hover:text-slate-300 disabled:opacity-40"
              >
                {allFilteredSelected ? t('clearSelection') : t('selectAll')}
              </button>
            </div>

            {issueMsg && (
              <p className="break-words border-b border-white/[0.05] bg-ink-900/60 px-4 py-2 text-[11px] leading-snug text-slate-400">
                {issueMsg}
              </p>
            )}

            {filtered.length === 0 ? (
              <div className="flex flex-col items-center gap-2 px-6 py-14 text-center">
                <IconCheckCircle className="h-8 w-8 text-emerald-400/70" />
                <p className="text-sm font-medium text-slate-300">
                  {groups.length === 0 ? t('noFindingsTitle') : t('noMatchTitle')}
                </p>
                <p className="text-[11px] text-slate-600">
                  {groups.length === 0
                    ? t('checkedSummary', {
                        n: formatNumber(report.checked_blocks),
                        pct: Math.round(report.glossary_coverage * 100),
                      })
                    : t('refineFilterHint')}
                </p>
              </div>
            ) : (
              <div className="max-h-[620px] overflow-y-auto">
                {filtered.map((group) => (
                  <FindingRow
                    key={group.key}
                    group={group}
                    checked={selected.has(group.key)}
                    onToggle={toggle}
                    fixedBefore={residual.has(group.key)}
                    unchanged={unchanged.has(group.key)}
                    busy={issueBusy}
                    onReport={reportOne}
                  />
                ))}
              </div>
            )}
          </Card>
        )}
      </div>

      <div className="space-y-4">
        <Card
          title={t('fixTitle')}
          subtitle={
            selected.size
              ? t('selectedBlocks', { n: selected.size })
              : t('pickFindingsHint')
          }
        >
          <div className="space-y-3">
            <Field label={tc('model')} hint={t('fixModelHint')}>
              <select value={fixModel} onChange={(event) => setFixModel(event.target.value)} className={inputCls}>
                <option value="">{t('modelAsConfig')}</option>
                {models.map((model) => (
                  <option key={model.name} value={model.name}>
                    {model.name}
                    {model.present ? '' : ` — ${t('noGguf')}`}
                  </option>
                ))}
              </select>
            </Field>

            <Field label={t('thinkLabel')}>
              <select
                value={think}
                onChange={(event) => setThink(event.target.value as typeof think)}
                className={inputCls}
              >
                <option value="auto">{t('thinkAuto')}</option>
                <option value="on">{t('thinkOn')}</option>
                <option value="off">{t('thinkOff')}</option>
              </select>
            </Field>

            <Switch
              checked={dryRun}
              onChange={setDryRun}
              label={t('dryRunLabel')}
              hint={t('dryRunHint')}
            />

            {!canFix && (
              <Banner kind="err">
                {llama.binary_found
                  ? t('modelUnavailable', { name: chosenModel })
                  : t('binMissing')}
              </Banner>
            )}

            {fixRunning ? (
              <Btn variant="danger" className="h-10 w-full" onClick={onStop} disabled={job?.status === 'stopping'}>
                {job?.status === 'stopping' ? <Spinner /> : <IconStopCircle className="h-4 w-4" />}
                {job?.status === 'stopping' ? t('stopping') : t('stopFix')}
              </Btn>
            ) : (
              <Btn
                variant="primary"
                className="h-10 w-full"
                onClick={startFix}
                disabled={!selected.size || running || busy || !canFix}
              >
                <IconWand className="h-4 w-4" />
                {dryRun ? t('dryRunAction') : t('fixSelected', { n: selected.size || '' }).trim()}
              </Btn>
            )}

            <p className="text-[10.5px] leading-relaxed text-slate-600">
              {t('fixExplain')}
            </p>

            {!running && (
              <Btn size="sm" variant="ghost" className="w-full" onClick={onAudit} disabled={busy}>
                <IconRefresh className="h-3.5 w-3.5" /> {t('rerunAudit')}
              </Btn>
            )}
          </div>
        </Card>

        {/* Пустой `glossary` — термины не проверялись вовсе (книга без памяти и без
            файла имён): карточка про «промахов нет» врала бы о не сделанной проверке. */}
        {report && report.glossary.length > 0 && (
          <GlossaryCard report={report} picked={query.trim()} onPick={pickTerm} />
        )}

        {report && (
          <Card title={t('structureTitle')} subtitle={t('structureSubtitle')}>
            <div className="space-y-2.5">
              <Compare label={t('chaptersCompare')} a={report.source_chapters} b={report.output_chapters} />
              <Compare label={t('blocksCompare')} a={report.source_blocks} b={report.output_blocks} />
              <div>
                <div className="mb-1 flex items-center justify-between text-[11px]">
                  <span className="text-slate-600">{t('checkedBlocks')}</span>
                  <span className="tabular-nums text-slate-400">
                    {formatNumber(report.checked_blocks)} / {formatNumber(report.source_blocks)}
                  </span>
                </div>
                <Bar value={report.checked_blocks} max={report.source_blocks || 1} />
              </div>
            </div>
          </Card>
        )}

        <JobLog
          job={job}
          title={job?.kind === 'fix' ? t('fixLogTitle') : t('auditLogTitle')}
          height="h-[260px]"
          empty={t('logEmpty')}
        />
      </div>
    </div>
  )
}

// memo: клик по чекбоксу перерисовывает две строки, а не все полторы тысячи
const FindingRow = memo(function FindingRow({
  group,
  checked,
  onToggle,
  fixedBefore,
  unchanged,
  busy,
  onReport,
}: {
  group: Group
  checked: boolean
  onToggle: (key: string) => void
  fixedBefore?: boolean
  unchanged?: boolean
  busy: boolean
  onReport: (key: string) => void
}) {
  const first = group.findings[0]
  const error = group.severity === 'error'
  const t = useT('quality')
  return (
    <div className="group relative">
      <label
      className={cx(
        'flex cursor-pointer gap-3 border-b border-white/[0.035] px-4 py-3 transition last:border-0',
        checked ? 'bg-violet-500/[0.06]' : 'hover:bg-white/[0.02]',
      )}
    >
      <span className="mt-0.5">
        <input type="checkbox" checked={checked} onChange={() => onToggle(group.key)} className="peer sr-only" />
        <span
          className={cx(
            'flex h-4 w-4 items-center justify-center rounded border transition',
            checked
              ? 'border-violet-400/70 bg-violet-500/70 text-white'
              : 'border-white/15 bg-white/[0.03] text-transparent',
          )}
        >
          <IconCheck className="h-3 w-3" />
        </span>
      </span>

      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <span className="font-mono text-[10.5px] text-slate-500">
            {t('chapterLabel', { n: group.chapter + 1 })}
            {group.block >= 0 ? t('paragraphLabel', { n: group.block + 1 }) : ''}
          </span>
          <Pill tone={error ? 'red' : 'amber'} dot={false}>
            {error ? t('severityError') : t('severityWarning')}
          </Pill>
          {group.kinds.map((item) => (
            <span
              key={item}
              className="rounded-md border border-white/[0.07] bg-white/[0.03] px-1.5 py-0.5 text-[10px] text-slate-400"
            >
              {item}
            </span>
          ))}
          {fixedBefore && (
            <span
              className={cx(
                'rounded-md border px-1.5 py-0.5 text-[10px]',
                unchanged
                  ? 'border-amber-400/25 bg-amber-400/[0.08] text-amber-200/80'
                  : 'border-rose-400/20 bg-rose-400/[0.06] text-rose-300/80',
              )}
            >
              {unchanged ? t('sameText') : t('residualAfterFix')}
            </span>
          )}
          {group.findings.length > 1 && (
            <span className="text-[10px] text-slate-600">{t('findingsCount', { n: group.findings.length })}</span>
          )}
        </div>

        <div className="mt-1.5 space-y-1">
          {group.findings.map((finding, index) => (
            <p key={index} className="text-[11.5px] leading-snug text-slate-300">
              {finding.detail}
            </p>
          ))}
        </div>

        {(first.source || first.target) && (
          <div className="mt-2 grid gap-1.5 sm:grid-cols-2">
            {first.source && (
              <div>
                <div className="mb-0.5 text-[9px] uppercase tracking-[0.12em] text-slate-600">{t('sourceLabel')}</div>
                <p className="line-clamp-2 rounded-lg border border-white/[0.05] bg-ink-950/50 px-2.5 py-1.5 text-[10.5px] leading-snug text-slate-500">
                  {first.source}
                </p>
              </div>
            )}
            {first.target && (
              <div>
                <div className="mb-0.5 text-[9px] uppercase tracking-[0.12em] text-amber-200/40">{t('targetLabel')}</div>
                <p className="line-clamp-2 rounded-lg border border-amber-400/10 bg-amber-400/[0.04] px-2.5 py-1.5 text-[10.5px] leading-snug text-amber-100/80">
                  {first.target}
                </p>
              </div>
            )}
          </div>
        )}
      </div>
      </label>
      <button
        onClick={() => onReport(group.key)}
        disabled={busy}
        title={t('rowReportHint')}
        className="absolute right-3 top-2.5 hidden items-center gap-1 rounded-lg border border-white/10 bg-ink-850/95 px-2 py-1 text-[10.5px] text-slate-400 transition hover:text-rose-200 disabled:opacity-50 group-hover:flex"
      >
        <IconAlertCircle className="h-3.5 w-3.5" />{t('rowReportButton')}
      </button>
    </div>
  )
})

// Семь строк — сколько влезает в окно 400px без прокрутки: предпросмотр виден
// целиком, а разворачивание уже листает длинный список.
const TERM_PREVIEW = 7

// Таблица по терминам — противовес флуду: аудит намеренно пишет пропуск на каждое
// место (инвариант 27), и в Mazywood это 460 строк из 7 терминов. Здесь те же
// данные агрегированы: `_GlossaryIndex.stats` уже отдаёт строки «худшие первыми»,
// поэтому пересортировка сверху только разошлась бы с CLI-таблицей.
function GlossaryCard({
  report,
  picked,
  onPick,
}: {
  report: AuditReport
  picked: string
  onPick: (original: string) => void
}) {
  const t = useT('quality')
  const formatNumber = useNumberFormatter()
  const [onlyMissed, setOnlyMissed] = useState(true)
  const [expanded, setExpanded] = useState(false)

  // `missed` — свойство dataclass'а, в JSON его нет: выводится из счётчиков.
  // Отчёты прежних версий не знают `renamed`, поэтому `?? 0` обязателен:
  // без него вычитание даёт NaN, и фильтр «только с промахами» молча пустеет.
  const rows = useMemo<TermRow[]>(
    () =>
      report.glossary.map((stat) => {
        const renamed = stat.renamed ?? 0
        return {
          ...stat,
          renamed,
          missed: Math.max(stat.mentioned - stat.matched - renamed, 0),
        }
      }),
    [report],
  )
  const mentioned = rows.reduce((sum, row) => sum + row.mentioned, 0)
  const missed = rows.reduce((sum, row) => sum + row.missed, 0)
  const renamed = rows.reduce((sum, row) => sum + row.renamed, 0)
  const visible = useMemo(
    () => (onlyMissed ? rows.filter((row) => row.missed || row.renamed) : rows),
    [rows, onlyMissed],
  )
  const shown = expanded ? visible : visible.slice(0, TERM_PREVIEW)
  const needle = picked.toLowerCase()

  return (
    <Card
      title={t('termsTitle')}
      subtitle={t('termsSubtitle', {
        missed: formatNumber(missed),
        renamed: formatNumber(renamed),
        mentioned: formatNumber(mentioned),
      })}
      right={
        <Btn
          size="sm"
          variant="ghost"
          onClick={() => {
            setOnlyMissed((value) => !value)
            setExpanded(false)
          }}
        >
          <IconFilter className="h-3.5 w-3.5" />
          {onlyMissed ? t('termsShowClean') : t('termsOnlyMissed')}
        </Btn>
      }
    >
      {visible.length === 0 ? (
        <p className="text-[11px] leading-relaxed text-emerald-300/75">{t('termsCleanNote')}</p>
      ) : (
        <div className="space-y-1">
          <div className="max-h-[400px] space-y-1 overflow-y-auto pr-0.5">
            {shown.map((row) => (
              <TermRowView
                key={row.original}
                row={row}
                active={row.original.toLowerCase() === needle}
                onPick={onPick}
              />
            ))}
          </div>
          {visible.length > shown.length ? (
            <button
              onClick={() => setExpanded(true)}
              className="w-full rounded-lg py-1 text-[11px] text-slate-500 transition hover:bg-white/5 hover:text-slate-300"
            >
              {t('termsShowRest', { n: visible.length - shown.length })}
            </button>
          ) : (
            expanded && (
              <button
                onClick={() => setExpanded(false)}
                className="w-full rounded-lg py-1 text-[11px] text-slate-500 transition hover:bg-white/5 hover:text-slate-300"
              >
                {t('termsCollapse')}
              </button>
            )
          )}
          <p className="pt-0.5 text-[10.5px] leading-relaxed text-slate-600">{t('termsHint')}</p>
        </div>
      )}
    </Card>
  )
}

function TermRowView({
  row,
  active,
  onPick,
}: {
  row: TermRow
  active: boolean
  onPick: (original: string) => void
}) {
  const t = useT('quality')
  const ratio = row.mentioned > 0 ? row.matched / row.mentioned : 1
  const tone = ratio < 0.5 ? 'red' : ratio < 0.8 ? 'amber' : 'green'
  return (
    <button
      onClick={() => onPick(row.original)}
      title={t('termRowHint')}
      className={cx(
        'block w-full rounded-lg border px-2.5 py-1.5 text-left transition',
        active
          ? 'border-violet-400/40 bg-violet-500/[0.08]'
          : 'border-transparent hover:border-white/[0.07] hover:bg-white/[0.03]',
      )}
    >
      <div className="flex items-center gap-2">
        <div className="flex min-w-0 flex-1 items-baseline gap-1.5">
          <span className="truncate text-[11.5px] text-slate-200">{row.original}</span>
          <span className="shrink-0 text-[11px] text-slate-600">→</span>
          <span className="truncate text-[11.5px] text-amber-100/75">«{row.translation}»</span>
        </div>
        <span className="shrink-0 text-[9.5px] uppercase tracking-[0.08em] text-slate-600">
          {row.kind}
        </span>
        <span className="shrink-0 tabular-nums text-[11px] text-slate-400">
          {row.matched}/{row.mentioned}
        </span>
        {row.renamed > 0 && (
          <span
            title={t('termRenamedHint')}
            className="shrink-0 rounded-md border border-violet-400/25 bg-violet-400/[0.07] px-1.5 py-0.5 text-[10px] tabular-nums text-violet-300/85"
          >
            ≈{row.renamed}
          </span>
        )}
        {row.missed > 0 ? (
          <span
            className={cx(
              'shrink-0 rounded-md border px-1.5 py-0.5 text-[10px] tabular-nums',
              tone === 'red'
                ? 'border-rose-400/25 bg-rose-400/[0.07] text-rose-300/85'
                : 'border-amber-400/25 bg-amber-400/[0.07] text-amber-200/80',
            )}
          >
            −{row.missed}
          </span>
        ) : (
          <IconCheck className="h-3 w-3 shrink-0 text-emerald-400/60" />
        )}
      </div>
      <Bar value={row.matched} max={row.mentioned} tone={tone} className="mt-1.5 h-1" />
    </button>
  )
}

function Compare({ label, a, b }: { label: string; a: number; b: number }) {
  const tone = a === b ? 'text-slate-400' : 'text-amber-300'
  return (
    <div className="flex items-center justify-between text-[11px]">
      <span className="text-slate-600">{label}</span>
      <span className={cx('tabular-nums', tone)}>
        {a} → {b}
        {a !== b && <span className="ml-1 text-[10px]">≠</span>}
      </span>
    </div>
  )
}
