import { useEffect, useMemo, useState } from 'react'
import { api, AuditReport, BookDetail, errText, Finding, Job, ModelInfo } from '../api'
import { JobLog } from '../components/JobLog'
import { IconAlertCircle, IconCheck, IconCheckCircle, IconRefresh, IconSearch, IconShield, IconWand } from '../icons'
import { IconFilter, IconStopCircle } from '../components/icons-extra'
import {
  Bar,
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
  plural,
} from '../ui'

type Group = {
  key: string
  chapter: number
  block: number
  severity: 'error' | 'warning'
  kinds: string[]
  findings: Finding[]
}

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
  online,
  busy,
  onAudit,
  onFix,
  onStop,
  onGoTranslate,
}: {
  detail: BookDetail
  job: Job | null
  models: ModelInfo[]
  online: boolean
  busy: boolean
  onAudit: () => void
  onFix: (body: FixBody) => void
  onStop: () => void
  onGoTranslate: () => void
}) {
  const report = detail.audit
  const [severity, setSeverity] = useState<'all' | 'error' | 'warning'>('all')
  const [kind, setKind] = useState('all')
  const [query, setQuery] = useState('')
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [fixModel, setFixModel] = useState('')
  const [think, setThink] = useState<'auto' | 'on' | 'off'>('auto')
  const [dryRun, setDryRun] = useState(false)
  const [issueBusy, setIssueBusy] = useState(false)
  const [issueMsg, setIssueMsg] = useState('')

  async function reportQuality(keys: string[]) {
    setIssueBusy(true)
    setIssueMsg('Собираю обращение…')
    try {
      const res = await api.qualityIssue(detail.book.id, keys)
      setIssueMsg(
        res.opened
          ? `Открыл форму по ${res.count} замечаниям — вставь фрагмент оригинала/перевода и свой вариант.`
          : `Браузер не открылся. Ссылка: ${res.url}`,
      )
    } catch (error) {
      setIssueMsg(errText(error))
    } finally {
      setIssueBusy(false)
    }
  }

  const running = !!job && ['queued', 'running', 'stopping'].includes(job.status)
  const fixRunning = running && job?.kind === 'fix'
  const auditRunning = running && job?.kind === 'audit'
  const lastFix = detail.last_fix
  const unchanged = useMemo(
    () => new Set((lastFix?.unchanged_blocks ?? []).map(([chapter, block]) => `${chapter}:${block}`)),
    [lastFix],
  )
  const residual = useMemo(() => new Set(lastFix?.keys ?? []), [lastFix])

  useEffect(() => {
    setSelected(new Set())
    setIssueMsg('')
  }, [report?.checked_blocks, report?.errors, report?.warnings, detail.book.id, lastFix?.time])

  useEffect(() => {
    setFixModel((current) => current || detail.book.run?.model || '')
  }, [detail.book.run?.model])

  const groups = useMemo(() => (report ? groupFindings(report) : []), [report])
  const kinds = useMemo(() => [...new Set(groups.flatMap((group) => group.kinds))].sort(), [groups])

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase()
    return groups.filter((group) => {
      if (severity !== 'all' && group.severity !== severity) return false
      if (kind !== 'all' && !group.kinds.includes(kind)) return false
      if (!needle) return true
      return group.findings.some((finding) =>
        `${finding.kind} ${finding.detail} ${finding.source} ${finding.target}`.toLowerCase().includes(needle),
      )
    })
  }, [groups, severity, kind, query])

  const toggle = (key: string) => {
    setSelected((current) => {
      const next = new Set(current)
      if (next.has(key)) next.delete(key)
      else next.add(key)
      return next
    })
  }

  const allFilteredSelected = filtered.length > 0 && filtered.every((group) => selected.has(group.key))
  const toggleAll = () => {
    setSelected((current) => {
      const next = new Set(current)
      if (allFilteredSelected) filtered.forEach((group) => next.delete(group.key))
      else filtered.forEach((group) => next.add(group.key))
      return next
    })
  }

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
        title="Проверять пока нечего"
        text="Аудит сравнивает исходник с готовой книгой: блоки, числа, inline-разметку и глоссарий. Сначала запустите перевод."
        action={
          <Btn variant="primary" onClick={onGoTranslate}>
            К переводу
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
            label="Ошибки"
            value={report?.errors ?? 0}
            tone={report?.errors ? 'text-rose-300' : 'text-emerald-300'}
            icon={<IconAlertCircle className="h-3.5 w-3.5" />}
            hint="ломают смысл или структуру"
          />
          <Stat
            label="Предупреждения"
            value={report?.warnings ?? 0}
            tone={report?.warnings ? 'text-amber-300' : 'text-slate-100'}
            hint="стоит посмотреть глазами"
          />
          <Stat
            label="Проверено блоков"
            value={(report?.checked_blocks ?? 0).toLocaleString('ru-RU')}
            hint={report ? `из ${report.source_blocks.toLocaleString('ru-RU')} в исходнике` : 'аудит не запускался'}
          />
          <Stat
            label="Глоссарий"
            value={report ? `${Math.round(report.glossary_coverage * 100)}%` : '—'}
            tone={
              report && report.glossary_coverage < 0.8 ? 'text-amber-300' : 'text-emerald-300'
            }
            hint="покрытие терминов и имён"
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
                  <span className="text-[12.5px] font-medium text-slate-200">Последняя правка</span>
                  <span className="text-[10.5px] text-slate-600">{formatDate(lastFix.time)}</span>
                  <span className="text-[10.5px] text-slate-500">
                    блоков {lastFix.blocks}
                    {lastFix.translated != null && ` · переведено заново ${lastFix.translated}`}
                    {lastFix.changed != null && ` · изменилось ${lastFix.changed}`}
                  </span>
                </div>
                <div className="mt-1.5 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-slate-500">
                  <span>
                    ошибки{' '}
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
                    предупреждения{' '}
                    <span className="tabular-nums text-slate-300">{lastFix.before.warnings}</span> →{' '}
                    <span className="tabular-nums text-slate-300">{lastFix.after.warnings}</span>
                  </span>
                </div>
                {lastFix.unchanged_blocks.length > 0 && (
                  <p className="mt-1.5 text-[10.5px] leading-relaxed text-amber-200/70">
                    Модель вернула прежний текст в {lastFix.unchanged_blocks.length}{' '}
                    {plural(lastFix.unchanged_blocks.length, ['блоке', 'блоках', 'блоках'])} — такие
                    замечания отмечены ниже.
                  </p>
                )}
              </div>
            </div>
          </Card>
        )}

        {!report ? (
          <Card title="Аудит ещё не запускался" subtitle="Проверка не тратит модель — это быстрый разбор файлов">
            <div className="flex flex-wrap items-center gap-3">
              <Btn variant="primary" onClick={onAudit} disabled={running || busy}>
                {auditRunning ? <Spinner /> : <IconShield className="h-4 w-4" />}
                {auditRunning ? 'Проверяю…' : 'Запустить аудит'}
              </Btn>
              <p className="text-[11px] text-slate-600">
                Результат сохранится в data/audit и появится здесь.
              </p>
            </div>
          </Card>
        ) : (
          <Card pad={false} className="overflow-hidden">
            <div className="flex flex-wrap items-center gap-2 border-b border-white/[0.05] px-4 py-3">
              <div className="flex items-center gap-1 rounded-lg border border-white/[0.06] bg-ink-900/70 p-0.5">
                {(
                  [
                    ['all', 'Все', report.errors + report.warnings],
                    ['error', 'Ошибки', report.errors],
                    ['warning', 'Предупр.', report.warnings],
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
                  <option value="all">Любой тип</option>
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
                  placeholder="Поиск по тексту замечания…"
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
                title="Заполнит шаблон «Качество перевода» замечаниями аудита: модель, настройки прогона, главы и абзацы. Текст книги в issue не попадает."
              >
                {issueBusy ? (
                  <Spinner className="h-3.5 w-3.5" />
                ) : (
                  <IconAlertCircle className="h-3.5 w-3.5" />
                )}
                В issue · {selected.size || filtered.length}
              </Btn>

              <button
                onClick={toggleAll}
                disabled={!filtered.length}
                className="rounded-lg px-2 py-1 text-[11px] text-slate-500 transition hover:bg-white/5 hover:text-slate-300 disabled:opacity-40"
              >
                {allFilteredSelected ? 'Снять выбор' : 'Выбрать всё'}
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
                  {groups.length === 0 ? 'Замечаний нет — книга чистая' : 'Под фильтр ничего не подходит'}
                </p>
                <p className="text-[11px] text-slate-600">
                  {groups.length === 0
                    ? `Проверено ${report.checked_blocks.toLocaleString('ru-RU')} блоков, глоссарий ${Math.round(report.glossary_coverage * 100)}%.`
                    : 'Измените тип замечания или строку поиска.'}
                </p>
              </div>
            ) : (
              <div className="max-h-[620px] overflow-y-auto">
                {filtered.map((group) => (
                  <FindingRow
                    key={group.key}
                    group={group}
                    checked={selected.has(group.key)}
                    onToggle={() => toggle(group.key)}
                    fixedBefore={residual.has(group.key)}
                    unchanged={unchanged.has(group.key)}
                    busy={issueBusy}
                    onReport={(key) => reportQuality([key])}
                  />
                ))}
              </div>
            )}
          </Card>
        )}
      </div>

      <div className="space-y-4">
        <Card
          title="Точечная правка"
          subtitle={
            selected.size
              ? `Выбрано блоков: ${selected.size}`
              : 'Отметьте замечания слева — правка идёт по блокам'
          }
        >
          <div className="space-y-3">
            <Field label="Модель" hint="По умолчанию — та, что переводила книгу">
              <select value={fixModel} onChange={(event) => setFixModel(event.target.value)} className={inputCls}>
                <option value="">как при переводе / из конфига</option>
                {models.map((model) => (
                  <option key={model.name} value={model.name}>
                    {model.name}
                  </option>
                ))}
              </select>
            </Field>

            <Field label="Размышления">
              <select
                value={think}
                onChange={(event) => setThink(event.target.value as typeof think)}
                className={inputCls}
              >
                <option value="auto">как настроено</option>
                <option value="on">включены</option>
                <option value="off">выключены</option>
              </select>
            </Field>

            <Switch
              checked={dryRun}
              onChange={setDryRun}
              label="Только показать план"
              hint="Dry-run: модель предложит правки, файл не изменится"
            />

            {fixRunning ? (
              <Btn variant="danger" className="h-10 w-full" onClick={onStop} disabled={job?.status === 'stopping'}>
                {job?.status === 'stopping' ? <Spinner /> : <IconStopCircle className="h-4 w-4" />}
                {job?.status === 'stopping' ? 'Останавливаю…' : 'Остановить правку'}
              </Btn>
            ) : (
              <Btn
                variant="primary"
                className="h-10 w-full"
                onClick={startFix}
                disabled={!selected.size || running || busy || !online}
              >
                <IconWand className="h-4 w-4" />
                {dryRun ? 'Пробная правка' : `Исправить ${selected.size || ''}`.trim()}
              </Btn>
            )}

            <p className="text-[10.5px] leading-relaxed text-slate-600">
              Правка не переводит книгу заново: модель получает только выбранные блоки, после чего аудит
              перезапускается автоматически.
            </p>

            {!running && (
              <Btn size="sm" variant="ghost" className="w-full" onClick={onAudit} disabled={busy}>
                <IconRefresh className="h-3.5 w-3.5" /> Перезапустить аудит
              </Btn>
            )}
          </div>
        </Card>

        {report && (
          <Card title="Структура и объём" subtitle="Сверка исходника с переводом">
            <div className="space-y-2.5">
              <Compare label="Глав" a={report.source_chapters} b={report.output_chapters} />
              <Compare label="Блоков" a={report.source_blocks} b={report.output_blocks} />
              <div>
                <div className="mb-1 flex items-center justify-between text-[11px]">
                  <span className="text-slate-600">Проверено блоков</span>
                  <span className="tabular-nums text-slate-400">
                    {report.checked_blocks.toLocaleString('ru-RU')} / {report.source_blocks.toLocaleString('ru-RU')}
                  </span>
                </div>
                <Bar value={report.checked_blocks} max={report.source_blocks || 1} />
              </div>
            </div>
          </Card>
        )}

        <JobLog
          job={job}
          title={job?.kind === 'fix' ? 'Журнал правки' : 'Журнал аудита'}
          height="h-[260px]"
          empty="Запустите аудит или правку — здесь появятся замечания и ход работы."
        />
      </div>
    </div>
  )
}

function FindingRow({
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
  onToggle: () => void
  fixedBefore?: boolean
  unchanged?: boolean
  busy: boolean
  onReport: (key: string) => void
}) {
  const first = group.findings[0]
  const error = group.severity === 'error'
  return (
    <div className="group relative">
      <label
      className={cx(
        'flex cursor-pointer gap-3 border-b border-white/[0.035] px-4 py-3 transition last:border-0',
        checked ? 'bg-violet-500/[0.06]' : 'hover:bg-white/[0.02]',
      )}
    >
      <span className="mt-0.5">
        <input type="checkbox" checked={checked} onChange={onToggle} className="peer sr-only" />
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
            гл. {group.chapter + 1}
            {group.block >= 0 ? ` · абзац ${group.block + 1}` : ''}
          </span>
          <Pill tone={error ? 'red' : 'amber'} dot={false}>
            {error ? 'ошибка' : 'предупреждение'}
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
              {unchanged ? 'модель вернула тот же текст' : 'осталось после правки'}
            </span>
          )}
          {group.findings.length > 1 && (
            <span className="text-[10px] text-slate-600">{group.findings.length} замечания</span>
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
                <div className="mb-0.5 text-[9px] uppercase tracking-[0.12em] text-slate-600">источник</div>
                <p className="line-clamp-2 rounded-lg border border-white/[0.05] bg-ink-950/50 px-2.5 py-1.5 text-[10.5px] leading-snug text-slate-500">
                  {first.source}
                </p>
              </div>
            )}
            {first.target && (
              <div>
                <div className="mb-0.5 text-[9px] uppercase tracking-[0.12em] text-amber-200/40">перевод</div>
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
        title="Заполнить шаблон «Качество перевода» этим замечанием"
        className="absolute right-3 top-2.5 hidden items-center gap-1 rounded-lg border border-white/10 bg-ink-850/95 px-2 py-1 text-[10.5px] text-slate-400 transition hover:text-rose-200 disabled:opacity-50 group-hover:flex"
      >
        <IconAlertCircle className="h-3.5 w-3.5" />в issue
      </button>
    </div>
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
