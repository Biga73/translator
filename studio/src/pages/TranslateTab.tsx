import { BookDetail, Job, LlamaState, ModelInfo, serverState } from '../api'
import { JobLog } from '../components/JobLog'
import { IconBrain, IconClock, IconGauge, IconLayers, IconList, IconPlay, IconSparkles, IconStop, IconZap } from '../icons'
import { IconStopCircle } from '../components/icons-extra'
import {
  Bar,
  Banner,
  Btn,
  Card,
  Field,
  Pill,
  Ring,
  Spinner,
  Stat,
  Switch,
  cx,
  formatBytes,
  formatEta,
  inputCls,
  pct,
} from '../ui'
import { useNumberFormatter, useT } from '../i18n'

export type RunOptions = {
  model: string
  chapters: number | null
  think: boolean
  sourceLang: string
  targetLang: string
  autoAudit: boolean
  autoFix: boolean
  buildMemory: boolean
}

export default function TranslateTab({
  detail,
  job,
  models,
  languages,
  llama,
  options,
  onOptions,
  onStart,
  onStop,
  busy,
  onMemory,
}: {
  detail: BookDetail
  job: Job | null
  models: ModelInfo[]
  languages: { code: string; name: string }[]
  llama: LlamaState
  options: RunOptions
  onOptions: (options: RunOptions) => void
  onStart: (enqueue?: boolean) => void
  onStop: () => void
  busy: boolean
  onMemory: () => void
}) {
  const t = useT('translate')
  const tc = useT('common')
  const formatNumber = useNumberFormatter()
  const running = !!job && ['queued', 'running', 'stopping'].includes(job.status)
  const stats = job?.result?.stats
  const runStats = stats ?? detail.book.run?.stats
  const progress = job?.progress ?? {}
  const overallDone = detail.totals.translated
  const overallTotal = detail.totals.blocks
  const coverage = pct(overallDone, overallTotal)
  const ratio = coverage / 100
  const runTotal = progress.total ?? stats?.segments
  const runDone = progress.done
  const base = progress.done !== undefined ? progress.base ?? 0 : overallDone
  const translatedNow = Math.max((runDone ?? 0) - base, 0)
  const lastTranslated = stats?.translated ?? detail.book.run?.stats?.translated ?? 0
  const cached = stats?.cached ?? (running ? base : overallDone)
  const limited = !!runTotal && runTotal < overallTotal
  const complete = !!detail.book.output && coverage >= 100
  const selectedModel = models.find((model) => model.name === options.model)
  // профиль есть в реестре, но GGUF не на месте, — модель нечем переводить
  const ggufMissing = !!selectedModel && !selectedModel.present
  const profileMissing = !selectedModel
  const canRun = llama.binary_found && !!selectedModel?.present
  const needsMemory = !detail.book.memory && !detail.output.path
  const memoryStage = needsMemory && options.buildMemory
  const memoryBroken = !!detail.book.memory?.source_changed

  return (
    <>
      <div className="grid gap-4 xl:grid-cols-[340px_1fr]">
      <div className="space-y-4">
        <Card title={t('runParams')} subtitle={running ? t('jobAlreadyRunning') : t('editableBeforeRun')}>
          <div className="space-y-3">
            <Field
              label={tc('model')}
              hint={
                profileMissing
                  ? t('modelMissingHint')
                  : ggufMissing
                    ? t('ggufMissingHint')
                    : undefined
              }
            >
              <select
                value={options.model}
                onChange={(event) => onOptions({ ...options, model: event.target.value })}
                disabled={running}
                className={inputCls}
              >
                {!models.some((model) => model.name === options.model) && (
                  <option value={options.model}>{t('modelNotFound', { name: options.model })}</option>
                )}
                {models.map((model) => (
                  <option key={model.name} value={model.name}>
                    {model.name} · {model.present ? formatBytes(model.size) : t('noGguf')}
                  </option>
                ))}
              </select>
            </Field>

            <Field
              label={t('languagesLabel')}
              hint={options.sourceLang === options.targetLang ? t('langsSameHint') : t('langsPairHint')}
            >
              <div className="flex items-center gap-2">
                <select
                  value={options.sourceLang}
                  onChange={(event) => onOptions({ ...options, sourceLang: event.target.value })}
                  disabled={running}
                  className={cx(inputCls, 'min-w-0 flex-1')}
                  aria-label={t('sourceLangAria')}
                >
                  {languages.map((lang) => (
                    <option key={lang.code} value={lang.code}>
                      {lang.name}
                    </option>
                  ))}
                </select>
                <span className="shrink-0 text-slate-500">→</span>
                <select
                  value={options.targetLang}
                  onChange={(event) => onOptions({ ...options, targetLang: event.target.value })}
                  disabled={running}
                  className={cx(inputCls, 'min-w-0 flex-1')}
                  aria-label={t('targetLangAria')}
                >
                  {languages.map((lang) => (
                    <option key={lang.code} value={lang.code}>
                      {lang.name}
                    </option>
                  ))}
                </select>
              </div>
            </Field>

            <Field label={t('chaptersLimitLabel')} hint={t('chaptersLimitHint')}>
              <div className="relative">
                <input
                  type="number"
                  min={1}
                  value={options.chapters ?? ''}
                  onChange={(event) =>
                    onOptions({
                      ...options,
                      chapters: event.target.value ? Number(event.target.value) : null,
                    })
                  }
                  disabled={running}
                  placeholder={t('allChaptersPlaceholder', { n: detail.totals.chapters })}
                  className={cx(inputCls, 'pr-14')}
                />
                <span className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 text-[10px] uppercase tracking-wider text-slate-600">
                  {t('chaptersUnit')}
                </span>
              </div>
            </Field>

            <Switch
              checked={options.buildMemory}
              onChange={(buildMemory) => onOptions({ ...options, buildMemory })}
              disabled={running}
              label={t('buildMemoryLabel')}
              hint={
                memoryBroken
                  ? t('memoryStaleHint')
                  : needsMemory
                    ? t('memoryFirstStageHint')
                    : t('memoryReadyHint')
              }
            />
            {needsMemory && options.buildMemory && (
              <p className="flex items-start gap-1.5 text-[10.5px] leading-relaxed text-violet-300/70">
                <IconBrain className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span>{t('memoryStageNote')}</span>
              </p>
            )}
            <Switch
              checked={options.think}
              onChange={(think) => onOptions({ ...options, think })}
              disabled={running}
              label={t('thinkLabel')}
              hint={t('thinkHint')}
            />
            <Switch
              checked={options.autoAudit}
              onChange={(autoAudit) => onOptions({ ...options, autoAudit })}
              disabled={running}
              label={t('autoAuditLabel')}
              hint={t('autoAuditHint')}
            />
            {options.autoAudit && (
              <Switch
                checked={options.autoFix}
                onChange={(autoFix) => onOptions({ ...options, autoFix })}
                disabled={running}
                label={t('autoFixLabel')}
                hint={t('autoFixHint')}
              />
            )}
            {!llama.binary_found && (
              <Banner kind="err">
                {t('binMissingBefore')} <span className="font-mono">{llama.binary}</span> {t('binMissingAfter')}
              </Banner>
            )}
            {llama.binary_found && ggufMissing && (
              <Banner kind="err">
                {t('ggufMissingBefore')}{' '}
                <span className="font-mono">{selectedModel?.file || options.model}</span>{' '}
                {t('ggufMissingAfter')}
              </Banner>
            )}
            {llama.binary_found && !canRun && !ggufMissing && (
              <Banner kind="err">{t('profileMissingBanner')}</Banner>
            )}
            {canRun && serverState(llama) !== 'ready' && (
              <Banner kind="info">
                {serverState(llama) === 'loading' ? t('serverLoadingNote') : t('serverIdleNote')}
              </Banner>
            )}

            {running ? (
              <Btn variant="danger" className="h-10 w-full" onClick={onStop} disabled={job?.status === 'stopping'}>
                {job?.status === 'stopping' ? <Spinner /> : <IconStopCircle className="h-4 w-4" />}
                {job?.status === 'stopping' ? t('stoppingNow') : t('stopAfterChunk')}
              </Btn>
            ) : (
              <Btn
                variant="primary"
                className="h-10 w-full"
                onClick={() => onStart(busy)}
                disabled={!canRun || options.sourceLang === options.targetLang}
                title={busy ? t('enqueueTitle') : undefined}
              >
                {busy ? <IconList className="h-4 w-4" /> : <IconPlay className="h-4 w-4" />}
                {busy
                  ? t('enqueueButton')
                  : detail.book.output
                    ? t('restartButton')
                    : detail.totals.translated > 0
                      ? t('continueButton')
                      : memoryStage
                        ? t('memoryPlusTranslate')
                        : t('startButton')}
              </Btn>
            )}
            {detail.book.memory && (
              <button
                onClick={onMemory}
                className="text-[10.5px] text-slate-600 underline decoration-dotted underline-offset-4 transition hover:text-violet-300"
              >
                {t('checkMemoryLink')}
              </button>
            )}
            <p className="text-[10.5px] leading-relaxed text-slate-600">{t('runFootnote')}</p>
          </div>
        </Card>

        <Card title={t('bookContents')}>
          <div className="grid grid-cols-2 gap-2">
            <Stat label={t('statChapters')} value={detail.totals.chapters} />
            <Stat label={t('statBlocks')} value={formatNumber(detail.totals.blocks)} />
            <Stat
              label={t('statTm')}
              value={formatNumber(cached)}
              hint={t('tmReadyHint')}
            />
            <Stat label={t('statCoverage')} value={`${coverage}%`} tone={coverage === 100 ? 'text-emerald-300' : 'text-slate-100'} />
          </div>
          <div className="mt-3 space-y-2 border-t border-white/[0.05] pt-3 text-[11px]">
            <Row label={t('rowFile')} value={formatBytes(detail.book.size)} />
            <Row label={t('rowTranslation')} value={detail.output.path ? formatBytes(detail.output.size) : t('noneYet')} />
            {detail.book.memory && (
              <Row
                label={tc('memory')}
                value={t('memoryCounts', {
                  names: detail.book.memory.characters,
                  terms: detail.book.memory.terms,
                })}
              />
            )}
          </div>
        </Card>
      </div>

      <div className="space-y-4">
        <Card className="relative overflow-hidden">
          <div className="pointer-events-none absolute -right-16 -top-24 h-64 w-64 rounded-full bg-violet-600/10 blur-3xl" />
          <div className="flex flex-col items-center gap-6 py-2 md:flex-row md:items-center md:py-3">
            <Ring value={ratio} tone={ratio >= 1 ? 'green' : 'violet'} size={156}>
              <span className="text-[30px] font-semibold leading-none tabular-nums text-white">{Math.round(ratio * 100)}%</span>
              <span className="mt-1 text-[10px] uppercase tracking-[0.14em] text-slate-500">
                {complete ? tc('done') : running ? t('ringInMemory') : t('ringCoverage')}
              </span>
            </Ring>

            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-center gap-2">
                {running ? (
                  job?.status === 'queued' ? (
                    <Pill tone="gray" pulse>
                      {t('pillWaitingQueue')}
                    </Pill>
                  ) : (
                    <Pill tone="violet" pulse>
                      {job?.status === 'stopping'
                        ? tc('stopping')
                        : progress.stage === 'memory'
                          ? t('pillMemoryStage')
                          : t('pillModelWorking')}
                    </Pill>
                  )
                ) : job?.status === 'done' && job.kind === 'translate' ? (
                  <Pill tone="green">{t('pillRunDone')}</Pill>
                ) : job?.status === 'cancelled' && job.kind === 'translate' ? (
                  <Pill tone="amber">{tc('cancelled')}</Pill>
                ) : detail.book.output ? (
                  complete ? (
                    <Pill tone="green">{t('pillTranslationReady')}</Pill>
                  ) : (
                    <Pill tone="blue">{t('pillTranslationPartial')}</Pill>
                  )
                ) : (
                  <Pill tone="gray">{t('pillAwaitingStart')}</Pill>
                )}
                {job?.progress?.chunks ? (
                  <span className="font-mono text-[11px] text-slate-500">
                    {t('chunkProgress', { i: job.progress.chunk ?? 0, total: job.progress.chunks ?? 0 })}
                  </span>
                ) : null}
                {running && (
                  <span className="ml-auto inline-flex items-center gap-1.5 text-xs text-violet-200">
                    <IconClock className="h-3.5 w-3.5" />
                    {t('etaLeft', { eta: formatEta(progress.eta) })}
                  </span>
                )}
              </div>

              <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-4">
                <Stat
                  label={limited ? t('statBlocksInRun') : t('statBlocks')}
                  value={formatNumber(running && runDone !== undefined ? runDone : overallDone)}
                  hint={`${tc('of')} ${formatNumber(limited ? runTotal! : overallTotal)}`}
                />
                <Stat
                  label={t('statTranslated')}
                  value={formatNumber(running ? translatedNow : lastTranslated)}
                  hint={running ? t('thisRunHint') : t('lastRunHint')}
                  tone="text-violet-200"
                  icon={<IconZap className="h-3.5 w-3.5" />}
                />
                <Stat
                  label={t('statFromMemory')}
                  value={formatNumber(cached)}
                  hint={t('noModelCallsHint')}
                  icon={<IconLayers className="h-3.5 w-3.5" />}
                />
                <Stat
                  label={tc('speed')}
                  value={
                    runStats?.seconds
                      ? `${((runStats.eval_tokens ?? 0) / Math.max(runStats.seconds, 0.01)).toFixed(1)}`
                      : '—'
                  }
                  hint={runStats?.seconds ? t('tokensPerSec') : t('speedAfterRun')}
                  icon={<IconGauge className="h-3.5 w-3.5" />}
                />
              </div>

              <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-[10.5px] text-slate-600">
                <span>{t('fallbacksLine', { n: stats?.fallbacks ?? 0 })}</span>
                <span>{t('errorsLine', { n: stats?.failed ?? 0 })}</span>
                {stats?.seconds ? <span>{t('modelTimeLine', { n: Math.round(stats.seconds) })}</span> : null}
                {job?.status === 'done' && job.result?.audit ? (
                  <span className={job.result.audit.errors ? 'text-rose-300' : 'text-emerald-300'}>
                    {t('auditLine', { errors: job.result.audit.errors, warnings: job.result.audit.warnings })}
                  </span>
                ) : null}
              </div>
            </div>
          </div>
        </Card>

        <div className="grid gap-4 2xl:grid-cols-[1fr_1fr]">
          <Card
            title={tc('chapters')}
            subtitle={t('chaptersSubtitle', {
              chapters: detail.totals.chapters,
              blocks: formatNumber(detail.totals.blocks),
            })}
            pad={false}
          >
            <div className="max-h-[330px] overflow-y-auto">
              {detail.chapters.map((chapter) => {
                const value = pct(chapter.translated, chapter.blocks)
                return (
                  <div
                    key={chapter.index}
                    className="flex items-center gap-3 border-b border-white/[0.035] px-4 py-2 last:border-0"
                  >
                    <span className="w-6 shrink-0 text-right font-mono text-[10px] text-slate-600">
                      {String(chapter.index + 1).padStart(2, '0')}
                    </span>
                    <span className="min-w-0 flex-1 truncate text-xs text-slate-300">{chapter.title}</span>
                    <div className="w-20 shrink-0">
                      <Bar value={chapter.translated} max={chapter.blocks} tone={value === 100 ? 'green' : 'violet'} />
                    </div>
                    <span className="w-16 shrink-0 text-right font-mono text-[10px] tabular-nums text-slate-500">
                      {chapter.translated}/{chapter.blocks}
                    </span>
                  </div>
                )
              })}
            </div>
          </Card>

          <JobLog
            job={job}
            height="h-[330px]"
            empty={t('logEmpty')}
          />
        </div>
      </div>
      </div>
    </>
  )
}

function Row({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-baseline justify-between gap-3">
      <span className="text-slate-600">{label}</span>
      <span className="truncate text-slate-400">{value}</span>
    </div>
  )
}
