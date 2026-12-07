import { BookDetail, Job, ModelInfo } from '../api'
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
  plural,
} from '../ui'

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
  online,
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
  online: boolean
  options: RunOptions
  onOptions: (options: RunOptions) => void
  onStart: (enqueue?: boolean) => void
  onStop: () => void
  busy: boolean
  onMemory: () => void
}) {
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
  const modelMissing = online && models.length > 0 && !selectedModel
  const needsMemory = !detail.book.memory && !detail.output.path
  const memoryStage = needsMemory && options.buildMemory
  const memoryBroken = !!detail.book.memory?.source_changed

  return (
    <>
      <div className="grid gap-4 xl:grid-cols-[340px_1fr]">
      <div className="space-y-4">
        <Card title="Параметры прогона" subtitle={running ? 'Задача уже выполняется' : 'Можно менять перед запуском'}>
          <div className="space-y-3">
            <Field label="Модель" hint={modelMissing ? 'Этой модели нет в Ollama — скачайте её заранее' : undefined}>
              <select
                value={options.model}
                onChange={(event) => onOptions({ ...options, model: event.target.value })}
                disabled={running}
                className={inputCls}
              >
                {!models.some((model) => model.name === options.model) && (
                  <option value={options.model}>{options.model} (не найдена)</option>
                )}
                {models.map((model) => (
                  <option key={model.name} value={model.name}>
                    {model.name} · {formatBytes(model.size)}
                  </option>
                ))}
              </select>
            </Field>

            <Field label="Языки" hint={options.sourceLang === options.targetLang ? 'Выберите разные языки' : 'Память и глоссарий хранятся отдельно для каждой пары'}>
              <div className="flex items-center gap-2">
                <select
                  value={options.sourceLang}
                  onChange={(event) => onOptions({ ...options, sourceLang: event.target.value })}
                  disabled={running}
                  className={cx(inputCls, 'min-w-0 flex-1')}
                  aria-label="Язык источника"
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
                  aria-label="Язык перевода"
                >
                  {languages.map((lang) => (
                    <option key={lang.code} value={lang.code}>
                      {lang.name}
                    </option>
                  ))}
                </select>
              </div>
            </Field>

            <Field label="Сколько глав" hint="Пусто или 0 — вся книга">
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
                  placeholder={`все ${detail.totals.chapters}`}
                  className={cx(inputCls, 'pr-14')}
                />
                <span className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 text-[10px] uppercase tracking-wider text-slate-600">
                  глав
                </span>
              </div>
            </Field>

            <Switch
              checked={options.buildMemory}
              onChange={(buildMemory) => onOptions({ ...options, buildMemory })}
              disabled={running}
              label="Сначала собрать память книги"
              hint={
                memoryBroken
                  ? 'Исходник менялся с тех пор — память пересоберётся перед переводом'
                  : needsMemory
                    ? 'Первый этап прогона: единые имена, термины и стиль на всю книгу'
                    : 'Память уже собрана — этап просто пропустится'
              }
            />
            {needsMemory && options.buildMemory && (
              <p className="flex items-start gap-1.5 text-[10.5px] leading-relaxed text-violet-300/70">
                <IconBrain className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span>
                  Модель сначала пройдётся по книге: индекс кандидатов в глоссарий, затем батчи
                  классификации. Для большой книги это полчаса-час до первого перевода.
                </span>
              </p>
            )}
            <Switch
              checked={options.think}
              onChange={(think) => onOptions({ ...options, think })}
              disabled={running}
              label="Размышления модели"
              hint="Для gemma4:31b лучше выключить: +0.4 chrF шума, но вчетверо медленнее"
            />
            <Switch
              checked={options.autoAudit}
              onChange={(autoAudit) => onOptions({ ...options, autoAudit })}
              disabled={running}
              label="Аудит после перевода"
              hint="Проверит блоки, числа, разметку и глоссарий"
            />
            {options.autoAudit && (
              <Switch
                checked={options.autoFix}
                onChange={(autoFix) => onOptions({ ...options, autoFix })}
                disabled={running}
                label="Исправлять ошибки сразу"
                hint="Одна точечная правка по ошибкам; предупреждения останутся на ручной разбор"
              />
            )}
            {!online && (
              <Banner kind="err">
                Ollama недоступна по адресу <span className="font-mono">127.0.0.1:11434</span>. Запустите её и обновите
                страницу.
              </Banner>
            )}

            {running ? (
              <Btn variant="danger" className="h-10 w-full" onClick={onStop} disabled={job?.status === 'stopping'}>
                {job?.status === 'stopping' ? <Spinner /> : <IconStopCircle className="h-4 w-4" />}
                {job?.status === 'stopping' ? 'Останавливаю…' : 'Остановить после чанка'}
              </Btn>
            ) : (
              <Btn
                variant="primary"
                className="h-10 w-full"
                onClick={() => onStart(busy)}
                disabled={!online || modelMissing || options.sourceLang === options.targetLang}
                title={busy ? 'Перевод начнётся автоматически, когда модель освободится' : undefined}
              >
                {busy ? <IconList className="h-4 w-4" /> : <IconPlay className="h-4 w-4" />}
                {busy
                  ? 'Поставить в очередь'
                  : detail.book.output
                    ? 'Перевести заново'
                    : detail.totals.translated > 0
                      ? 'Продолжить перевод'
                      : memoryStage
                        ? 'Память книги + перевод'
                        : 'Запустить перевод'}
              </Btn>
            )}
            {detail.book.memory && (
              <button
                onClick={onMemory}
                className="text-[10.5px] text-slate-600 underline decoration-dotted underline-offset-4 transition hover:text-violet-300"
              >
                Проверить память книги перед прогоном
              </button>
            )}
            <p className="text-[10.5px] leading-relaxed text-slate-600">
              Повторный запуск не тратит модель на блоках, которые уже есть в памяти переводов. Остановка мягкая:
              текущий чанк дописывается, TM сохраняется. Несколько книг можно отправить одной очередью на ночь.
            </p>
          </div>
        </Card>

        <Card title="Что в книге">
          <div className="grid grid-cols-2 gap-2">
            <Stat label="глав" value={detail.totals.chapters} />
            <Stat label="блоков" value={detail.totals.blocks.toLocaleString('ru-RU')} />
            <Stat label="в TM" value={cached.toLocaleString('ru-RU')} hint="готово к переиспользованию" />
            <Stat label="покрытие" value={`${coverage}%`} tone={coverage === 100 ? 'text-emerald-300' : 'text-slate-100'} />
          </div>
          <div className="mt-3 space-y-2 border-t border-white/[0.05] pt-3 text-[11px]">
            <Row label="Файл" value={formatBytes(detail.book.size)} />
            <Row label="Перевод" value={detail.output.path ? formatBytes(detail.output.size) : 'ещё нет'} />
            {detail.book.memory && (
              <Row
                label="Память книги"
                value={`${detail.book.memory.characters} ${plural(detail.book.memory.characters, ['имя', 'имени', 'имён'])} · ${detail.book.memory.terms} ${plural(detail.book.memory.terms, ['термин', 'термина', 'терминов'])}`}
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
                {complete ? 'готово' : running ? 'в памяти' : 'покрытие TM'}
              </span>
            </Ring>

            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-center gap-2">
                {running ? (
                  job?.status === 'queued' ? (
                    <Pill tone="gray" pulse>
                      ждёт очереди
                    </Pill>
                  ) : (
                    <Pill tone="violet" pulse>
                      {job?.status === 'stopping'
                        ? 'останавливается'
                        : progress.stage === 'memory'
                          ? 'память книги'
                          : 'модель работает'}
                    </Pill>
                  )
                ) : job?.status === 'done' && job.kind === 'translate' ? (
                  <Pill tone="green">прогон завершён</Pill>
                ) : job?.status === 'cancelled' && job.kind === 'translate' ? (
                  <Pill tone="amber">остановлено</Pill>
                ) : detail.book.output ? (
                  complete ? (
                    <Pill tone="green">перевод готов</Pill>
                  ) : (
                    <Pill tone="blue">перевод частичный</Pill>
                  )
                ) : (
                  <Pill tone="gray">ожидание запуска</Pill>
                )}
                {job?.progress?.chunks ? (
                  <span className="font-mono text-[11px] text-slate-500">
                    чанк {job.progress.chunk}/{job.progress.chunks}
                  </span>
                ) : null}
                {running && (
                  <span className="ml-auto inline-flex items-center gap-1.5 text-xs text-violet-200">
                    <IconClock className="h-3.5 w-3.5" />
                    осталось ≈ {formatEta(progress.eta)}
                  </span>
                )}
              </div>

              <div className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-4">
                <Stat
                  label={limited ? 'блоков в прогоне' : 'блоков'}
                  value={(running && runDone !== undefined ? runDone : overallDone).toLocaleString('ru-RU')}
                  hint={`из ${(limited ? runTotal! : overallTotal).toLocaleString('ru-RU')}`}
                />
                <Stat
                  label="переведено"
                  value={(running ? translatedNow : lastTranslated).toLocaleString('ru-RU')}
                  hint={running ? 'в этом прогоне' : 'в последнем прогоне'}
                  tone="text-violet-200"
                  icon={<IconZap className="h-3.5 w-3.5" />}
                />
                <Stat
                  label="из памяти"
                  value={cached.toLocaleString('ru-RU')}
                  hint="без запросов к модели"
                  icon={<IconLayers className="h-3.5 w-3.5" />}
                />
                <Stat
                  label="скорость"
                  value={
                    runStats?.seconds
                      ? `${((runStats.eval_tokens ?? 0) / Math.max(runStats.seconds, 0.01)).toFixed(1)}`
                      : '—'
                  }
                  hint={runStats?.seconds ? 'токенов/с' : 'появится после прогона'}
                  icon={<IconGauge className="h-3.5 w-3.5" />}
                />
              </div>

              <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 text-[10.5px] text-slate-600">
                <span>fallback: {stats?.fallbacks ?? 0}</span>
                <span>ошибок: {stats?.failed ?? 0}</span>
                {stats?.seconds ? <span>время модели: {Math.round(stats.seconds)} с</span> : null}
                {job?.status === 'done' && job.result?.audit ? (
                  <span className={job.result.audit.errors ? 'text-rose-300' : 'text-emerald-300'}>
                    аудит: {job.result.audit.errors}{' '}
                    {plural(job.result.audit.errors, ['ошибка', 'ошибки', 'ошибок'])},{' '}
                    {job.result.audit.warnings}{' '}
                    {plural(job.result.audit.warnings, ['предупреждение', 'предупреждения', 'предупреждений'])}
                  </span>
                ) : null}
              </div>
            </div>
          </div>
        </Card>

        <div className="grid gap-4 2xl:grid-cols-[1fr_1fr]">
          <Card
            title="Главы"
            subtitle={`${detail.totals.chapters} глав · ${detail.totals.blocks.toLocaleString('ru-RU')} блоков`}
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
            empty="Запустите перевод — здесь появятся чанки, fallback-и и ошибки модели."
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
