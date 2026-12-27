import { useMemo, useState } from 'react'
import { Bootstrap, errText, ModelInfo, serverState } from '../api'
import {
  IconActivity,
  IconAlertCircle,
  IconCheckCircle,
  IconCopy,
  IconCpu,
  IconDatabase,
  IconFolder,
  IconGlobe,
  IconRefresh,
  IconServer,
  IconSettings,
  IconSparkles,
} from '../icons'
import { Bar, Banner, Btn, Card, Pill, Spinner, cx, formatBytes, formatDate, formatDuration } from '../ui'
import { useNumberFormatter, useT } from '../i18n'

type Notify = (kind: 'ok' | 'err' | 'info' | 'warn', text: string) => void

// путь приходит из конфига — из него показываем только имя файла
const fileName = (path: string) => path.split(/[\\/]/).filter(Boolean).pop() || path

export default function ModelsPage({
  bootstrap,
  notify,
  onRefresh,
  refreshing,
}: {
  bootstrap: Bootstrap
  notify: Notify
  onRefresh: () => void
  refreshing: boolean
}) {
  const { config, llama, paths } = bootstrap
  const t = useT('models')
  const tc = useT('common')
  const formatNumber = useNumberFormatter()
  const [copied, setCopied] = useState<string | null>(null)
  const state = serverState(llama)
  const largest = useMemo(
    () => Math.max(1, ...llama.models.map((model) => (model.present ? model.size : 0))),
    [llama.models],
  )

  const copy = async (value: string, label: string) => {
    try {
      await navigator.clipboard.writeText(value)
      setCopied(label)
      setTimeout(() => setCopied(null), 1500)
    } catch (err) {
      notify('err', errText(err))
    }
  }

  return (
    <div className="mx-auto max-w-[1180px] space-y-5 animate-fadeIn">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-white">{t('pageTitle')}</h1>
          <p className="mt-1 max-w-[70ch] text-[13px] text-slate-500">{t('pageLead')}</p>
        </div>
        <Btn onClick={onRefresh} disabled={refreshing} className="h-10">
          {refreshing ? <Spinner /> : <IconRefresh className="h-4 w-4" />}
          {tc('refresh')}
        </Btn>
      </header>

      <Card
        title="llama-server"
        subtitle={
          state === 'ready' ? t('serverResponding') : state === 'loading' ? t('serverLoading') : t('serverIdle')
        }
        right={
          <Pill
            tone={state === 'ready' ? 'green' : state === 'loading' ? 'amber' : 'gray'}
            pulse={state === 'loading'}
          >
            {state}
          </Pill>
        }
      >
        <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-white/10 bg-gradient-to-br from-violet-500/20 to-sky-500/15 text-violet-200">
              <IconServer className="h-5 w-5" />
            </div>
            <div>
              <div className="font-mono text-[12.5px] text-slate-200">{llama.llama_url}</div>
              <div className="text-[10.5px] text-slate-600">
                {state === 'ready'
                  ? t('loadedModel', { alias: llama.alias || tc('unknown') })
                  : state === 'loading'
                    ? t('loadingModel')
                    : t('profilesCount', { n: llama.models.length })}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2 text-[11px] text-slate-500">
            <IconActivity
              className={cx(
                'h-3.5 w-3.5',
                state === 'ready' ? 'text-emerald-300' : state === 'loading' ? 'text-amber-300' : 'text-slate-500',
              )}
            />
            {state === 'ready' ? t('pingOk') : state === 'loading' ? t('activityLoading') : t('serverIdleNote')}
          </div>

          <div className="ml-auto flex items-center gap-2 text-[10.5px] text-slate-600">
            <IconGlobe className="h-3.5 w-3.5" />
            {t('loopbackOnly')}
          </div>
        </div>

        {state === 'ready' && (
          <div className="mt-3 flex flex-wrap items-center gap-2">
            {llama.quantization && (
              <Pill tone="gray" dot={false}>
                {t('quantLabel')}: {llama.quantization}
              </Pill>
            )}
            {llama.slots != null && (
              <Pill tone="gray" dot={false}>
                {t('slotsLabel')}: {llama.slots}
              </Pill>
            )}
            {llama.uptime != null && (
              <Pill tone="gray" dot={false}>
                {t('uptimeLabel')}: {formatDuration(llama.uptime)}
              </Pill>
            )}
          </div>
        )}

        {llama.error && (
          <div className="mt-3">
            <Banner kind="err">{llama.error}</Banner>
          </div>
        )}
        {llama.running && !llama.owned && (
          <div className="mt-3">
            <Banner kind={llama.adoptable || llama.loading ? 'info' : 'warn'}>
              {llama.adoptable
                ? t('foreignAdoptable', { port: llama.llama_port, alias: llama.alias ?? '' })
                : llama.loading
                  ? t('foreignLoading', { port: llama.llama_port })
                  : t('foreignServer', { port: llama.llama_port })}
            </Banner>
          </div>
        )}
      </Card>

      <section>
        <div className="mb-3 flex items-center gap-3">
          <h2 className="text-[13px] font-semibold text-slate-300">{t('localModels')}</h2>
          <div className="h-px flex-1 bg-white/[0.07]" />
          <span className="text-[10.5px] text-slate-600">{t('registryHint')}</span>
        </div>

        {llama.models.length === 0 ? (
          <Card>
            <div className="flex items-center gap-3 py-6 text-sm text-slate-500">
              <IconAlertCircle className="h-5 w-5 text-amber-300/80" />
              {t('noProfiles')}
            </div>
          </Card>
        ) : (
          <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
            {llama.models.map((model) => (
              <ModelCard
                key={model.name}
                model={model}
                largest={largest}
                translate={model.name === config.model}
                glossary={model.name === config.glossary_model}
              />
            ))}
          </div>
        )}

        {!llama.ready && <p className="mt-3 text-[10.5px] text-slate-600">{t('serverIdleBanner')}</p>}
      </section>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card title={t('translateParams')} subtitle="configs/default.yaml">
          <div className="space-y-2">
            <Setting label={t('translateModel')} value={config.model} mono />
            <Setting label={t('glossaryModel')} value={config.glossary_model} mono />
            <Setting label={t('languagesLabel')} value={`${config.source_lang} → ${config.target_lang}`} />
            <Setting label={t('contextLabel')} value={t('tokensCount', { n: formatNumber(config.num_ctx) })} />
            <Setting label={t('parallelLabel')} value={String(config.parallel)} />
            <Setting label={t('temperatureLabel')} value={config.temperature.toFixed(2)} />
            <Setting label={t('chunkCharsLabel')} value={formatNumber(config.max_chars)} />
            <Setting label={t('chunkBlocksLabel')} value={String(config.max_blocks)} />
          </div>
          <div className="mt-3 flex items-center gap-2 border-t border-white/[0.05] pt-3 text-[10.5px] text-slate-600">
            <IconSettings className="h-3.5 w-3.5" />
            {t('configNote')}
          </div>
        </Card>

        <Card title={t('filesAndData')} subtitle={t('tmRecords', { n: formatNumber(bootstrap.tm_records) })}>
          <div className="space-y-1.5">
            <PathRow icon={<IconServer className="h-3.5 w-3.5" />} label={t('pathBinary')} value={llama.binary} onCopy={copy} copied={copied} bad={!llama.binary_found} />
            <PathRow icon={<IconFolder className="h-3.5 w-3.5" />} label={t('pathProject')} value={paths.project} onCopy={copy} copied={copied} />
            <PathRow icon={<IconFolder className="h-3.5 w-3.5" />} label={t('pathInput')} value={paths.input} onCopy={copy} copied={copied} />
            <PathRow icon={<IconSparkles className="h-3.5 w-3.5" />} label={t('pathOutput')} value={paths.output} onCopy={copy} copied={copied} />
            <PathRow icon={<IconDatabase className="h-3.5 w-3.5" />} label={t('pathAudit')} value={paths.audit} onCopy={copy} copied={copied} />
            <PathRow icon={<IconActivity className="h-3.5 w-3.5" />} label={t('pathLogs')} value={paths.reports} onCopy={copy} copied={copied} />
          </div>
        </Card>
      </div>

      <Card>
        <div className="flex flex-wrap items-center gap-x-6 gap-y-2 text-[11px] text-slate-500">
          <span className="inline-flex items-center gap-1.5">
            <IconCheckCircle className="h-3.5 w-3.5 text-emerald-300" /> {t('oneHeavyRun')}
          </span>
          <span className="inline-flex items-center gap-1.5">
            <IconServer className="h-3.5 w-3.5 text-emerald-300" /> {t('serverLifecycle')}
          </span>
          <span className="inline-flex items-center gap-1.5">
            <IconCpu className="h-3.5 w-3.5 text-violet-300" /> {t('gpuVram')}
          </span>
          <span className="inline-flex items-center gap-1.5">
            <IconDatabase className="h-3.5 w-3.5 text-sky-300" /> {t('tmPersists')}
          </span>
        </div>
      </Card>
    </div>
  )
}

function ModelCard({
  model,
  largest,
  translate,
  glossary,
}: {
  model: ModelInfo
  largest: number
  translate: boolean
  glossary: boolean
}) {
  const t = useT('models')
  const formatNumber = useNumberFormatter()
  return (
    <div
      className={cx(
        'rounded-2xl border bg-ink-800/70 p-4 shadow-card transition',
        model.loaded
          ? 'border-violet-400/30'
          : model.present
            ? 'border-white/[0.06] hover:border-violet-400/20'
            : 'border-rose-400/20',
      )}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="truncate font-mono text-[12.5px] font-medium text-slate-100">{model.name}</div>
          <div className="mt-0.5 truncate text-[10px] text-slate-600">
            {t('quantLabel')}: {model.quantization || '—'} · {t('ctxLabel')} {formatNumber(model.ctx)} ·{' '}
            {t('slotsLabel')} {model.parallel}
          </div>
        </div>
        <div className="flex shrink-0 flex-col items-end gap-1">
          {model.loaded && <Pill tone="blue">{t('pillLoaded')}</Pill>}
          {translate && <Pill tone="violet">{t('pillTranslate')}</Pill>}
          {glossary && <Pill tone="teal">{t('pillGlossary')}</Pill>}
        </div>
      </div>

      <div className="mt-3">
        <div className="mb-1 flex items-center justify-between text-[10px] text-slate-600">
          <span>{t('sizeLabel')}</span>
          <span className={cx('tabular-nums', model.present ? 'text-slate-400' : 'text-rose-300/80')}>
            {model.present ? formatBytes(model.size) : t('ggufAbsent')}
          </span>
        </div>
        <Bar
          value={model.present ? model.size : 0}
          max={largest}
          tone={model.present ? (translate ? 'violet' : 'green') : 'red'}
        />
      </div>

      <div className="mt-2 truncate font-mono text-[10px] text-slate-500" title={model.file || undefined}>
        {model.file ? fileName(model.file) : t('noFileInProfile')}
      </div>

      <div className="mt-2 flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[10px] text-slate-600">
        <span
          className={cx(
            'inline-flex items-center gap-1',
            model.present ? 'text-emerald-300/70' : 'text-rose-300/80',
          )}
        >
          {model.present ? <IconCheckCircle className="h-3 w-3" /> : <IconAlertCircle className="h-3 w-3" />}
          {model.present ? t('ggufPresent') : t('ggufAbsent')}
        </span>
        {model.draft && <span>{t('draftOn')}</span>}
        {model.template && <span>{t('templateOn')}</span>}
        {model.think_off && <span>{t('thinkOff')}</span>}
        {model.present && model.modified_at != null && (
          <span>{t('modifiedAt', { date: formatDate(model.modified_at) })}</span>
        )}
      </div>
    </div>
  )
}

function Setting({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="flex items-baseline justify-between gap-3 border-b border-white/[0.035] py-1.5 last:border-0">
      <span className="text-[11px] text-slate-500">{label}</span>
      <span className={cx('truncate text-[11.5px] text-slate-300', mono && 'font-mono')}>{value}</span>
    </div>
  )
}

function PathRow({
  icon,
  label,
  value,
  onCopy,
  copied,
  bad,
}: {
  icon: React.ReactNode
  label: string
  value: string
  onCopy: (value: string, label: string) => void
  copied: string | null
  bad?: boolean
}) {
  const t = useT('models')
  return (
    <div className="group flex items-center gap-2.5 rounded-lg px-2 py-1.5 transition hover:bg-white/[0.025]">
      <span className={bad ? 'text-rose-300/80' : 'text-slate-600'}>{icon}</span>
      <span className="w-20 shrink-0 text-[10.5px] text-slate-500">{label}</span>
      <span
        className={cx('min-w-0 flex-1 truncate font-mono text-[10.5px]', bad ? 'text-rose-300/80' : 'text-slate-400')}
        title={bad ? `${value} — ${t('binaryAbsent')}` : value}
      >
        {value}
      </span>
      <button
        onClick={() => onCopy(value, label)}
        className="rounded-md p-1 text-slate-600 opacity-0 transition hover:bg-white/5 hover:text-slate-300 group-hover:opacity-100"
        title={t('copyPath')}
      >
        {copied === label ? <IconCheckCircle className="h-3.5 w-3.5 text-emerald-300" /> : <IconCopy className="h-3.5 w-3.5" />}
      </button>
    </div>
  )
}
