import { useMemo, useState } from 'react'
import { Bootstrap, errText, ModelInfo } from '../api'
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
import { Bar, Banner, Btn, Card, Pill, Spinner, cx, formatBytes, formatDate } from '../ui'
import { useNumberFormatter, useT } from '../i18n'

type Notify = (kind: 'ok' | 'err' | 'info' | 'warn', text: string) => void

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
  const { config, ollama, paths } = bootstrap
  const t = useT('models')
  const tc = useT('common')
  const formatNumber = useNumberFormatter()
  const [copied, setCopied] = useState<string | null>(null)
  const largest = useMemo(
    () => Math.max(1, ...ollama.models.map((model) => model.size)),
    [ollama.models],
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
          <p className="mt-1 text-[13px] text-slate-500">{t('pageLead')}</p>
        </div>
        <Btn onClick={onRefresh} disabled={refreshing} className="h-10">
          {refreshing ? <Spinner /> : <IconRefresh className="h-4 w-4" />}
          {tc('refresh')}
        </Btn>
      </header>

      <Card
        title="Ollama"
        subtitle={ollama.online ? t('serverResponding') : t('serverUnavailable')}
        right={
          <Pill tone={ollama.online ? 'green' : 'red'} pulse={!ollama.online}>
            {ollama.online ? 'online' : 'offline'}
          </Pill>
        }
      >
        <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-white/10 bg-gradient-to-br from-violet-500/20 to-sky-500/15 text-violet-200">
              <IconServer className="h-5 w-5" />
            </div>
            <div>
              <div className="font-mono text-[12.5px] text-slate-200">{config.ollama_url}</div>
              <div className="text-[10.5px] text-slate-600">
                {ollama.online ? t('modelsAvailable', { n: ollama.models.length }) : t('startOllamaServe')}
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2 text-[11px] text-slate-500">
            <IconActivity className={cx('h-3.5 w-3.5', ollama.online ? 'text-emerald-300' : 'text-rose-300')} />
            {ollama.online ? t('pingOk') : t('apiNoAnswer')}
          </div>

          <div className="ml-auto flex items-center gap-2 text-[10.5px] text-slate-600">
            <IconGlobe className="h-3.5 w-3.5" />
            {t('loopbackOnly')}
          </div>
        </div>

        {!ollama.online && ollama.error && (
          <div className="mt-3">
            <Banner kind="err">{ollama.error}</Banner>
          </div>
        )}
      </Card>

      <section>
        <div className="mb-3 flex items-center gap-3">
          <h2 className="text-[13px] font-semibold text-slate-300">{t('localModels')}</h2>
          <div className="h-px flex-1 bg-white/[0.07]" />
          <span className="text-[10.5px] text-slate-600">ollama list</span>
        </div>

        {ollama.models.length === 0 ? (
          <Card>
            <div className="flex items-center gap-3 py-6 text-sm text-slate-500">
              <IconAlertCircle className="h-5 w-5 text-amber-300/80" />
              {ollama.online ? t('noModelsPull') : t('listAppears')}
            </div>
          </Card>
        ) : (
          <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
            {ollama.models.map((model) => (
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
      </section>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card title={t('translateParams')} subtitle="configs/default.yaml">
          <div className="space-y-2">
            <Setting label={t('translateModel')} value={config.model} mono />
            <Setting label={t('glossaryModel')} value={config.glossary_model} mono />
            <Setting label={t('languagesLabel')} value={`${config.source_lang} → ${config.target_lang}`} />
            <Setting label={t('contextLabel')} value={t('tokensCount', { n: formatNumber(config.num_ctx) })} />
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
  return (
    <div className="rounded-2xl border border-white/[0.06] bg-ink-800/70 p-4 shadow-card transition hover:border-violet-400/20">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="truncate font-mono text-[12.5px] font-medium text-slate-100">{model.name}</div>
          <div className="mt-0.5 text-[10px] text-slate-600">
            {[model.family, model.parameter_size, model.quantization].filter(Boolean).join(' · ') || t('noMetadata')}
          </div>
        </div>
        <div className="flex shrink-0 flex-col items-end gap-1">
          {translate && <Pill tone="violet">{t('pillTranslate')}</Pill>}
          {glossary && <Pill tone="teal">{t('pillGlossary')}</Pill>}
        </div>
      </div>

      <div className="mt-3">
        <div className="mb-1 flex items-center justify-between text-[10px] text-slate-600">
          <span>{t('sizeLabel')}</span>
          <span className="tabular-nums text-slate-400">{formatBytes(model.size)}</span>
        </div>
        <Bar value={model.size} max={largest} tone={translate ? 'violet' : 'green'} />
      </div>

      <div className="mt-2 text-[10px] text-slate-600">{t('modifiedAt', { date: formatDate(model.modified_at) })}</div>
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
}: {
  icon: React.ReactNode
  label: string
  value: string
  onCopy: (value: string, label: string) => void
  copied: string | null
}) {
  const t = useT('models')
  return (
    <div className="group flex items-center gap-2.5 rounded-lg px-2 py-1.5 transition hover:bg-white/[0.025]">
      <span className="text-slate-600">{icon}</span>
      <span className="w-20 shrink-0 text-[10.5px] text-slate-500">{label}</span>
      <span className="min-w-0 flex-1 truncate font-mono text-[10.5px] text-slate-400" title={value}>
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
