import { useMemo, useState } from 'react'
import { api, BookDetail, Bootstrap, CharacterRow, errText, Job, LlamaState, ModelInfo, TermRow } from '../api'
import { JobLog } from '../components/JobLog'
import { IconStopCircle, IconQuote, IconUser } from '../components/icons-extra'
import { IconBrain, IconFile, IconSearch, IconSparkles, IconType } from '../icons'
import {
  Banner,
  Btn,
  Card,
  EmptyState,
  Field,
  Spinner,
  Stat,
  Switch,
  Tabs,
  formatDate,
  inputCls,
} from '../ui'
import { useT } from '../i18n'
import { pick } from '../i18n/pack'
import { memory as memoryPack } from '../i18n/memory'

type Notify = (kind: 'ok' | 'err' | 'info' | 'warn', text: string) => void
type MemoryView = 'characters' | 'terms' | 'style'

export default function MemoryTab({
  detail,
  job,
  models,
  llama,
  config,
  busy,
  onBuild,
  onStop,
  notify,
}: {
  detail: BookDetail
  job: Job | null
  models: ModelInfo[]
  llama: LlamaState
  config: Bootstrap['config']
  busy: boolean
  onBuild: (body: Parameters<typeof api.buildMemory>[1]) => void
  onStop: () => void
  notify: Notify
}) {
  const memory = detail.memory
  const t = useT('memory')
  const tc = useT('common')
  const [view, setView] = useState<MemoryView>('characters')
  const [query, setQuery] = useState('')
  const [model, setModel] = useState(config.glossary_model || config.model)
  const [fresh, setFresh] = useState(false)
  const [think, setThink] = useState(false)

  const running = !!job && ['queued', 'running', 'stopping'].includes(job.status)
  const buildRunning = running && job?.kind === 'memory'
  const analyst = models.find((item) => item.name === model)
  const canBuild = llama.binary_found && !!analyst?.present
  const sourceChanged = !!memory?.source_changed
  const edited = !!memory?.edited && !sourceChanged

  const characters = useMemo(() => filterCharacters(memory?.characters ?? [], query), [memory, query])
  const terms = useMemo(() => filterTerms(memory?.terms ?? [], query), [memory, query])

  const start = () =>
    onBuild({
      model: model || undefined,
      fresh,
      think,
    })

  const revealYaml = async () => {
    try {
      await api.openBook(detail.book.id, 'memory')
    } catch (err) {
      notify('err', errText(err))
    }
  }

  const panel = (
    <Card
      title={memory ? tc('memory') : t('buildTitle')}
      subtitle={
        memory
          ? t('readySubtitle')
          : t('buildSubtitle')
      }
    >
      <div className="space-y-3">
        <Field
          label={t('analystModel')}
          hint={t('analystModelHint')}
        >
          <select value={model} onChange={(event) => setModel(event.target.value)} className={inputCls} disabled={running}>
            {!models.some((item) => item.name === model) && model && (
              <option value={model}>{model} {t('modelNotFound')}</option>
            )}
            {models.map((item) => (
              <option key={item.name} value={item.name}>
                {item.name}
                {item.present ? '' : ` — ${t('noGguf')}`}
              </option>
            ))}
          </select>
        </Field>

        <Switch
          checked={fresh}
          onChange={setFresh}
          label={t('freshLabel')}
          hint={t('freshHint')}
          disabled={running}
        />
        <Switch
          checked={think}
          onChange={setThink}
          label={t('thinkLabel')}
          hint={t('thinkHint')}
          disabled={running}
        />

        {!llama.binary_found && <Banner kind="err">{t('binMissing', { bin: llama.binary })}</Banner>}
        {llama.binary_found && !canBuild && (
          <Banner kind="err">{t('analystMissing', { name: model })}</Banner>
        )}

        {sourceChanged && (
          <Banner kind="warn">
            {t('sourceChangedNote')}
          </Banner>
        )}
        {edited && (
          <Banner kind="info">
            {t('editedNote')}
          </Banner>
        )}

        {buildRunning ? (
          <Btn variant="danger" className="h-10 w-full" onClick={onStop} disabled={job?.status === 'stopping'}>
            {job?.status === 'stopping' ? <Spinner /> : <IconStopCircle className="h-4 w-4" />}
            {job?.status === 'stopping' ? t('stopping') : t('stopBuild')}
          </Btn>
        ) : (
          <Btn
            variant={!memory || sourceChanged ? 'primary' : 'ghost'}
            className="h-10 w-full"
            onClick={start}
            disabled={running || busy || !canBuild}
          >
            <IconBrain className="h-4 w-4" />
            {memory ? t('refreshMemory') : t('buildMemory')}
          </Btn>
        )}

        <p className="text-[10.5px] leading-relaxed text-slate-600">
          {memory
            ? sourceChanged
              ? t('versionMismatch')
              : edited
                ? t('editedUpToDate')
                : t('rebuildNeeded')
            : t('buildExplained')}
        </p>

        {memory && (
          <div className="space-y-1.5 border-t border-white/[0.05] pt-3 text-[10.5px] text-slate-600">
            <div className="flex items-center justify-between gap-3">
              <span>{tc('model')}</span>
              <span className="truncate font-mono text-slate-400">{memory.model || tc('empty')}</span>
            </div>
            <div className="flex items-center justify-between gap-3">
              <span>{t('createdLabel')}</span>
              <span className="text-slate-400">{formatDate(memory.created_at)}</span>
            </div>
            <div className="flex items-center justify-between gap-3">
              <span>{t('fileLabel')}</span>
              <span className="truncate font-mono text-slate-400" title={memory.path}>
                {memory.path.split(/[\\/]/).slice(-2).join('/')}
              </span>
            </div>
            <Btn size="xs" variant="quiet" className="mt-1 w-full justify-start" onClick={revealYaml}>
              <IconFile className="h-3 w-3" /> {t('openYaml')}
            </Btn>
          </div>
        )}
      </div>
    </Card>
  )

  if (!memory) {
    return (
      <div className="grid gap-4 xl:grid-cols-[1fr_360px]">
        <EmptyState
          icon={<IconBrain className="h-5 w-5" />}
          title={t('emptyTitle')}
          text={t('emptyText')}
        />
        <div className="space-y-4">
          {panel}
          <JobLog job={job} title={t('logTitle')} height="h-[240px]" empty={t('logEmpty')} />
        </div>
      </div>
    )
  }

  const styleCount = memory.style.length + memory.dialogue.length
  const totalNames = memory.characters.length
  const totalTerms = memory.terms.length

  return (
    <div className="grid gap-4 xl:grid-cols-[1fr_360px]">
      <div className="space-y-4">
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <Stat label={t('charactersLabel')} value={totalNames} icon={<IconUser className="h-3.5 w-3.5" />} hint={t('charactersHint')} />
          <Stat label={t('termsLabel')} value={totalTerms} icon={<IconType className="h-3.5 w-3.5" />} hint={t('termsHint')} tone="text-sky-200" />
          <Stat label={t('styleLabel')} value={memory.style.length} icon={<IconSparkles className="h-3.5 w-3.5" />} hint={t('styleHint')} tone="text-violet-200" />
          <Stat label={t('dialoguesLabel')} value={memory.dialogue.length} icon={<IconQuote className="h-3.5 w-3.5" />} hint={t('dialoguesHint')} tone="text-teal-200" />
        </div>

        <Card pad={false} className="overflow-hidden">
          <div className="flex flex-wrap items-center gap-3 border-b border-white/[0.05] px-4 py-3">
            <Tabs
              tabs={[
                { key: 'characters', label: t('charactersLabel'), count: totalNames },
                { key: 'terms', label: t('termsLabel'), count: totalTerms },
                { key: 'style', label: t('styleTabLabel'), count: styleCount },
              ]}
              value={view}
              onChange={setView}
            />
            <div className="relative min-w-[180px] flex-1">
              <IconSearch className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-600" />
              <input
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder={t('searchPlaceholder')}
                className="h-8 w-full rounded-lg border border-white/[0.07] bg-ink-850/80 pl-8 pr-3 text-[11.5px] text-slate-200 outline-none placeholder:text-slate-600 focus:border-violet-400/50"
              />
            </div>
          </div>

          <div className="max-h-[640px] overflow-y-auto p-3">
            {view === 'characters' && (
              <>
                {characters.length === 0 && <EmptyLine text={query ? t('namesNotFound') : t('noCharacters')} />}
                <div className="grid gap-2 sm:grid-cols-2">
                  {characters.map((character, index) => (
                    <CharacterCard key={`${character.name}-${index}`} character={character} />
                  ))}
                </div>
              </>
            )}

            {view === 'terms' && (
              <>
                {terms.length === 0 && <EmptyLine text={query ? t('termsNotFound') : t('noTerms')} />}
                <div className="space-y-1">
                  <div className="grid grid-cols-[1.1fr_1.1fr_0.7fr_auto] gap-3 px-2 pb-1 text-[9.5px] uppercase tracking-[0.12em] text-slate-600">
                    <span>{t('colOriginal')}</span>
                    <span>{t('colTranslation')}</span>
                    <span>{t('colKind')}</span>
                    <span className="text-right">N</span>
                  </div>
                  {terms.map((term, index) => (
                    <TermRowView key={`${term.original}-${index}`} term={term} />
                  ))}
                </div>
              </>
            )}

            {view === 'style' && (
              <div className="grid gap-4 lg:grid-cols-2">
                <StyleList title={t('voiceTitle')} items={memory.style} query={query} />
                <StyleList title={t('dialoguesLabel')} items={memory.dialogue} query={query} />
                {styleCount === 0 && <EmptyLine text={t('noStyleRules')} />}
              </div>
            )}
          </div>
        </Card>
      </div>

      <div className="space-y-4">
        {panel}
        <JobLog job={job} title={t('logTitle')} height="h-[280px]" empty={t('logEmpty')} />
      </div>
    </div>
  )
}

function EmptyLine({ text }: { text: string }) {
  return <p className="px-3 py-10 text-center text-[12px] text-slate-500">{text}</p>
}

function genderLabel(value: string): string {
  const key = value.trim().toLowerCase()
  if (key === 'm' || key === 'male' || key === 'м' || key === 'муж') return pick(memoryPack, 'genderMale')
  if (key === 'f' || key === 'female' || key === 'ж' || key === 'жен') return pick(memoryPack, 'genderFemale')
  return value
}

function filterCharacters(rows: CharacterRow[], query: string): CharacterRow[] {
  const needle = query.trim().toLowerCase()
  if (!needle) return rows
  return rows.filter((row) =>
    [row.name, row.translation, row.gender, row.speech, row.description, ...(row.aliases ?? [])]
      .filter(Boolean)
      .join(' ')
      .toLowerCase()
      .includes(needle),
  )
}

function filterTerms(rows: TermRow[], query: string): TermRow[] {
  const needle = query.trim().toLowerCase()
  if (!needle) return rows
  return rows.filter((row) =>
    [row.original, row.translation, row.kind, row.notes]
      .filter(Boolean)
      .join(' ')
      .toLowerCase()
      .includes(needle),
  )
}

function CharacterCard({ character }: { character: CharacterRow }) {
  const t = useT('memory')
  return (
    <div className="rounded-xl border border-white/[0.055] bg-white/[0.022] p-3 transition hover:border-violet-400/20 hover:bg-white/[0.035]">
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="truncate text-[12.5px] font-semibold text-slate-200">
            {character.translation || character.name}
          </div>
          {character.translation && character.translation !== character.name && (
            <div className="truncate font-mono text-[10px] text-slate-500">{character.name}</div>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-1">
          {character.gender && (
            <span className="rounded-md border border-white/[0.07] bg-white/[0.03] px-1.5 py-0.5 text-[9.5px] text-slate-400">
              {genderLabel(character.gender)}
            </span>
          )}
          {typeof character.count === 'number' && character.count > 0 && (
            <span className="rounded-md border border-violet-400/20 bg-violet-400/10 px-1.5 py-0.5 font-mono text-[9.5px] text-violet-200">
              {character.count}
            </span>
          )}
        </div>
      </div>

      {(character.aliases ?? []).length > 0 && (
        <div className="mt-1.5 text-[10px] leading-snug text-slate-600">
          {t('alsoLabel')} <span className="text-slate-500">{character.aliases!.join(', ')}</span>
        </div>
      )}

      {character.speech && (
        <div className="mt-1.5 inline-flex items-center gap-1 rounded-md border border-teal-400/15 bg-teal-400/[0.06] px-1.5 py-0.5 text-[10px] text-teal-200/90">
          <IconQuote className="h-2.5 w-2.5" /> {character.speech}
        </div>
      )}

      {character.description && (
        <p className="mt-2 line-clamp-3 text-[10.5px] leading-relaxed text-slate-500">{character.description}</p>
      )}
    </div>
  )
}

function TermRowView({ term }: { term: TermRow }) {
  return (
    <div className="grid grid-cols-[1.1fr_1.1fr_0.7fr_auto] items-baseline gap-3 rounded-lg px-2 py-1.5 transition hover:bg-white/[0.025]">
      <span className="truncate text-[11.5px] text-slate-300" title={term.original}>
        {term.original}
      </span>
      <span className="truncate text-[11.5px] text-violet-200/90" title={term.translation || ''}>
        {term.translation || '—'}
      </span>
      <span className="truncate text-[10px] text-slate-600">{term.kind || '—'}</span>
      <span className="text-right font-mono text-[10px] tabular-nums text-slate-600">{term.count ?? 0}</span>
      {term.notes && (
        <span className="col-span-4 line-clamp-1 pb-1 text-[10px] text-slate-600">{term.notes}</span>
      )}
    </div>
  )
}

function StyleList({ title, items, query }: { title: string; items: string[]; query: string }) {
  const needle = query.trim().toLowerCase()
  const filtered = needle ? items.filter((item) => item.toLowerCase().includes(needle)) : items
  return (
    <div>
      <div className="mb-2 flex items-center gap-2 text-[11px] font-medium text-slate-400">
        {title}
        <span className="rounded-full bg-white/[0.05] px-1.5 text-[9.5px] text-slate-600">{filtered.length}</span>
      </div>
      <div className="space-y-1.5">
        {filtered.map((item, index) => (
          <div
            key={index}
            className="flex gap-2 rounded-lg border border-white/[0.045] bg-white/[0.02] px-2.5 py-2 text-[11px] leading-relaxed text-slate-400"
          >
            <span className="font-mono text-[9.5px] text-slate-600">{String(index + 1).padStart(2, '0')}</span>
            <span>{item}</span>
          </div>
        ))}
      </div>
    </div>
  )
}
