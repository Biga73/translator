import { useCallback, useEffect, useRef, useState } from 'react'
import { api, Bootstrap, errText, Job, serverState } from './api'
import { useInterval } from './hooks'
import { IconBook, IconRefresh, IconServer, IconSettings, IconSparkles } from './icons'
import { Bar, Btn, Pill, Spinner, cx, formatDuration, jobStage, pct } from './ui'
import { LangSwitch, useNumberFormatter, useT } from './i18n'
import QueuePanel from './components/QueuePanel'
import Library from './pages/Library'
import BookPage from './pages/BookPage'
import ModelsPage from './pages/ModelsPage'

type Notify = (kind: 'ok' | 'err' | 'info' | 'warn', text: string) => void
type Toast = { id: number; kind: Parameters<Notify>[0]; text: string }
type Route = { page: 'library' } | { page: 'models' } | { page: 'book'; id: string }

function parseRoute(): Route {
  const hash = window.location.hash.replace(/^#/, '')
  if (hash.startsWith('/book/')) {
    const [id] = hash.slice(6).split('/')
    return { page: 'book', id: decodeURIComponent(id) }
  }
  if (hash === '/models') return { page: 'models' }
  return { page: 'library' }
}

function navigate(path: string) {
  if (window.location.hash !== `#${path}`) window.location.hash = path
}

export default function App() {
  const t = useT('shell')
  const tc = useT('common')
  const [bootstrap, setBootstrap] = useState<Bootstrap | null>(null)
  const [bootError, setBootError] = useState('')
  const [route, setRoute] = useState<Route>(parseRoute)
  const [active, setActive] = useState<Job | null>(null)
  const [queue, setQueue] = useState<Job[]>([])
  const [refreshing, setRefreshing] = useState(false)
  const [toasts, setToasts] = useState<Toast[]>([])
  const counter = useRef(0)
  const scrollRef = useRef<HTMLDivElement>(null)

  const notify = useCallback<Notify>((kind, text) => {
    counter.current += 1
    const toast = { id: counter.current, kind, text }
    setToasts((current) => [...current.slice(-3), toast])
    setTimeout(() => setToasts((current) => current.filter((item) => item.id !== toast.id)), 6000)
  }, [])

  const refresh = useCallback(
    async (quiet = false) => {
      if (!quiet) setRefreshing(true)
      try {
        const data = await api.bootstrap()
        setBootstrap(data)
        setBootError('')
        if (data.active_job) setActive(data.active_job)
        setQueue(data.queue ?? [])
      } catch (err) {
        if (!quiet) setBootError(errText(err))
      } finally {
        if (!quiet) setRefreshing(false)
      }
    },
    [],
  )

  useEffect(() => {
    refresh()
    const onHash = () => setRoute(parseRoute())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [refresh])

  useEffect(() => {
    scrollRef.current?.scrollTo(0, 0)
  }, [route])

  useEffect(() => {
    document.title =
      route.page === 'book'
        ? t('pageTitleBook')
        : route.page === 'models'
          ? t('pageTitleModels')
          : t('pageTitle')
  }, [route, t])

  useInterval(() => {
    api
      .activeJob()
      .then((data) => {
        setActive(data.active)
        setQueue(data.queue ?? [])
      })
      .catch(() => undefined)
  }, 2500)

  useInterval(() => refresh(true), 30000)

  if (!bootstrap) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-ink-950">
        <div className="flex flex-col items-center gap-4">
          <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-gradient-to-br from-violet-500 to-sky-500 shadow-glow">
            <IconBook className="h-6 w-6 text-white" />
          </div>
          {bootError ? (
            <div className="max-w-sm text-center">
              <p className="text-sm text-rose-300">{bootError}</p>
              <Btn className="mt-3" onClick={() => refresh()}>
                {tc('retry')}
              </Btn>
            </div>
          ) : (
            <>
              <Spinner className="h-5 w-5 text-violet-300" />
              <p className="text-[12px] text-slate-500">{t('connecting')}</p>
            </>
          )}
        </div>
      </div>
    )
  }

  const page =
    route.page === 'book' ? (
      <BookPage
        key={route.id}
        id={route.id}
        bootstrap={bootstrap}
        active={active}
        notify={notify}
        onBack={() => navigate('/')}
        onRefresh={() => refresh(true)}
      />
    ) : route.page === 'models' ? (
      <ModelsPage
        bootstrap={bootstrap}
        notify={notify}
        onRefresh={() => refresh()}
        refreshing={refreshing}
      />
    ) : (
      <Library
        bootstrap={bootstrap}
        active={active}
        queue={queue}
        notify={notify}
        onOpen={(id) => navigate(`/book/${id}`)}
        onChanged={() => refresh(true)}
      />
    )

  return (
    <div className="min-h-screen bg-ink-950 text-slate-200">
      <div className="pointer-events-none fixed inset-0 -z-0 overflow-hidden">
        <div className="absolute -left-40 -top-40 h-[420px] w-[420px] rounded-full bg-violet-600/[0.07] blur-3xl" />
        <div className="absolute right-[-10%] top-[20%] h-[460px] w-[460px] rounded-full bg-sky-600/[0.05] blur-3xl" />
        <div className="absolute bottom-[-10%] left-[30%] h-[380px] w-[520px] rounded-full bg-indigo-600/[0.04] blur-3xl" />
      </div>

      <Sidebar
        bootstrap={bootstrap}
        route={route}
        active={active}
        queue={queue}
        refreshing={refreshing}
        onRefresh={() => refresh()}
        notify={notify}
      />

      <div
        ref={scrollRef}
        className="app-scroll relative z-10 h-screen overflow-y-auto overscroll-contain lg:pl-[248px]"
      >
        <MobileBar route={route} active={active} onClick={(path) => navigate(path)} />
        <main className="px-4 pb-14 pt-5 sm:px-6 lg:px-8 lg:pt-8">{page}</main>
      </div>

      <div className="pointer-events-none fixed bottom-5 right-5 z-50 flex w-[340px] max-w-[calc(100vw-2rem)] flex-col gap-2">
        {toasts.map((toast) => (
          <ToastCard
            key={toast.id}
            toast={toast}
            onClose={() => setToasts((current) => current.filter((item) => item.id !== toast.id))}
          />
        ))}
      </div>
    </div>
  )
}

function Sidebar({
  bootstrap,
  route,
  active,
  queue,
  refreshing,
  onRefresh,
  notify,
}: {
  bootstrap: Bootstrap
  route: Route
  active: Job | null
  queue: Job[]
  refreshing: boolean
  onRefresh: () => void
  notify: Notify
}) {
  const libraryActive = route.page === 'library' || route.page === 'book'
  const t = useT('shell')
  const tc = useT('common')
  const formatNumber = useNumberFormatter()
  const llama = bootstrap.llama
  const server = serverState(llama)
  return (
    <aside className="fixed inset-y-0 left-0 z-20 hidden w-[248px] flex-col border-r border-white/[0.05] bg-ink-900/80 backdrop-blur-xl lg:flex">
      <div className="flex items-center gap-3 px-5 pb-5 pt-6">
        <div className="relative flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-violet-500 to-sky-500 shadow-glow">
          <IconBook className="h-5 w-5 text-white" />
        </div>
        <div className="min-w-0">
          <div className="text-[13.5px] font-semibold tracking-tight text-white">Translator Studio</div>
          <div className="text-[10px] text-slate-500">{t('subtitle')}</div>
        </div>
      </div>

      <nav className="space-y-1 px-3">
        <NavBtn active={libraryActive} onClick={() => navigate('/')} icon={<IconBook className="h-4 w-4" />}>
          {t('navLibrary')}
        </NavBtn>
        <NavBtn active={route.page === 'models'} onClick={() => navigate('/models')} icon={<IconSettings className="h-4 w-4" />}>
          {t('navModels')}
        </NavBtn>
      </nav>

      <div className="mt-6 flex-1 overflow-y-auto px-3">
        <div className="mb-2 px-2 text-[9.5px] font-semibold uppercase tracking-[0.14em] text-slate-600">
          {t('now')}
        </div>
        {active ? (
          <button
            onClick={() => navigate(`/book/${active.book_id}`)}
            className="w-full rounded-xl border border-violet-400/20 bg-violet-500/[0.07] p-3 text-left transition hover:bg-violet-500/[0.11]"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-[10px] uppercase tracking-[0.12em] text-violet-300/80">
                {jobStage(active)}
              </span>
              <Pill tone={active.status === 'stopping' ? 'amber' : 'violet'} pulse>
                {active.status === 'stopping' ? t('stageStopping') : t('stageRunning')}
              </Pill>
            </div>
            <div className="mt-1.5 line-clamp-2 text-[11.5px] leading-snug text-slate-200">{active.book_title}</div>
            {active.progress.total ? (
              <>
                <div className="mt-2">
                  <Bar
                    value={active.progress.done ?? 0}
                    max={active.progress.total}
                    tone={active.kind === 'translate' ? 'violet' : 'green'}
                  />
                </div>
                <div className="mt-1 flex items-center justify-between font-mono text-[9.5px] text-slate-500">
                  <span>
                    {active.progress.done ?? 0}/{active.progress.total}
                  </span>
                  <span>{formatDuration(active.elapsed)}</span>
                </div>
              </>
            ) : (
              <div className="mt-2 text-[10px] text-slate-500">{t('preparing', { time: formatDuration(active.elapsed) })}</div>
            )}
          </button>
        ) : (
          <div className="rounded-xl border border-dashed border-white/[0.07] px-3 py-4 text-[10.5px] leading-relaxed text-slate-600">
            {t('idleHint')}
          </div>
        )}

        {queue.length > 0 && (
          <div className="mt-4">
            <div className="mb-2 px-2 text-[9.5px] font-semibold uppercase tracking-[0.14em] text-slate-600">
              {t('queueCount', { n: queue.length })}
            </div>
            <QueuePanel
              compact
              active={null}
              queue={queue}
              notify={notify}
              onOpen={(bookId) => navigate(`/book/${bookId}`)}
              onChanged={onRefresh}
            />
          </div>
        )}

        <div className="mt-5 space-y-2 px-1 text-[10.5px] text-slate-600">
          <div className="flex items-center justify-between">
            <span>{t('countBooks')}</span>
            <span className="tabular-nums text-slate-400">{bootstrap.counts.books}</span>
          </div>
          <div className="flex items-center justify-between">
            <span>{t('countTranslated')}</span>
            <span className="tabular-nums text-emerald-300/80">{bootstrap.counts.translated}</span>
          </div>
          <div className="flex items-center justify-between">
            <span>{t('countMemory')}</span>
            <span className="tabular-nums text-violet-300/80">{bootstrap.counts.memory}</span>
          </div>
          <div className="flex items-center justify-between">
            <span>{t('countTm')}</span>
            <span className="tabular-nums text-sky-300/80">{formatNumber(bootstrap.tm_records)}</span>
          </div>
        </div>
      </div>

      <div className="border-t border-white/[0.05] p-3">
        <div className="flex items-center gap-2 rounded-xl border border-white/[0.06] bg-white/[0.02] px-3 py-2.5">
          <IconServer
            className={cx(
              'h-4 w-4',
              server === 'ready' ? 'text-emerald-300' : server === 'loading' ? 'text-amber-300' : 'text-slate-500',
            )}
          />
          <div className="min-w-0 flex-1">
            <div className="text-[10.5px] font-medium text-slate-300">llama-server</div>
            <div className="truncate text-[9.5px] text-slate-600">
              {server === 'ready'
                ? t('serverLoaded', {
                    url: llama.llama_url.replace('http://', ''),
                    alias: llama.alias || tc('unknown'),
                  })
                : server === 'loading'
                  ? t('serverLoading', { url: llama.llama_url.replace('http://', '') })
                  : t('serverIdle')}
            </div>
          </div>
          <button
            onClick={onRefresh}
            className="rounded-md p-1 text-slate-600 transition hover:bg-white/5 hover:text-slate-300"
            title={t('refreshState')}
          >
            {refreshing ? <Spinner className="h-3.5 w-3.5" /> : <IconRefresh className="h-3.5 w-3.5" />}
          </button>
        </div>
        <div className="mt-2 flex items-center justify-between px-1 text-[9.5px] text-slate-700">
          <span className="inline-flex items-center gap-1">
            <IconSparkles className="h-3 w-3" /> {t('fullyOffline')}
          </span>
          <LangSwitch />
          <span className="font-mono">v0.1.0</span>
        </div>
      </div>
    </aside>
  )
}

function NavBtn({
  active,
  onClick,
  icon,
  children,
}: {
  active: boolean
  onClick: () => void
  icon: React.ReactNode
  children: React.ReactNode
}) {
  return (
    <button
      onClick={onClick}
      className={cx(
        'flex w-full items-center gap-2.5 rounded-xl px-3 py-2 text-[12.5px] font-medium transition',
        active
          ? 'bg-gradient-to-r from-violet-500/[0.14] to-sky-500/[0.06] text-white shadow-[0_1px_0_rgba(255,255,255,0.05)_inset]'
          : 'text-slate-500 hover:bg-white/[0.04] hover:text-slate-300',
      )}
    >
      <span className={active ? 'text-violet-300' : 'text-slate-600'}>{icon}</span>
      {children}
    </button>
  )
}

function MobileBar({
  route,
  active,
  onClick,
}: {
  route: Route
  active: Job | null
  onClick: (path: string) => void
}) {
  const t = useT('shell')
  return (
    <div className="sticky top-0 z-30 border-b border-white/[0.05] bg-ink-950/85 backdrop-blur-xl lg:hidden">
      <div className="flex items-center gap-2 px-4 py-3">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-violet-500 to-sky-500">
          <IconBook className="h-4 w-4 text-white" />
        </div>
        <div className="flex items-center gap-1">
          <button
            onClick={() => onClick('/')}
            className={cx(
              'rounded-lg px-2.5 py-1.5 text-[11.5px] font-medium',
              route.page === 'library' || route.page === 'book'
                ? 'bg-white/[0.08] text-white'
                : 'text-slate-500',
            )}
          >
            {t('navLibrary')}
          </button>
          <button
            onClick={() => onClick('/models')}
            className={cx(
              'rounded-lg px-2.5 py-1.5 text-[11.5px] font-medium',
              route.page === 'models' ? 'bg-white/[0.08] text-white' : 'text-slate-500',
            )}
          >
            {t('navModelsShort')}
          </button>
        </div>
        {active && (
          <button
            onClick={() => onClick(`/book/${active.book_id}`)}
            className="ml-auto flex items-center gap-2 rounded-lg border border-violet-400/20 bg-violet-500/10 px-2 py-1 text-[10px] text-violet-200"
          >
            <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-violet-300" />
            {jobStage(active)}
            {active.progress.total ? ` · ${pct(active.progress.done ?? 0, active.progress.total)}%` : ''}
          </button>
        )}
        <LangSwitch className={active ? '' : 'ml-auto'} />
      </div>
    </div>
  )
}

function ToastCard({ toast, onClose }: { toast: Toast; onClose: () => void }) {
  const t = useT('shell')
  const tone = {
    ok: 'border-emerald-400/30 bg-emerald-500/[0.12] text-emerald-100',
    err: 'border-rose-400/30 bg-rose-500/[0.12] text-rose-100',
    info: 'border-sky-400/30 bg-sky-500/[0.12] text-sky-100',
    warn: 'border-amber-400/30 bg-amber-500/[0.12] text-amber-100',
  }[toast.kind]
  return (
    <div
      className={cx(
        'pointer-events-auto flex items-start gap-2 rounded-xl border px-3.5 py-2.5 text-[11.5px] leading-snug shadow-lift backdrop-blur-xl animate-slideUp',
        tone,
      )}
    >
      <div className="min-w-0 flex-1 break-words">{toast.text}</div>
      <button onClick={onClose} className="opacity-60 transition hover:opacity-100" aria-label={t('closeToast')}>
        ×
      </button>
    </div>
  )
}
