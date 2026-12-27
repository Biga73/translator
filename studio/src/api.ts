export type Tone = 'green' | 'red' | 'amber' | 'blue' | 'violet' | 'teal' | 'gray'

export type AuditSummary = {
  output?: string | null
  errors: number
  warnings: number
  checked_blocks: number
  source_blocks: number
  output_blocks: number
  source_chapters: number
  glossary_coverage: number
  time?: string | null
}

export type RunStats = {
  chapters?: number
  segments?: number
  cached?: number
  translated?: number
  pending?: number
  fallbacks?: number
  failed?: number
  seconds?: number
  prompt_tokens?: number
  eval_tokens?: number
  issues?: number
  cancelled?: boolean
}

export type RunSummary = {
  output?: string | null
  model?: string | null
  think?: boolean | null
  source_lang?: string | null
  target_lang?: string | null
  started?: string | null
  finished?: string | null
  stats?: RunStats
  limit_chapters?: number | null
  cancelled?: boolean
}

export type MemorySummary = {
  path: string
  characters: number
  terms: number
  style: number
  dialogue: number
  created_at?: string | null
  model?: string | null
  sha256?: string | null
  file_time?: string | null
  edited?: boolean
  source_changed?: boolean
}

export type Book = {
  id: string
  path: string
  title: string
  author: string
  size: number
  source_lang: string
  target_lang: string
  output: string | null
  output_size: number
  output_time: number | null
  audit: AuditSummary | null
  run: RunSummary | null
  memory: MemorySummary | null
  fixes: Record<string, unknown>[]
  status: 'new' | 'translated' | 'attention' | 'partial' | 'stale'
  chapters: number | null
  blocks: number | null
  cover_tag?: string
}

export type Finding = {
  chapter: number
  block: number
  kind: string
  detail: string
  severity: 'error' | 'warning'
  source: string
  target: string
}

// Поля совпадают с `asdict(GlossaryStat)`: `missed` в пайплайне — свойство, а не
// поле dataclass'а, поэтому в JSON его нет и число выводится из счётчиков.
// `renamed` отсутствует в отчётах прежних версий — на нём нельзя считать без `?? 0`.
export type GlossaryStat = {
  original: string
  translation: string
  kind: string
  mentioned: number
  matched: number
  renamed?: number
}

export type AuditReport = {
  source: string
  output: string
  source_chapters: number
  source_blocks: number
  output_chapters: number
  output_blocks: number
  checked_blocks: number
  findings: Finding[]
  glossary: GlossaryStat[]
  errors: number
  warnings: number
  glossary_coverage: number
}

export type JobLine = { i: number; t: string; tone: 'info' | 'ok' | 'warn' | 'error' }

export type JobMeta = {
  model?: string | null
  chapters?: number | null
  build_memory?: boolean
  memory_missing?: boolean
  auto_audit?: boolean
  auto_fix?: boolean
  blocks?: number | null
  estimate_seconds?: number | null
  source_lang?: string | null
  target_lang?: string | null
}

export type Job = {
  id: string
  kind: 'translate' | 'audit' | 'fix' | 'memory'
  book_id: string
  book_title: string
  status: 'queued' | 'running' | 'stopping' | 'done' | 'cancelled' | 'error'
  created: number
  started: number | null
  finished: number | null
  elapsed: number
  progress: {
    done?: number
    total?: number
    base?: number
    chunk?: number
    chunks?: number
    eta?: number | null
    elapsed?: number
    updated?: number
    stage?: string | null
  }
  result: Record<string, any> | null
  error: string | null
  meta: JobMeta
  lines: JobLine[]
  next: number
}

export type ModelInfo = {
  // имя профиля из реестра конфига — оно же уходит в --alias
  name: string
  file: string
  // байты GGUF на диске; 0, если файла нет
  size: number
  present: boolean
  modified_at: number | null
  ctx: number
  parallel: number
  draft: boolean
  template: boolean
  // профиль выключает рассуждения (think: false); у моделей без рассуждений ключа нет
  think_off: boolean
  loaded: boolean
  // квант живого сервера — известен только для загруженного профиля
  quantization: string | null
}

export type LlamaState = {
  llama_url: string
  llama_port: number
  running: boolean
  // сервер подняла эта студия, иначе на порту чужой процесс
  owned: boolean
  // чужой процесс годится профилю перевода: задача подхватит его вместо отказа
  adoptable: boolean
  ready: boolean
  loading: boolean
  alias: string | null
  quantization: string | null
  slots: number | null
  uptime: number | null
  binary: string
  binary_found: boolean
  models: ModelInfo[]
  error: string
}

export type Bootstrap = {
  config: {
    model: string
    glossary_model: string
    num_ctx: number
    parallel: number
    temperature: number
    max_chars: number
    max_blocks: number
    source_lang: string
    target_lang: string
    languages: { code: string; name: string }[]
  }
  llama: LlamaState
  paths: Record<string, string>
  tm_records: number
  counts: { books: number; translated: number; attention: number; memory: number }
  active_job: Job | null
  queue: Job[]
}

// задачу можно запускать, только если есть бинарник и хотя бы один GGUF из реестра
export function llamaUsable(llama: LlamaState): boolean {
  return llama.binary_found && llama.models.some((model) => model.present)
}

// жив ли сервер и загружена ли модель: простой — норма, а не авария
export function serverState(llama: LlamaState): 'ready' | 'loading' | 'idle' {
  if (llama.ready) return 'ready'
  if (llama.running || llama.loading) return 'loading'
  return 'idle'
}

// годен ли профиль для задачи: есть в реестре, GGUF на диске, бинарник на месте
export function modelRunnable(llama: LlamaState, name: string | null | undefined): boolean {
  if (!llama.binary_found || !name) return false
  const model = llama.models.find((item) => item.name === name)
  return !!model && model.present
}

export type ChapterInfo = {
  index: number
  title: string
  name: string
  blocks: number
  translated: number
}

export type LastFix = {
  time: string
  keys: string[]
  findings: number
  blocks: number
  translated: number | null
  changed: number | null
  unchanged_blocks: [number, number][]
  before: { errors: number; warnings: number }
  after: { errors: number; warnings: number }
}

export type BookDetail = {
  book: Book
  chapters: ChapterInfo[]
  totals: { chapters: number; blocks: number; translated: number }
  audit: AuditReport | null
  memory: MemoryData | null
  last_fix: LastFix | null
  issues_file: string | null
  output: { path: string | null; size: number; time: number | null }
  job: Job | null
  queued: boolean
}

export type CharacterRow = {
  name: string
  translation?: string
  gender?: string
  speech?: string
  aliases?: string[]
  description?: string
  count?: number
}

export type TermRow = {
  original: string
  translation?: string
  notes?: string
  kind?: string
  count?: number
}

export type MemoryData = {
  path: string
  source?: string
  model?: string
  created_at?: string
  sha256?: string
  characters: CharacterRow[]
  terms: TermRow[]
  style: string[]
  dialogue: string[]
  chapter_summaries: string[]
  file_time?: string | null
  edited?: boolean
  source_changed?: boolean
}

export class ApiError extends Error {
  status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

/** 404 — ответ сервера, а не отсутствие сети: его нельзя прятать за старым кэшем. */
export function isGone(error: unknown): boolean {
  return error instanceof ApiError && error.status === 404
}

async function j(response: Response) {
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`
    try {
      const body = await response.json()
      message = body.detail || body.error || message
    } catch {
      /* keep the status line */
    }
    throw new ApiError(message, response.status)
  }
  return response.json()
}

const get = (url: string) => fetch(url).then(j)
const send = (url: string, method: string, body?: unknown) =>
  fetch(url, {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  }).then(j)

const bookUrl = (id: string) => `/api/books/${encodeURIComponent(id)}`

export type TranslateOptions = {
  model: string
  chapters: number | null
  think: boolean | null
  source_lang?: string
  target_lang?: string
  auto_audit: boolean
  auto_fix: boolean
  build_memory: boolean
  memory_fresh?: boolean
  enqueue?: boolean
}

export type QueueState = { active: Job | null; queue: Job[] }

export const api = {
  bootstrap: () => get('/api/bootstrap') as Promise<Bootstrap>,
  library: () => get('/api/library') as Promise<{ books: Book[]; counts: Bootstrap['counts'] }>,
  pick: () => send('/api/library/pick', 'POST') as Promise<{ path: string }>,
  importBook: (path: string) =>
    send('/api/library/import', 'POST', { path }) as Promise<{
      book: Book
      duplicate?: boolean
    }>,

  book: (id: string) => get(bookUrl(id)) as Promise<BookDetail>,
  audit: (id: string) => get(`${bookUrl(id)}/audit`) as Promise<AuditReport>,
  memory: (id: string) => get(`${bookUrl(id)}/memory`) as Promise<{ memory: MemoryData | null; summary: MemorySummary | null }>,
  openBook: (id: string, target: 'output' | 'source' | 'folder' | 'memory' = 'output') =>
    send(`${bookUrl(id)}/open`, 'POST', { target }) as Promise<{ opened: string }>,

  translate: (id: string, body: TranslateOptions) =>
    send(`${bookUrl(id)}/translate`, 'POST', body) as Promise<Job>,
  runAudit: (id: string) => send(`${bookUrl(id)}/audit`, 'POST') as Promise<Job>,
  qualityIssue: (id: string, keys: string[]) =>
    send(`${bookUrl(id)}/quality-issue`, 'POST', { keys }) as Promise<{
      url: string
      opened: boolean
      count: number
    }>,
  fix: (id: string, body: { keys: string[]; severity?: string; kinds?: string[]; model?: string; think?: boolean | null; dry_run?: boolean }) =>
    send(`${bookUrl(id)}/fix`, 'POST', body) as Promise<Job>,
  buildMemory: (id: string, body: { model?: string; fresh?: boolean; think?: boolean | null }) =>
    send(`${bookUrl(id)}/memory/build`, 'POST', body) as Promise<Job>,

  queueAdd: (book_ids: string[], body: TranslateOptions & { skip_done?: boolean }) =>
    send('/api/queue', 'POST', { book_ids, ...body }) as Promise<
      { queued: Job[]; skipped: { book_id: string; title: string; reason: string }[] } & QueueState
    >,
  queueRemove: (job_id: string) => send('/api/queue/remove', 'POST', { job_id }) as Promise<QueueState>,
  queueMove: (job_id: string, delta: number) =>
    send('/api/queue/move', 'POST', { job_id, delta }) as Promise<QueueState>,
  queueClear: () => send('/api/queue/clear', 'POST') as Promise<{ cleared: number } & QueueState>,

  job: (id: string, after: number) => get(`/api/jobs/${encodeURIComponent(id)}?after=${after}`) as Promise<Job>,
  stopJob: (id: string) => send(`/api/jobs/${encodeURIComponent(id)}/stop`, 'POST') as Promise<{ stopped: boolean }>,
  jobIssue: (id: string) =>
    send(`/api/jobs/${encodeURIComponent(id)}/issue`, 'POST') as Promise<{ url: string; opened: boolean }>,
  activeJob: () => get('/api/jobs') as Promise<QueueState>,
}

export function errText(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

export const coverUrl = (id: string, tag?: string) =>
  `${bookUrl(id)}/cover${tag ? `?v=${encodeURIComponent(tag)}` : ''}`
