import { useEffect, useMemo, useState } from 'react'
import { api, Book, Bootstrap, errText } from '../api'
import { Cover } from '../Cover'
import {
  IconAlertCircle,
  IconBook,
  IconCheckCircle,
  IconDatabase,
  IconFolder,
  IconPlus,
  IconSearch,
  IconSparkles,
} from '../icons'
import { Bar, Banner, Btn, Card, EmptyState, Pill, Skeleton, Spinner, cx, formatBytes, pct, plural, statusMeta } from '../ui'

type Notify = (kind: 'ok' | 'err' | 'info' | 'warn', text: string) => void

export default function Library({
  bootstrap,
  onOpen,
  notify,
  onChanged,
}: {
  bootstrap: Bootstrap
  onOpen: (id: string) => void
  notify: Notify
  onChanged: () => void
}) {
  const [books, setBooks] = useState<Book[] | null>(null)
  const [query, setQuery] = useState('')
  const [group, setGroup] = useState<'all' | 'input' | 'testbooks'>('all')
  const [importing, setImporting] = useState(false)

  const load = () =>
    api
      .library()
      .then((data) => setBooks(data.books))
      .catch((error) => notify('err', errText(error)))

  useEffect(() => {
    load()
  }, [])

  const importBook = async () => {
    setImporting(true)
    try {
      const { path } = await api.pick()
      if (!path) return
      const result = await api.importBook(path)
      notify('ok', `«${result.book.title}» добавлена в библиотеку`)
      await load()
      onChanged()
    } catch (error) {
      notify('err', errText(error))
    } finally {
      setImporting(false)
    }
  }

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase()
    return (books ?? []).filter((book) => {
      if (group !== 'all' && book.group !== group) return false
      if (!needle) return true
      return `${book.title} ${book.author} ${book.path}`.toLowerCase().includes(needle)
    })
  }, [books, query, group])

  const mine = filtered.filter((book) => book.group === 'input')
  const samples = filtered.filter((book) => book.group === 'testbooks')

  return (
    <div className="mx-auto max-w-[1180px] space-y-7 animate-fadeIn">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-white">Библиотека</h1>
          <p className="mt-1 text-[13px] text-slate-500">
            EPUB → русский. Локально, без облака: модель, память переводов и отчёты лежат на диске.
          </p>
        </div>
        <Btn variant="primary" onClick={importBook} disabled={importing} className="h-10 px-4">
          {importing ? <Spinner /> : <IconPlus className="h-4 w-4" />}
          Добавить EPUB
        </Btn>
      </header>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <MiniStat
          icon={<IconBook className="h-4 w-4" />}
          label="Книг в библиотеке"
          value={bootstrap.counts.books}
          hint={`${bootstrap.counts.memory} с памятью`}
        />
        <MiniStat
          icon={<IconCheckCircle className="h-4 w-4" />}
          label="Переведено"
          value={bootstrap.counts.translated}
          hint="готовые EPUB в data/output"
          tone="text-emerald-300"
        />
        <MiniStat
          icon={<IconAlertCircle className="h-4 w-4" />}
          label="Требуют внимания"
          value={bootstrap.counts.attention}
          hint="аудит нашёл ошибки"
          tone={bootstrap.counts.attention ? 'text-amber-300' : 'text-slate-100'}
        />
        <MiniStat
          icon={<IconDatabase className="h-4 w-4" />}
          label="Записей в TM"
          value={bootstrap.tm_records.toLocaleString('ru-RU')}
          hint="повторные блоки бесплатны"
          tone="text-sky-300"
        />
      </div>

      <div className="flex flex-wrap items-center gap-3">
        <div className="relative min-w-[240px] flex-1">
          <IconSearch className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-600" />
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Найти книгу или автора…"
            className="h-10 w-full rounded-xl border border-white/[0.07] bg-ink-850/70 pl-9 pr-3 text-sm text-slate-200 outline-none transition placeholder:text-slate-600 focus:border-violet-400/50 focus:ring-2 focus:ring-violet-500/15"
          />
        </div>
        <div className="flex items-center gap-1 rounded-xl border border-white/[0.06] bg-ink-900/60 p-1">
          {(
            [
              ['all', 'Все'],
              ['input', 'Мои книги'],
              ['testbooks', 'Эталоны'],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              onClick={() => setGroup(key)}
              className={cx(
                'rounded-lg px-3 py-1.5 text-xs font-medium transition',
                group === key ? 'bg-white/[0.08] text-white' : 'text-slate-500 hover:text-slate-300',
              )}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {books === null && (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
          {Array.from({ length: 6 }).map((_, index) => (
            <Skeleton key={index} className="h-[132px]" />
          ))}
        </div>
      )}

      {books !== null && filtered.length === 0 && (
        <EmptyState
          icon={<IconFolder className="h-5 w-5" />}
          title={query ? 'Ничего не нашлось' : 'Библиотека пуста'}
          text={
            query
              ? 'Попробуйте часть названия или имя автора.'
              : 'Добавьте EPUB — файл скопируется в data/input. Дальше: модель, прогон, аудит и точечные правки.'
          }
          action={
            !query && (
              <Btn variant="primary" onClick={importBook} disabled={importing}>
                <IconPlus className="h-3.5 w-3.5" /> Добавить EPUB
              </Btn>
            )
          }
        />
      )}

      {mine.length > 0 && (
        <Section title="Мои книги" hint="data/input — то, что вы добавили сами">
          {mine.map((book) => (
            <BookCard key={book.id} book={book} onOpen={onOpen} />
          ))}
        </Section>
      )}

      {samples.length > 0 && (
        <Section title="Эталоны и образцы" hint="testbooks — тестовые книги и опубликованные переводы">
          {samples.map((book) => (
            <BookCard key={book.id} book={book} onOpen={onOpen} />
          ))}
        </Section>
      )}
    </div>
  )
}

function MiniStat({
  icon,
  label,
  value,
  hint,
  tone = 'text-slate-100',
}: {
  icon: React.ReactNode
  label: string
  value: React.ReactNode
  hint: string
  tone?: string
}) {
  return (
    <div className="relative overflow-hidden rounded-2xl border border-white/[0.06] bg-ink-800/60 px-4 py-3.5 shadow-card">
      <div className="pointer-events-none absolute -right-6 -top-8 h-20 w-20 rounded-full bg-violet-500/10 blur-2xl" />
      <div className="flex items-center justify-between text-slate-600">
        <span className="text-[10px] font-semibold uppercase tracking-[0.14em]">{label}</span>
        {icon}
      </div>
      <div className={cx('mt-2 text-2xl font-semibold tabular-nums tracking-tight', tone)}>{value}</div>
      <div className="mt-0.5 text-[10.5px] text-slate-600">{hint}</div>
    </div>
  )
}

function Section({ title, hint, children }: { title: string; hint: string; children: React.ReactNode }) {
  return (
    <section>
      <div className="mb-3 flex items-center gap-3">
        <h2 className="text-[13px] font-semibold text-slate-300">{title}</h2>
        <div className="h-px flex-1 bg-white/[0.07]" />
        <span className="hidden text-[10.5px] text-slate-600 md:inline">{hint}</span>
      </div>
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">{children}</div>
    </section>
  )
}

function BookCard({ book, onOpen }: { book: Book; onOpen: (id: string) => void }) {
  const status = statusMeta(book.status)
  const coverage = book.output
    ? 100
    : book.run?.stats?.segments
      ? pct((book.run.stats.cached ?? 0) + (book.run.stats.translated ?? 0), book.run.stats.segments)
      : 0
  const errors = book.audit?.errors ?? 0
  const warnings = book.audit?.warnings ?? 0

  return (
    <Card
      pad={false}
      className="group cursor-pointer overflow-hidden transition duration-300 hover:-translate-y-0.5 hover:border-violet-400/25 hover:bg-ink-750/90 hover:shadow-lift"
    >
      <button onClick={() => onOpen(book.id)} className="w-full p-4 text-left">
        <div className="flex gap-3.5">
          <div className="cover-shine rounded-lg">
            <Cover id={book.id} title={book.title} size="md" />
          </div>
          <div className="min-w-0 flex-1">
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <h3 className="line-clamp-2 text-[13.5px] font-semibold leading-snug text-slate-100 group-hover:text-white">
                  {book.title}
                </h3>
                <p className="mt-0.5 truncate text-[11px] text-slate-500">{book.author || 'Автор не указан'}</p>
              </div>
              <Pill tone={status.tone} pulse={status.pulse}>
                {status.label}
              </Pill>
            </div>

            <div className="mt-2.5 flex flex-wrap items-center gap-1.5 text-[10px] text-slate-600">
              <span className="rounded-md border border-white/[0.06] bg-white/[0.03] px-1.5 py-0.5 font-mono text-slate-400">
                {book.source_lang}→{book.target_lang}
              </span>
              <span>{formatBytes(book.size)}</span>
              {book.blocks ? <span>· {book.blocks.toLocaleString('ru-RU')} блоков</span> : null}
              {book.chapters ? <span>· {book.chapters} гл.</span> : null}
            </div>
          </div>
        </div>

        <div className="mt-3.5">
          <div className="mb-1.5 flex items-center justify-between text-[10.5px]">
            <span className="text-slate-600">
              {book.output ? 'перевод готов' : book.run ? 'прогресс' : 'ещё не переводилась'}
            </span>
            <span className="tabular-nums text-slate-500">{coverage}%</span>
          </div>
          <Bar value={coverage} max={100} tone={coverage === 100 ? 'green' : 'violet'} />
        </div>
      </button>

      <footer className="flex min-h-[34px] items-center gap-2 border-t border-white/[0.045] px-4 py-2">
        {errors > 0 ? (
          <Pill tone="red" dot={false}>
            <IconAlertCircle className="h-3 w-3" /> {errors} {plural(errors, ['ошибка', 'ошибки', 'ошибок'])} аудита
          </Pill>
        ) : book.output ? (
          <Pill tone="green" dot={false}>
            <IconCheckCircle className="h-3 w-3" /> аудит пройден
          </Pill>
        ) : (
          <span className="text-[10.5px] text-slate-600">аудит ещё не запускался</span>
        )}
        {warnings > 0 && <span className="text-[10.5px] text-amber-300/80">{warnings} предупр.</span>}
        {book.memory && (
          <span className="ml-auto inline-flex items-center gap-1 text-[10.5px] text-violet-300/80">
            <IconSparkles className="h-3 w-3" /> память
          </span>
        )}
      </footer>
    </Card>
  )
}
