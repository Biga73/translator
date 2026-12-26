import React from 'react'
import { IconAlertCircle, IconCheckCircle, IconInfo } from './icons'
import { activeLang, pick } from './i18n/pack'
import { common } from './i18n/common'
import { kit } from './i18n/kit'

export const cx = (...items: (string | false | null | undefined)[]) => items.filter(Boolean).join(' ')

export const inputCls =
  'w-full rounded-xl border border-white/10 bg-ink-850/80 px-3 py-2 text-sm text-slate-200 ' +
  'placeholder:text-slate-600 outline-none transition focus:border-violet-400/60 focus:ring-2 focus:ring-violet-500/20'

export const labelCls = 'mb-1.5 block text-[10px] font-semibold uppercase tracking-[0.14em] text-slate-500'

export function Field({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <label className="block">
      <span className={labelCls}>{label}</span>
      {children}
      {hint && <span className="mt-1.5 block text-[11px] leading-snug text-slate-600">{hint}</span>}
    </label>
  )
}

type BtnProps = React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: 'primary' | 'ghost' | 'soft' | 'danger' | 'quiet'
  size?: 'xs' | 'sm' | 'md'
}

export function Btn({ variant = 'ghost', size = 'md', className, ...rest }: BtnProps) {
  const base =
    'inline-flex select-none items-center justify-center gap-1.5 rounded-xl font-medium transition ' +
    'disabled:pointer-events-none disabled:opacity-40'
  const sizes = { xs: 'px-2 py-1 text-[11px]', sm: 'px-2.5 py-1.5 text-xs', md: 'px-3.5 py-2 text-sm' }
  const variants = {
    primary:
      'bg-gradient-to-r from-violet-600 via-indigo-600 to-blue-600 text-white shadow-glow hover:brightness-110 active:brightness-95',
    ghost: 'border border-white/10 bg-white/[0.03] text-slate-300 hover:bg-white/[0.07] hover:text-white',
    soft: 'border border-teal-400/20 bg-teal-400/10 text-teal-200 hover:bg-teal-400/15',
    danger: 'border border-rose-500/30 bg-rose-500/10 text-rose-200 hover:bg-rose-500/20',
    quiet: 'text-slate-500 hover:bg-white/[0.05] hover:text-slate-300',
  }
  return <button className={cx(base, sizes[size], variants[variant], className)} {...rest} />
}

export function Card({
  title,
  subtitle,
  right,
  children,
  className,
  pad = true,
}: {
  title?: React.ReactNode
  subtitle?: React.ReactNode
  right?: React.ReactNode
  children?: React.ReactNode
  className?: string
  pad?: boolean
}) {
  return (
    <section className={cx('rounded-2xl border border-white/[0.06] bg-ink-800/80 shadow-card backdrop-blur-sm', className)}>
      {(title || right) && (
        <header className={cx('flex items-center justify-between gap-3', pad ? 'mb-3 px-4 pt-4' : 'px-4 pb-3 pt-4')}>
          <div className="min-w-0">
            {title && <h3 className="truncate text-[13px] font-semibold text-slate-200">{title}</h3>}
            {subtitle && <p className="mt-0.5 truncate text-[11px] text-slate-500">{subtitle}</p>}
          </div>
          {right}
        </header>
      )}
      <div className={pad ? 'px-4 pb-4' : ''}>{children}</div>
    </section>
  )
}

const toneClasses: Record<string, string> = {
  green: 'border-emerald-400/25 bg-emerald-400/10 text-emerald-200',
  red: 'border-rose-400/25 bg-rose-400/10 text-rose-200',
  amber: 'border-amber-400/25 bg-amber-400/10 text-amber-200',
  blue: 'border-sky-400/25 bg-sky-400/10 text-sky-200',
  violet: 'border-violet-400/25 bg-violet-400/10 text-violet-200',
  teal: 'border-teal-400/25 bg-teal-400/10 text-teal-200',
  gray: 'border-white/10 bg-white/[0.04] text-slate-400',
}
const dotClasses: Record<string, string> = {
  green: 'bg-emerald-400',
  red: 'bg-rose-400',
  amber: 'bg-amber-400',
  blue: 'bg-sky-400',
  violet: 'bg-violet-400',
  teal: 'bg-teal-400',
  gray: 'bg-slate-500',
}
export type Tone = keyof typeof toneClasses

export function Pill({
  tone = 'gray',
  children,
  pulse,
  dot = true,
  className,
}: {
  tone?: Tone
  children: React.ReactNode
  pulse?: boolean
  dot?: boolean
  className?: string
}) {
  return (
    <span
      className={cx(
        'inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-2 py-0.5 text-[10.5px] font-medium',
        toneClasses[tone],
        className,
      )}
    >
      {dot && <span className={cx('h-1.5 w-1.5 rounded-full', dotClasses[tone], pulse && 'animate-pulse')} />}
      {children}
    </span>
  )
}

export function Bar({
  value,
  max,
  tone = 'violet',
  className,
}: {
  value: number
  max: number
  tone?: 'violet' | 'green' | 'amber' | 'red'
  className?: string
}) {
  const pct = max > 0 ? Math.max(0, Math.min(100, (value / max) * 100)) : 0
  const fill = {
    violet: 'from-violet-500 via-indigo-500 to-sky-400',
    green: 'from-emerald-500 to-teal-400',
    amber: 'from-amber-500 to-orange-400',
    red: 'from-rose-500 to-orange-500',
  }[tone]
  return (
    <div className={cx('h-1.5 w-full overflow-hidden rounded-full bg-white/[0.07]', className)}>
      <div
        className={cx('h-full rounded-full bg-gradient-to-r transition-all duration-700', fill)}
        style={{ width: `${pct}%` }}
      />
    </div>
  )
}

export function Ring({
  value,
  size = 148,
  stroke = 10,
  children,
  tone = 'violet',
}: {
  value: number
  size?: number
  stroke?: number
  children?: React.ReactNode
  tone?: 'violet' | 'green' | 'amber'
}) {
  const id = React.useId().replace(/:/g, '')
  const radius = (size - stroke) / 2
  const circumference = 2 * Math.PI * radius
  const pct = Math.max(0, Math.min(1, value))
  const colors = {
    violet: ['#8b5cf6', '#38bdf8'],
    green: ['#10b981', '#2dd4bf'],
    amber: ['#f59e0b', '#fb7185'],
  }[tone]
  return (
    <div className="relative inline-flex items-center justify-center" style={{ width: size, height: size }}>
      <svg width={size} height={size} className="-rotate-90">
        <defs>
          <linearGradient id={`ring-${id}`} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor={colors[0]} />
            <stop offset="100%" stopColor={colors[1]} />
          </linearGradient>
        </defs>
        <circle cx={size / 2} cy={size / 2} r={radius} stroke="rgba(255,255,255,0.07)" strokeWidth={stroke} fill="none" />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          stroke={`url(#ring-${id})`}
          strokeWidth={stroke}
          strokeLinecap="round"
          fill="none"
          strokeDasharray={circumference}
          strokeDashoffset={circumference * (1 - pct)}
          className="transition-all duration-700"
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">{children}</div>
    </div>
  )
}

export function Switch({
  checked,
  onChange,
  label,
  hint,
  disabled,
}: {
  checked: boolean
  onChange: (value: boolean) => void
  label: string
  hint?: string
  disabled?: boolean
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className={cx(
        'flex w-full items-start justify-between gap-3 rounded-xl border border-white/[0.06] bg-white/[0.02] px-3 py-2.5 text-left transition',
        disabled ? 'opacity-45' : 'hover:border-white/10 hover:bg-white/[0.04]',
      )}
    >
      <span>
        <span className="block text-xs font-medium text-slate-300">{label}</span>
        {hint && <span className="mt-0.5 block text-[10.5px] leading-snug text-slate-600">{hint}</span>}
      </span>
      <span
        className={cx(
          'mt-0.5 flex h-5 w-9 shrink-0 items-center rounded-full border p-0.5 transition',
          checked ? 'border-violet-400/50 bg-violet-500/40' : 'border-white/10 bg-ink-950',
        )}
      >
        <span
          className={cx(
            'h-3.5 w-3.5 rounded-full transition',
            checked ? 'translate-x-4 bg-violet-200' : 'translate-x-0 bg-slate-500',
          )}
        />
      </span>
    </button>
  )
}

export function Spinner({ className }: { className?: string }) {
  return (
    <svg className={cx('animate-spin', className || 'h-4 w-4')} viewBox="0 0 24 24" fill="none">
      <circle cx="12" cy="12" r="10" stroke="currentColor" strokeOpacity=".2" strokeWidth="3" />
      <path d="M22 12a10 10 0 0 0-10-10" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
    </svg>
  )
}

export function Banner({
  kind,
  children,
  onClose,
}: {
  kind: 'ok' | 'err' | 'info' | 'warn'
  children: React.ReactNode
  onClose?: () => void
}) {
  const styles = {
    ok: 'border-emerald-400/25 bg-emerald-400/[0.08] text-emerald-100',
    err: 'border-rose-400/25 bg-rose-400/[0.08] text-rose-100',
    info: 'border-sky-400/25 bg-sky-400/[0.08] text-sky-100',
    warn: 'border-amber-400/25 bg-amber-400/[0.08] text-amber-100',
  }[kind]
  const Icon = kind === 'ok' ? IconCheckCircle : kind === 'err' ? IconAlertCircle : IconInfo
  return (
    <div className={cx('flex items-start gap-2.5 rounded-xl border px-3.5 py-2.5 text-xs leading-relaxed', styles)}>
      <Icon className="mt-0.5 h-4 w-4 shrink-0" />
      <div className="min-w-0 flex-1 break-words">{children}</div>
      {onClose && (
        <button onClick={onClose} className="opacity-60 transition hover:opacity-100" aria-label={pick(common, 'close')}>
          ×
        </button>
      )}
    </div>
  )
}

export function Stat({
  label,
  value,
  hint,
  tone = 'text-slate-100',
  icon,
}: {
  label: string
  value: React.ReactNode
  hint?: React.ReactNode
  tone?: string
  icon?: React.ReactNode
}) {
  return (
    <div className="rounded-xl border border-white/[0.055] bg-white/[0.022] px-3 py-2.5">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[10px] uppercase tracking-[0.12em] text-slate-600">{label}</span>
        {icon && <span className="text-slate-600">{icon}</span>}
      </div>
      <div className={cx('mt-1 text-lg font-semibold tabular-nums', tone)}>{value}</div>
      {hint && <div className="mt-0.5 text-[10.5px] text-slate-600">{hint}</div>}
    </div>
  )
}

export function Skeleton({ className }: { className?: string }) {
  return <div className={cx('skeleton rounded-xl', className)} />
}

export function EmptyState({
  icon,
  title,
  text,
  action,
}: {
  icon: React.ReactNode
  title: string
  text: string
  action?: React.ReactNode
}) {
  return (
    <div className="flex flex-col items-center justify-center gap-3 rounded-2xl border border-dashed border-white/10 bg-white/[0.015] px-8 py-14 text-center">
      <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-white/10 bg-gradient-to-br from-violet-500/20 to-sky-500/15 text-violet-200">
        {icon}
      </div>
      <div className="text-sm font-semibold text-slate-200">{title}</div>
      <p className="max-w-sm text-xs leading-relaxed text-slate-500">{text}</p>
      {action}
    </div>
  )
}

export function Tabs<T extends string>({
  tabs,
  value,
  onChange,
}: {
  tabs: { key: T; label: string; count?: number; tone?: Tone }[]
  value: T
  onChange: (key: T) => void
}) {
  return (
    <div className="flex items-center gap-1 rounded-xl border border-white/[0.06] bg-ink-900/60 p-1">
      {tabs.map((tab) => {
        const active = tab.key === value
        return (
          <button
            key={tab.key}
            onClick={() => onChange(tab.key)}
            className={cx(
              'flex items-center gap-2 rounded-lg px-3 py-1.5 text-xs font-medium transition',
              active
                ? 'bg-white/[0.08] text-white shadow-[0_1px_0_rgba(255,255,255,0.06)_inset]'
                : 'text-slate-500 hover:text-slate-300',
            )}
          >
            {tab.label}
            {tab.count !== undefined && (
              <span
                className={cx(
                  'rounded-full px-1.5 py-0.5 text-[10px] tabular-nums',
                  active ? 'bg-white/10 text-slate-300' : 'bg-white/[0.04] text-slate-600',
                )}
              >
                {tab.count}
              </span>
            )}
          </button>
        )
      })}
    </div>
  )
}

// ------------------------------------------------------------------ format
export function plural(n: number, forms: [string, string, string]): string {
  const abs = Math.abs(n) % 100
  const last = abs % 10
  if (abs > 10 && abs < 20) return forms[2]
  if (last === 1) return forms[0]
  if (last >= 2 && last <= 4) return forms[1]
  return forms[2]
}

export function formatBytes(bytes: number): string {
  if (!bytes) return pick(kit, 'bytesZero')
  const mb = bytes / (1024 * 1024)
  if (mb < 1) return pick(kit, 'bytesKb', { value: Math.round(bytes / 1024) })
  if (mb < 1024) return pick(kit, 'bytesMb', { value: mb.toFixed(1) })
  return pick(kit, 'bytesGb', { value: (mb / 1024).toFixed(2) })
}

export function formatEta(seconds: number | null | undefined): string {
  if (seconds == null || seconds <= 0) return '—'
  const total = Math.round(seconds)
  const hours = Math.floor(total / 3600)
  const minutes = Math.floor((total % 3600) / 60)
  const secs = total % 60
  if (hours > 0) return pick(kit, 'etaHours', { h: hours, m: String(minutes).padStart(2, '0') })
  if (minutes > 0) return pick(kit, 'etaMinutes', { m: minutes, s: String(secs).padStart(2, '0') })
  return pick(kit, 'etaSeconds', { s: secs })
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null) return '—'
  if (seconds < 60) return pick(kit, 'etaSeconds', { s: seconds.toFixed(1) })
  return formatEta(seconds)
}

export function formatDate(value: string | number | null | undefined): string {
  if (!value) return '—'
  const date = typeof value === 'number' ? new Date(value * 1000) : new Date(value)
  if (Number.isNaN(date.getTime())) return String(value)
  return date.toLocaleString(activeLang() === 'en' ? 'en-US' : 'ru-RU', {
    day: '2-digit',
    month: 'short',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function pct(value: number, max: number): number {
  return max > 0 ? Math.max(0, Math.min(100, Math.round((value / max) * 100))) : 0
}

export function statusMeta(status: string): { label: string; tone: Tone; pulse?: boolean } {
  switch (status) {
    case 'translated':
      return { label: pick(kit, 'statusTranslated'), tone: 'green' }
    case 'attention':
      return { label: pick(kit, 'statusAttention'), tone: 'amber' }
    case 'partial':
      return { label: pick(kit, 'statusPartial'), tone: 'blue' }
    case 'stale':
      return { label: pick(kit, 'statusStale'), tone: 'teal' }
    default:
      return { label: pick(kit, 'statusUntranslated'), tone: 'gray' }
  }
}

export function jobStatusMeta(status: string): { label: string; tone: Tone; pulse?: boolean } {
  switch (status) {
    case 'running':
      return { label: pick(kit, 'statusRunning'), tone: 'violet', pulse: true }
    case 'stopping':
      return { label: pick(kit, 'statusStopping'), tone: 'amber', pulse: true }
    case 'done':
      return { label: pick(kit, 'statusDone'), tone: 'green' }
    case 'cancelled':
      return { label: pick(kit, 'statusCancelled'), tone: 'amber' }
    case 'error':
      return { label: pick(kit, 'statusError'), tone: 'red' }
    default:
      return { label: pick(kit, 'statusQueued'), tone: 'gray', pulse: true }
  }
}

// Подписи берутся из kit по ключу: язык определяется во время рендера, а не при
// загрузке модуля. Неизвестный backend-овский kind остаётся как есть — это данные.
const KIND_KEYS: Record<string, string> = {
  translate: 'stageTranslate',
  audit: 'stageAudit',
  fix: 'stageFix',
  memory: 'stageMemory',
}

// Перевод с памятью книги — это два этапа подряд, и на первом модель занята не переводом.
export function jobStage(job: { kind: string; progress?: { stage?: string | null } }): string {
  if (job.kind === 'translate' && job.progress?.stage === 'memory') return pick(kit, 'stageBookMemory')
  const key = KIND_KEYS[job.kind]
  return key ? pick(kit, key) : job.kind
}
