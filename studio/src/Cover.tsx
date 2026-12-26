import { useEffect, useState } from 'react'
import { coverUrl } from './api'
import { cx } from './ui'

const SIZES = {
  sm: { w: 44, h: 62, text: 'text-[11px]' },
  md: { w: 58, h: 82, text: 'text-xs' },
  lg: { w: 92, h: 132, text: 'text-lg' },
  xl: { w: 118, h: 170, text: 'text-2xl' },
}

const PALETTES = [
  'from-violet-500/50 via-indigo-500/30 to-sky-500/20 text-violet-100',
  'from-sky-500/45 via-cyan-500/25 to-teal-500/20 text-sky-100',
  'from-amber-500/40 via-orange-500/25 to-rose-500/20 text-amber-100',
  'from-emerald-500/40 via-teal-500/25 to-cyan-500/20 text-emerald-100',
  'from-rose-500/40 via-fuchsia-500/25 to-violet-500/20 text-rose-100',
]

function initials(title: string): string {
  const words = title.replace(/[^\p{L}\p{N}\s]/gu, ' ').split(/\s+/).filter(Boolean)
  if (!words.length) return 'BK'
  if (words.length === 1) return words[0].slice(0, 2).toUpperCase()
  return (words[0][0] + words[1][0]).toUpperCase()
}

function palette(id: string): string {
  let hash = 0
  for (let i = 0; i < id.length; i += 1) hash = (hash * 31 + id.charCodeAt(i)) >>> 0
  return PALETTES[hash % PALETTES.length]
}

export function Cover({
  id,
  tag,
  title,
  size = 'md',
  className,
  rounded = 'rounded-lg',
}: {
  id: string
  tag?: string
  title: string
  size?: keyof typeof SIZES
  className?: string
  rounded?: string
}) {
  const [broken, setBroken] = useState(false)
  const dims = SIZES[size]

  useEffect(() => {
    setBroken(false)
  }, [id, tag])

  return (
    <div
      className={cx(
        'relative shrink-0 overflow-hidden border border-white/10 bg-ink-750 shadow-[0_10px_24px_-14px_rgba(0,0,0,0.9)]',
        rounded,
        className,
      )}
      style={{ width: dims.w, height: dims.h }}
    >
      {!broken ? (
        <img
          src={coverUrl(id)}
          alt=""
          loading="lazy"
          decoding="async"
          className="h-full w-full object-cover"
          onError={() => setBroken(true)}
          draggable={false}
        />
      ) : (
        <div
          className={cx(
            'flex h-full w-full flex-col items-center justify-center gap-1 bg-gradient-to-br',
            palette(id),
          )}
        >
          <span className={cx('font-semibold tracking-wide', dims.text)}>{initials(title)}</span>
          <span className="h-px w-5 bg-current opacity-30" />
        </div>
      )}
      <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-black/35 via-transparent to-white/[0.04]" />
    </div>
  )
}
