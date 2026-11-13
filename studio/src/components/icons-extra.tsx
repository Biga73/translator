import React from 'react'

type Props = React.SVGProps<SVGSVGElement>

export const IconPause = (p: Props) => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" width="16" height="16" {...p}>
    <path d="M9 6v12M15 6v12" />
  </svg>
)

export const IconStopCircle = (p: Props) => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" width="16" height="16" {...p}>
    <circle cx="12" cy="12" r="9" />
    <rect x="9" y="9" width="6" height="6" rx="1" fill="currentColor" stroke="none" />
  </svg>
)

export const IconFilter = (p: Props) => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" width="16" height="16" {...p}>
    <path d="M3 5h18l-7 8v6l-4 2v-8L3 5z" />
  </svg>
)

export const IconQuote = (p: Props) => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.6} strokeLinecap="round" width="16" height="16" {...p}>
    <path d="M7 7h4v4H7zM13 7h4v4h-4z" />
    <path d="M7 11c0 3-1 4-3 5M13 11c0 3-1 4-3 5" />
  </svg>
)

export const IconUser = (p: Props) => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" width="16" height="16" {...p}>
    <circle cx="12" cy="8" r="4" />
    <path d="M4 21c0-4 3.6-6.5 8-6.5s8 2.5 8 6.5" />
  </svg>
)
