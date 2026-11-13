import React from 'react'

type Props = React.SVGProps<SVGSVGElement>

function Svg({ children, ...props }: Props & { children: React.ReactNode }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.8}
      strokeLinecap="round"
      strokeLinejoin="round"
      width="16"
      height="16"
      {...props}
    >
      {children}
    </svg>
  )
}

export const IconBook = (p: Props) => (
  <Svg {...p}><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20M4 19.5A2.5 2.5 0 0 0 6.5 22H20V2H6.5A2.5 2.5 0 0 0 4 4.5v15z" /></Svg>
)
export const IconPlay = (p: Props) => (
  <Svg {...p}><path d="M8 5.5v13l11-6.5-11-6.5z" fill="currentColor" stroke="none" /></Svg>
)
export const IconStop = (p: Props) => (
  <Svg {...p}><rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor" stroke="none" /></Svg>
)
export const IconRefresh = (p: Props) => (
  <Svg {...p}><path d="M20 11a8 8 0 0 0-14.2-4.6L4 8M4 4v4h4M4 13a8 8 0 0 0 14.2 4.6L20 16M20 20v-4h-4" /></Svg>
)
export const IconSearch = (p: Props) => (
  <Svg {...p}><circle cx="11" cy="11" r="7" /><path d="m20 20-3.5-3.5" /></Svg>
)
export const IconSparkles = (p: Props) => (
  <Svg {...p}><path d="M12 3l1.8 4.7L18.5 9.5l-4.7 1.8L12 16l-1.8-4.7L5.5 9.5l4.7-1.8L12 3z" /><path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8L19 15z" /></Svg>
)
export const IconShield = (p: Props) => (
  <Svg {...p}><path d="M12 3l7 3v6c0 4.2-2.9 7.6-7 9-4.1-1.4-7-4.8-7-9V6l7-3z" /><path d="m9 12 2 2 4-4" /></Svg>
)
export const IconBrain = (p: Props) => (
  <Svg {...p}><path d="M12 3a3 3 0 0 0-3 3 3 3 0 0 0-2 5.2V13a3 3 0 0 0 2 4.8A3 3 0 0 0 12 21V3z" /><path d="M12 3a3 3 0 0 1 3 3 3 3 0 0 1 2 5.2V13a3 3 0 0 1-2 4.8A3 3 0 0 1 12 21" /></Svg>
)
export const IconCpu = (p: Props) => (
  <Svg {...p}><rect x="6" y="6" width="12" height="12" rx="2" /><rect x="9" y="9" width="6" height="6" rx="1" /><path d="M9 2v2M15 2v2M9 20v2M15 20v2M2 9h2M2 15h2M20 9h2M20 15h2" /></Svg>
)
export const IconChevronRight = (p: Props) => (
  <Svg {...p}><path d="m9 6 6 6-6 6" /></Svg>
)
export const IconChevronDown = (p: Props) => (
  <Svg {...p}><path d="m6 9 6 6 6-6" /></Svg>
)
export const IconArrowLeft = (p: Props) => (
  <Svg {...p}><path d="M19 12H5M11 18l-6-6 6-6" /></Svg>
)
export const IconFolder = (p: Props) => (
  <Svg {...p}><path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7z" /></Svg>
)
export const IconPlus = (p: Props) => (
  <Svg {...p}><path d="M12 5v14M5 12h14" /></Svg>
)
export const IconCheck = (p: Props) => (
  <Svg {...p}><path d="m5 12 4.5 4.5L19 7" /></Svg>
)
export const IconX = (p: Props) => (
  <Svg {...p}><path d="M18 6 6 18M6 6l12 12" /></Svg>
)
export const IconAlert = (p: Props) => (
  <Svg {...p}><path d="M12 4 2.8 20h18.4L12 4z" /><path d="M12 10v4M12 17.2v.2" /></Svg>
)
export const IconAlertCircle = (p: Props) => (
  <Svg {...p}><circle cx="12" cy="12" r="9" /><path d="M12 8v5M12 16.2v.2" /></Svg>
)
export const IconCheckCircle = (p: Props) => (
  <Svg {...p}><circle cx="12" cy="12" r="9" /><path d="m8 12 2.5 2.5L16 9" /></Svg>
)
export const IconInfo = (p: Props) => (
  <Svg {...p}><circle cx="12" cy="12" r="9" /><path d="M12 11v5M12 7.8v.2" /></Svg>
)
export const IconClock = (p: Props) => (
  <Svg {...p}><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3 2" /></Svg>
)
export const IconZap = (p: Props) => (
  <Svg {...p}><path d="M13 2 4 14h6l-1 8 9-12h-6l1-8z" /></Svg>
)
export const IconFile = (p: Props) => (
  <Svg {...p}><path d="M6 2h8l4 4v16H6V2z" /><path d="M14 2v4h4M9 13h6M9 17h6" /></Svg>
)
export const IconLayers = (p: Props) => (
  <Svg {...p}><path d="m12 3 9 5-9 5-9-5 9-5z" /><path d="m3 13 9 5 9-5M3 17l9 5 9-5" /></Svg>
)
export const IconType = (p: Props) => (
  <Svg {...p}><path d="M4 5h16M12 5v15M8 20h8" /></Svg>
)
export const IconSettings = (p: Props) => (
  <Svg {...p}><circle cx="12" cy="12" r="3" /><path d="M19.4 15a1.7 1.7 0 0 0 .34 1.87l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06A1.7 1.7 0 0 0 15 19.4a1.7 1.7 0 0 0-1 .6 1.7 1.7 0 0 0-.4 1.1V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.87.34l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06A1.7 1.7 0 0 0 4.6 15a1.7 1.7 0 0 0-.6-1 1.7 1.7 0 0 0-1.1-.4H3a2 2 0 1 1 0-4h.1A1.7 1.7 0 0 0 4.6 8.5a1.7 1.7 0 0 0-.34-1.87l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06A1.7 1.7 0 0 0 9 4.6h.1A1.7 1.7 0 0 0 10 3.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.87-.34l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06A1.7 1.7 0 0 0 19.4 9v.1a1.7 1.7 0 0 0 1.5 1h.1a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z" /></Svg>
)
export const IconWand = (p: Props) => (
  <Svg {...p}><path d="m15 4 5 5L8 21H3v-5L15 4z" /><path d="m13 6 5 5M6 14l4 4" /></Svg>
)
export const IconActivity = (p: Props) => (
  <Svg {...p}><path d="M3 12h4l3 8 4-16 3 8h4" /></Svg>
)
export const IconDatabase = (p: Props) => (
  <Svg {...p}><ellipse cx="12" cy="5" rx="8" ry="3" /><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5" /><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3" /></Svg>
)
export const IconGlobe = (p: Props) => (
  <Svg {...p}><circle cx="12" cy="12" r="9" /><path d="M3 12h18M12 3c2.5 2.6 3.8 5.7 3.8 9S14.5 18.4 12 21c-2.5-2.6-3.8-5.7-3.8-9S9.5 5.6 12 3z" /></Svg>
)
export const IconGauge = (p: Props) => (
  <Svg {...p}><path d="M20.5 15a9 9 0 1 0-17 0" /><path d="m12 13 4-4" /><circle cx="12" cy="14" r="1.6" fill="currentColor" stroke="none" /></Svg>
)
export const IconCopy = (p: Props) => (
  <Svg {...p}><rect x="9" y="9" width="12" height="12" rx="2" /><path d="M5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1" /></Svg>
)
export const IconList = (p: Props) => (
  <Svg {...p}><path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01" /></Svg>
)
export const IconDownload = (p: Props) => (
  <Svg {...p}><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M7 10l5 5 5-5M12 15V3" /></Svg>
)
export const IconServer = (p: Props) => (
  <Svg {...p}><rect x="3" y="4" width="18" height="7" rx="2" /><rect x="3" y="13" width="18" height="7" rx="2" /><path d="M7 7.5h.01M7 16.5h.01" /></Svg>
)
