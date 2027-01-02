import type { ReactNode } from 'react'

export interface StudioIconProps {
  size?: number
  className?: string
}

function IconBase({ size = 16, className, children }: StudioIconProps & { children: ReactNode }) {
  return (
    <svg
      aria-hidden="true"
      className={className}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.75"
      strokeLinecap="round"
      strokeLinejoin="round"
      focusable="false"
    >
      {children}
    </svg>
  )
}

export function IconSun(props: StudioIconProps) {
  return <IconBase {...props}><circle cx="12" cy="12" r="4" /><path d="M12 2.5v2M12 19.5v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2.5 12h2m15 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42" /></IconBase>
}

export function IconMoon(props: StudioIconProps) {
  return <IconBase {...props}><path d="M20.2 15.2A8.7 8.7 0 0 1 8.8 3.8 8.8 8.8 0 1 0 20.2 15.2Z" /></IconBase>
}

export function IconSliders(props: StudioIconProps) {
  return <IconBase {...props}><path d="M4 6h7m4 0h5M4 12h2m4 0h10M4 18h9m4 0h3" /><circle cx="13" cy="6" r="2" /><circle cx="8" cy="12" r="2" /><circle cx="15" cy="18" r="2" /></IconBase>
}

export function IconUpload(props: StudioIconProps) {
  return <IconBase {...props}><path d="M12 15V3m-4 4 4-4 4 4M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4" /></IconBase>
}

export function IconFolder(props: StudioIconProps) {
  return <IconBase {...props}><path d="M3 6.5A1.5 1.5 0 0 1 4.5 5H10l2 2h7.5A1.5 1.5 0 0 1 21 8.5v9a1.5 1.5 0 0 1-1.5 1.5h-15A1.5 1.5 0 0 1 3 17.5Z" /></IconBase>
}

export function IconGpu(props: StudioIconProps) {
  return <IconBase {...props}><rect x="5" y="5" width="14" height="14" rx="2" /><path d="M8 9h8v6H8zM8 2.5V5m4-2.5V5m4-2.5V5M8 19v2.5m4-2.5v2.5m4-2.5v2.5M2.5 8H5m-2.5 4H5m-2.5 4H5M19 8h2.5M19 12h2.5M19 16h2.5" /></IconBase>
}

export function IconCpu(props: StudioIconProps) {
  return <IconBase {...props}><rect x="6" y="6" width="12" height="12" rx="2" /><path d="M9 9h6v6H9zM9 2.5V6m6-3.5V6M9 18v3.5m6-3.5v3.5M2.5 9H6m-3.5 6H6M18 9h3.5M18 15h3.5" /></IconBase>
}

export function IconLayers(props: StudioIconProps) {
  return <IconBase {...props}><path d="m12 3 9 5-9 5-9-5 9-5Z" /><path d="m3 12 9 5 9-5M3 16l9 5 9-5" /></IconBase>
}

export function IconPlay(props: StudioIconProps) {
  return <IconBase {...props}><path d="m8 5 11 7-11 7Z" /></IconBase>
}

export function IconPause(props: StudioIconProps) {
  return <IconBase {...props}><path d="M8 5v14M16 5v14" /></IconBase>
}

export function IconStepBack(props: StudioIconProps) {
  return <IconBase {...props}><path d="M6 5v14m12-14L8 12l10 7Z" /></IconBase>
}

export function IconStepForward(props: StudioIconProps) {
  return <IconBase {...props}><path d="M18 5v14M6 5l10 7-10 7Z" /></IconBase>
}

export function IconSpark(props: StudioIconProps) {
  return <IconBase {...props}><path d="m12 3 1.6 5.4L19 10l-5.4 1.6L12 17l-1.6-5.4L5 10l5.4-1.6L12 3Z" /><path d="m19 15 .7 2.3L22 18l-2.3.7L19 21l-.7-2.3L16 18l2.3-.7Z" /></IconBase>
}

export function IconBolt(props: StudioIconProps) {
  return <IconBase {...props}><path d="M13.5 2.5 5 13h6l-.5 8.5L19 11h-6Z" /></IconBase>
}

export function IconSplit(props: StudioIconProps) {
  return <IconBase {...props}><path d="M12 3v6m0 0-5-5m5 5 5-5M12 9v6m0 0-5 5m5-5 5 5" /><circle cx="12" cy="3" r="1.5" /><circle cx="12" cy="21" r="1.5" /></IconBase>
}

export function IconCheck(props: StudioIconProps) {
  return <IconBase {...props}><path d="m5 12 4.5 4.5L19 7" /></IconBase>
}

export function IconAlert(props: StudioIconProps) {
  return <IconBase {...props}><path d="m10.3 4.4-7.5 13A1.8 1.8 0 0 0 4.4 20h15.2a1.8 1.8 0 0 0 1.6-2.6l-7.5-13a2 2 0 0 0-3.4 0Z" /><path d="M12 9v4m0 3h.01" /></IconBase>
}

export function IconRefresh(props: StudioIconProps) {
  return <IconBase {...props}><path d="M20 7v5h-5M4 17v-5h5" /><path d="M5.5 9A7 7 0 0 1 18 6.5L20 12M4 12l2 5.5A7 7 0 0 0 18.5 15" /></IconBase>
}

export function IconDownload(props: StudioIconProps) {
  return <IconBase {...props}><path d="M12 3v12m-4-4 4 4 4-4M4 17v3h16v-3" /></IconBase>
}

export function IconTrash(props: StudioIconProps) {
  return <IconBase {...props}><path d="M4 7h16M10 11v6m4-6v6M6 7l1 14h10l1-14M9 7V4h6v3" /></IconBase>
}

export function IconX(props: StudioIconProps) {
  return <IconBase {...props}><path d="m6 6 12 12M18 6 6 18" /></IconBase>
}

export function IconChevronDown(props: StudioIconProps) {
  return <IconBase {...props}><path d="m6 9 6 6 6-6" /></IconBase>
}

export function IconFilm(props: StudioIconProps) {
  return <IconBase {...props}><rect x="3" y="4" width="18" height="16" rx="2" /><path d="M7 4v16m10-16v16M3 8h4m-4 8h4m10-8h4m-4 8h4" /></IconBase>
}

export function IconSubtitles(props: StudioIconProps) {
  return <IconBase {...props}><rect x="3" y="5" width="18" height="14" rx="2" /><path d="M7 11h4m2 0h4m-10 4h3m3 0h4" /></IconBase>
}

export function IconWand(props: StudioIconProps) {
  return <IconBase {...props}><path d="m4 20 12-12m-9 9 2 2m8-16 .6 2.4L20 6l-2.4.6L17 9l-.6-2.4L14 6l2.4-.6ZM7 3l.5 2L9.5 5.5 7.5 6 7 8l-.5-2L4.5 5.5 6.5 5Z" /></IconBase>
}

export function IconShield(props: StudioIconProps) {
  return <IconBase {...props}><path d="M12 3 20 6v5c0 5-3.3 8.4-8 10-4.7-1.6-8-5-8-10V6Z" /><path d="m8.5 12 2.3 2.3 4.7-4.8" /></IconBase>
}

export function IconQueue(props: StudioIconProps) {
  return <IconBase {...props}><path d="M9 5h11M9 12h11M9 19h11" /><circle cx="4.5" cy="5" r="1" /><circle cx="4.5" cy="12" r="1" /><circle cx="4.5" cy="19" r="1" /></IconBase>
}

export function IconScan(props: StudioIconProps) {
  return <IconBase {...props}><path d="M4 8V5a1 1 0 0 1 1-1h3m8 0h3a1 1 0 0 1 1 1v3m0 8v3a1 1 0 0 1-1 1h-3m-8 0H5a1 1 0 0 1-1-1v-3M4 12h16" /></IconBase>
}

export function IconStudio(props: StudioIconProps) {
  return <IconBase {...props}><rect x="3" y="4" width="18" height="16" rx="2" /><path d="M8 4v16m8-16v16M3 9h5m-5 6h5m8-6h5m-5 6h5" /></IconBase>
}

export function IconSettings(props: StudioIconProps) {
  return <IconBase {...props}><circle cx="12" cy="12" r="3" /><path d="M12 2.5a1.5 1.5 0 0 1 1.5 1.5v.8a7.4 7.4 0 0 1 2 .8l.6-.6a1.5 1.5 0 0 1 2.1 0l.8.8a1.5 1.5 0 0 1 0 2.1l-.6.6a7.4 7.4 0 0 1 .8 2h.8a1.5 1.5 0 0 1 1.5 1.5v0a1.5 1.5 0 0 1-1.5 1.5h-.8a7.4 7.4 0 0 1-.8 2l.6.6a1.5 1.5 0 0 1 0 2.1l-.8.8a1.5 1.5 0 0 1-2.1 0l-.6-.6a7.4 7.4 0 0 1-2 .8v.8a1.5 1.5 0 0 1-1.5 1.5v0a1.5 1.5 0 0 1-1.5-1.5v-.8a7.4 7.4 0 0 1-2-.8l-.6.6a1.5 1.5 0 0 1-2.1 0l-.8-.8a1.5 1.5 0 0 1 0-2.1l.6-.6a7.4 7.4 0 0 1-.8-2H4a1.5 1.5 0 0 1-1.5-1.5v0A1.5 1.5 0 0 1 4 10.5h.8a7.4 7.4 0 0 1 .8-2L5 7.9a1.5 1.5 0 0 1 0-2.1l.8-.8a1.5 1.5 0 0 1 2.1 0l.6.6a7.4 7.4 0 0 1 2-.8V4A1.5 1.5 0 0 1 12 2.5Z" /></IconBase>
}

export function IconLink(props: StudioIconProps) {
  return <IconBase {...props}><path d="M10 13.5 14 9.5" /><path d="M8 16H6a4 4 0 0 1 0-8h4m4 0h4a4 4 0 0 1 0 8h-4" /></IconBase>
}

export function IconTerminal(props: StudioIconProps) {
  return <IconBase {...props}><rect x="3" y="4" width="18" height="16" rx="2.5" /><path d="m7.5 9.5 2.5 2.5-2.5 2.5M12.5 15h4" /></IconBase>
}
