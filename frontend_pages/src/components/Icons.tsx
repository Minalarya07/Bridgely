type IconProps = {
  className?: string
}

const stroke = {
  fill: 'none',
  stroke: 'currentColor',
  strokeLinecap: 'round' as const,
  strokeLinejoin: 'round' as const,
}

/* ---------------------------------------------------------------------------
 * Mode icons — large teal line icons for the Home page cards.
 * ------------------------------------------------------------------------ */

export function SignToTextIcon({ className = 'h-24 w-24' }: IconProps) {
  return (
    <svg viewBox="0 0 100 100" className={className} aria-hidden="true">
      <g {...stroke} strokeWidth="5.6">
        {/* palm: thick U shape with a shorter thumb on the right */}
        <path d="M26 38V68A24 24 0 0 0 74 68V52" />
        {/* three raised fingers */}
        <path d="M38.5 24V58" />
        <path d="M50 18V58" />
        <path d="M61.5 12V58" />
      </g>
    </svg>
  )
}

export function SpeechToTextIcon({ className = 'h-24 w-24' }: IconProps) {
  return (
    <svg viewBox="0 0 96 96" className={className} aria-hidden="true">
      <g {...stroke} strokeWidth="2.6">
        <rect x="37" y="12" width="22" height="44" rx="11" />
        <path d="M28 42v3a20 20 0 0 0 40 0v-3" />
        <path d="M48 65v13M37 78h22" />
      </g>
      <g {...stroke} strokeWidth="2.6">
        <path d="M22 26a30 30 0 0 0 0 20M14 20a42 42 0 0 0 0 32" />
        <path d="M74 26a30 30 0 0 1 0 20M82 20a42 42 0 0 1 0 32" />
      </g>
    </svg>
  )
}

export function TextToSignIcon({ className = 'h-24 w-24' }: IconProps) {
  return (
    <svg viewBox="0 0 96 96" className={className} aria-hidden="true">
      <g {...stroke} strokeWidth="2.6">
        <path d="M20 24h52M20 42h38M20 60h30" />
        <path d="M52 60h24M68 52l8 8-8 8" />
      </g>
    </svg>
  )
}

export function EyeKeyboardIcon({ className = 'h-24 w-24' }: IconProps) {
  return (
    <svg viewBox="0 0 96 96" className={className} aria-hidden="true">
      <g {...stroke} strokeWidth="2.6">
        <path d="M12 50s14-20 36-20 36 20 36 20-14 20-36 20S12 50 12 50Z" />
        <circle cx="48" cy="50" r="9" />
        <path d="M48 12v8M26 18l4 7M70 18l-4 7M12 32l7 4M84 32l-7 4" />
      </g>
    </svg>
  )
}

/* ---------------------------------------------------------------------------
 * Sidebar icons — smaller, same stroke family.
 * ------------------------------------------------------------------------ */

export function HomeIcon({ className = 'h-7 w-7' }: IconProps) {
  return (
    <svg viewBox="0 0 28 28" className={className} aria-hidden="true">
      <g {...stroke} strokeWidth="1.9">
        <path d="M3.5 12.5 14 4l10.5 8.5" />
        <path d="M6 11.5V23a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1V11.5" />
        <path d="M11.5 24v-8h5v8" />
      </g>
    </svg>
  )
}

export function PencilIcon({ className = 'h-7 w-7' }: IconProps) {
  return (
    <svg viewBox="0 0 28 28" className={className} aria-hidden="true">
      <g {...stroke} strokeWidth="1.9">
        <path d="M3 25h22" />
        <path d="m18.6 4.4 5 5L9.5 23.5 3.5 24.5l1-6Z" />
        <path d="m16.5 6.5 5 5" />
      </g>
    </svg>
  )
}

export function MicIcon({ className = 'h-7 w-7' }: IconProps) {
  return (
    <svg viewBox="0 0 28 28" className={className} aria-hidden="true">
      <g {...stroke} strokeWidth="1.9">
        <rect x="10.5" y="2.5" width="7" height="14" rx="3.5" />
        <path d="M6 12v2a8 8 0 0 0 16 0v-2" />
        <path d="M14 22v4M10 26h8" />
        <path d="M10 25.5v-4" />
      </g>
    </svg>
  )
}

export function VideoIcon({ className = 'h-7 w-7' }: IconProps) {
  return (
    <svg viewBox="0 0 28 28" className={className} aria-hidden="true">
      <g {...stroke} strokeWidth="1.9">
        <rect x="2.5" y="7" width="15" height="14" rx="2.5" />
        <path d="m17.5 13 8-4.5v11l-8-4.5" />
      </g>
    </svg>
  )
}

export function GazeIcon({ className = 'h-7 w-7' }: IconProps) {
  return (
    <svg viewBox="0 0 28 28" className={className} aria-hidden="true">
      <g {...stroke} strokeWidth="1.9">
        <path d="M1.5 14S6.5 5.5 14 5.5 26.5 14 26.5 14 21.5 22.5 14 22.5 1.5 14 1.5 14Z" />
        <circle cx="14" cy="14" r="4.25" />
      </g>
    </svg>
  )
}
