import { useId } from 'react'

type LogoProps = {
  className?: string
  /** Show the BRIDGELY wordmark under the mark (full app icon). */
  withWordmark?: boolean
  title?: string
}

/**
 * Bridgely app logo, redrawn as SVG from the supplied artwork:
 * a navy rounded square, a white "B" that grows into an arch, a teal arch,
 * an ear, a signing hand and small teal rays. Wordmark optional.
 *
 * Without the wordmark the mark is centred vertically, so it reads well at
 * small sizes next to the "Bridgely" text in the header.
 */
export function Logo({
  className = 'h-12 w-12',
  withWordmark = false,
  title = 'Bridgely',
}: LogoProps) {
  const tileId = `bridgely-tile-${useId()}`

  return (
    <svg
      viewBox="0 0 512 512"
      className={className}
      role="img"
      aria-label={title}
    >
      <defs>
        <linearGradient id={tileId} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#0e2350" />
          <stop offset="100%" stopColor="#0a1a3f" />
        </linearGradient>
      </defs>

      <rect x="8" y="8" width="496" height="496" rx="118" fill={`url(#${tileId})`} />

      <g transform={withWordmark ? undefined : 'translate(0 52)'}>
        {/* teal rays + dots above the arch */}
        <g stroke="#3aa79b" strokeWidth="11" strokeLinecap="round" fill="none">
          <path d="M286 133l-12-17" />
          <path d="M327 120v-20" />
          <path d="M368 133l12-17" />
        </g>
        <g fill="#3aa79b">
          <circle cx="222" cy="183" r="7" />
          <circle cx="235" cy="157" r="7" />
          <circle cx="256" cy="142" r="7" />
          <circle cx="392" cy="152" r="7" />
          <circle cx="408" cy="176" r="7" />
        </g>

        {/* white arch flowing out of the B */}
        <path
          d="M240 206c34-62 92-80 164-70"
          fill="none"
          stroke="#ffffff"
          strokeWidth="17"
          strokeLinecap="round"
        />

        {/* the B */}
        <path
          d="M126 214Q126 204 138 204H196C224 204 240 214 240 229C240 244 226 253 202 255C231 257 249 269 249 288C249 310 230 324 196 324H150Q126 324 126 300Z"
          fill="none"
          stroke="#ffffff"
          strokeWidth="16"
          strokeLinejoin="round"
        />
        {/* small loop inside the B */}
        <path
          d="M146 256c-4-14 12-22 26-14 12 6 22 14 32 24-14 6-30 3-40-5"
          fill="none"
          stroke="#ffffff"
          strokeWidth="13"
          strokeLinecap="round"
        />

        {/* teal arch sweeping under the ear and the hand */}
        <path
          d="M264 272C278 198 322 172 352 202C384 234 388 292 414 310C438 326 466 306 478 282"
          fill="none"
          stroke="#2e9e93"
          strokeWidth="19"
          strokeLinecap="round"
        />

        {/* ear */}
        <path
          d="M302 230c-6-26 14-42 34-36 18 6 24 24 14 42-8 14-22 22-26 34-3 10-16 12-20 2"
          fill="none"
          stroke="#ffffff"
          strokeWidth="14"
          strokeLinecap="round"
        />
        <path
          d="M318 224c4-18 24-16 26 0 2 12-8 16-14 20-4 4-2 10 4 12"
          fill="none"
          stroke="#2e9e93"
          strokeWidth="9"
          strokeLinecap="round"
        />
        <path
          d="M306 254c-8-2-8-14 0-12"
          fill="none"
          stroke="#2e9e93"
          strokeWidth="8"
          strokeLinecap="round"
        />

        {/* signing hand */}
        <g fill="none" stroke="#2e9e93" strokeWidth="14" strokeLinecap="round">
          <path d="M372 268c-6 16 10 26 22 16 12-10 20-32 28-46" />
          <path d="M398 246l22-38M416 252l24-38M430 266l22-32" />
          <path d="M352 280c4 12 10 20 12 30" />
        </g>
      </g>

      {withWordmark && (
        <text
          x="256"
          y="398"
          textAnchor="middle"
          fontFamily="Poppins, sans-serif"
          fontSize="46"
          fontWeight="500"
          letterSpacing="9"
          fill="#dff2ef"
        >
          BRIDGELY
        </text>
      )}
    </svg>
  )
}
