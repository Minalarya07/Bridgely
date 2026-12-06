import type { ReactNode } from 'react'
import { NavLink, Outlet } from 'react-router-dom'
import { useDevicePermissions } from '../lib/useDevicePermissions'
import { GazeIcon, HomeIcon, MicIcon, SignToTextIcon, VideoIcon } from './Icons'

const navItems = [
  { to: '/', label: 'Home', icon: HomeIcon, end: true },
  {
    to: '/sign',
    label: 'Sign',
    icon: SignToTextIcon,
    iconClassName: 'h-8 w-8',
  },
  { to: '/speech', label: 'Speech', icon: MicIcon },
  { to: '/video', label: 'Video', icon: VideoIcon },
  { to: '/gaze', label: 'Gaze', icon: GazeIcon },
] as const

function Wordmark() {
  return (
    <span className="text-[38px] font-bold leading-none tracking-tight">
      Bridgely
    </span>
  )
}

const permissionLabel = {
  checking: 'checking',
  granted: 'ready',
  denied: 'blocked',
  prompt: 'needs permission',
  unavailable: 'not found',
  unsupported: 'unsupported',
} as const

function StatusBar() {
  const { camera, microphone, request } = useDevicePermissions()

  const granted = camera === 'granted' && microphone === 'granted'
  const checking = camera === 'checking' || microphone === 'checking'
  const denied = camera === 'denied' || microphone === 'denied'

  const dot = granted ? 'bg-ready' : denied ? 'bg-red-500' : 'bg-signal-500'
  const message = checking
    ? 'Checking camera & mic permissions…'
    : `Camera ${permissionLabel[camera]} · Mic ${permissionLabel[microphone]}`

  return (
    <footer className="flex h-[62px] items-center border-t border-line bg-canvas px-8">
      <div className="flex items-center gap-3 text-[17px] text-navy">
        <span
          className={`h-3.5 w-3.5 shrink-0 rounded-full ${dot}`}
          aria-hidden="true"
        />
        <span aria-live="polite">{message}</span>
        {!granted && !checking && (
          <button
            type="button"
            onClick={() => void request()}
            className="rounded-full border border-line bg-surface px-3 py-1 text-xs font-semibold text-navy transition-colors hover:border-teal hover:text-teal-dark"
          >
            Retry
          </button>
        )}
      </div>
    </footer>
  )
}

function Sidebar() {
  return (
    <aside className="w-[240px] shrink-0 border-r border-line bg-surface px-3 pt-9">
      <nav aria-label="Modes">
        <ul className="flex flex-col gap-1.5">
          {navItems.map(({ to, label, icon: Icon, ...rest }) => (
            <li key={to}>
              <NavLink
                to={to}
                {...('end' in rest ? { end: rest.end } : {})}
                className={({ isActive }) =>
                  [
                    'flex items-center gap-6 rounded-[14px] px-6 py-[18px] transition-colors',
                    isActive
                      ? 'bg-teal-light text-teal-dark'
                      : 'text-navy hover:bg-canvas',
                  ].join(' ')
                }
              >
                {({ isActive }) => (
                  <>
                    <Icon
                      className={`${
                        'iconClassName' in rest
                          ? rest.iconClassName
                          : 'h-7 w-7'
                      } shrink-0`}
                    />
                    <span
                      className={`text-[19px] ${isActive ? 'font-medium text-[#1e3a34]' : 'font-normal'}`}
                    >
                      {label}
                    </span>
                  </>
                )}
              </NavLink>
            </li>
          ))}
        </ul>
      </nav>
    </aside>
  )
}

export function AppLayout({ children }: { children?: ReactNode }) {
  return (
    <div className="flex h-dvh flex-col overflow-hidden bg-canvas">
      <header className="flex h-24 shrink-0 items-center border-b border-line bg-surface px-8">
        <NavLink to="/" aria-label="Bridgely home">
          <Wordmark />
        </NavLink>
      </header>

      <div className="flex min-h-0 flex-1">
        <Sidebar />
        <main className="min-w-0 flex-1 overflow-hidden">
          {children ?? <Outlet />}
        </main>
      </div>

      <StatusBar />
    </div>
  )
}
