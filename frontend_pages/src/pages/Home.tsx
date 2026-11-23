import { Link } from 'react-router-dom'
import {
  EyeKeyboardIcon,
  SignToTextIcon,
  SpeechToTextIcon,
  TextToSignIcon,
} from '../components/Icons'

const modes = [
  {
    to: '/sign',
    title: 'Sign to text',
    subtitle: 'Camera',
    icon: SignToTextIcon,
  },
  {
    to: '/speech',
    title: 'Speech to text',
    subtitle: 'Microphone',
    icon: SpeechToTextIcon,
  },
  {
    to: '/video',
    title: 'Text to sign',
    subtitle: 'Typed text',
    icon: TextToSignIcon,
  },
  {
    to: '/gaze',
    title: 'Eye keyboard',
    subtitle: 'Gaze',
    icon: EyeKeyboardIcon,
  },
] as const

export function Home() {
  return (
    <div className="px-11 pb-16 pt-12">
      <h1 className="text-[36px] font-semibold leading-tight tracking-tight text-navy">
        How do you want to communicate?
      </h1>

      <div className="mt-11 grid grid-cols-1 gap-6 sm:grid-cols-2 xl:grid-cols-4">
        {modes.map(({ to, title, subtitle, icon: Icon }) => (
          <Link
            key={to}
            to={to}
            className="flex h-[316px] flex-col items-center rounded-2xl bg-surface px-4 pt-10 text-center shadow-[0_2px_8px_rgba(16,24,40,0.05),0_12px_28px_rgba(16,24,40,0.05)] transition-all duration-200 hover:-translate-y-1 hover:shadow-[0_4px_12px_rgba(16,24,40,0.07),0_18px_40px_rgba(16,24,40,0.08)] focus-visible:outline-teal"
          >
            <Icon className="h-[104px] w-[104px] text-teal" />
            <h2 className="mt-9 whitespace-nowrap text-[24px] font-semibold leading-tight tracking-tight text-navy">
              {title}
            </h2>
            <p className="mt-1.5 text-[22px] font-normal text-muted">{subtitle}</p>
          </Link>
        ))}
      </div>
    </div>
  )
}
