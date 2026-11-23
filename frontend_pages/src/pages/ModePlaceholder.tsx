type ModePlaceholderProps = {
  title: string
  subtitle: string
}

/** Temporary shell for the pages we have not designed together yet. */
export function ModePlaceholder({ title, subtitle }: ModePlaceholderProps) {
  return (
    <div className="px-11 pb-16 pt-12">
      <h1 className="text-[36px] font-semibold leading-tight tracking-tight text-navy">
        {title}
      </h1>
      <p className="mt-3 text-[19px] text-muted">{subtitle}</p>
      <div className="mt-11 flex h-[316px] items-center justify-center rounded-2xl border border-dashed border-line bg-surface text-[19px] text-muted">
        Page design coming next
      </div>
    </div>
  )
}
