const API_BASE = (
  import.meta.env.VITE_SIGN_API_URL ?? ''
).replace(/\/$/, '')

export type PlanSegment = {
  text: string
  category: 'word' | 'letter' | 'sentence'
  video_path: string
}

export type SignPlan = {
  text: string
  normalized: string
  mode: string
  segments: PlanSegment[]
  skipped: string[]
}

async function errorMessage(response: Response) {
  try {
    const body = (await response.json()) as { detail?: string }
    return body.detail ?? `Request failed (${response.status})`
  } catch {
    return `Request failed (${response.status})`
  }
}

export async function createSignPlan(text: string): Promise<SignPlan> {
  const response = await fetch(`${API_BASE}/api/plan`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
  })

  if (!response.ok) throw new Error(await errorMessage(response))
  return (await response.json()) as SignPlan
}

export function signVideoUrl(text: string) {
  return `${API_BASE}/api/sign?text=${encodeURIComponent(text)}`
}
