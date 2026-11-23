// A compact common-English vocabulary. The frequency score is intentionally
// simple and explainable; it can later be replaced by a larger wordfreq file
// or a backend language model without changing the keyboard UI.
const commonWords: Array<[string, number]> = [
  ['the', 100], ['to', 98], ['and', 97], ['a', 96], ['of', 95], ['you', 94],
  ['i', 93], ['in', 92], ['is', 91], ['for', 90], ['hello', 89], ['thank', 88],
  ['thanks', 87], ['please', 86], ['help', 85], ['here', 84], ['how', 83],
  ['are', 82], ['what', 81], ['where', 80], ['when', 79], ['why', 78],
  ['good', 77], ['morning', 76], ['afternoon', 75], ['night', 74],
  ['yes', 73], ['no', 72], ['not', 71], ['can', 70], ['want', 69],
  ['need', 68], ['like', 67], ['love', 66], ['meet', 65], ['nice', 64],
  ['name', 63], ['my', 62], ['your', 61], ['please', 60], ['sorry', 59],
  ['welcome', 58], ['again', 57], ['understand', 56], ['understood', 55],
  ['sign', 54], ['speak', 53], ['text', 52], ['write', 51], ['read', 50],
  ['today', 49], ['tomorrow', 48], ['friend', 47], ['family', 46],
  ['home', 45], ['water', 44], ['food', 43], ['come', 42], ['go', 41],
  ['have', 40], ['do', 39], ['does', 38], ['will', 37], ['can', 36],
  ['me', 35], ['we', 34], ['they', 33], ['this', 32], ['that', 31],
  ['there', 30], ['with', 29], ['from', 28], ['on', 27], ['at', 26],
]

const nextWords: Record<string, string[]> = {
  hello: ['thank', 'there', 'how', 'my'],
  thank: ['you'],
  thanks: ['you'],
  nice: ['to', 'meet'],
  good: ['morning', 'afternoon', 'night'],
  how: ['are', 'is'],
  what: ['is', 'do', 'can'],
  where: ['is', 'are', 'do'],
  when: ['can', 'will', 'is'],
  i: ['am', 'can', 'want', 'need', 'like'],
  my: ['name', 'friend', 'family'],
  your: ['name', 'turn'],
  can: ['you', 'i', 'help'],
  please: ['help', 'repeat'],
  see: ['you', 'later'],
  meet: ['you'],
}

const entries = commonWords.map(([word, frequency]) => ({ word, frequency }))
const commonWordSet = new Set(entries.map(({ word }) => word))
const remoteCache = new Map<string, string[]>()

function distance(left: string, right: string): number {
  const row = Array.from({ length: right.length + 1 }, (_, index) => index)

  for (let i = 1; i <= left.length; i += 1) {
    let diagonal = row[0]
    row[0] = i
    for (let j = 1; j <= right.length; j += 1) {
      const above = row[j]
      row[j] = Math.min(
        row[j] + 1,
        row[j - 1] + 1,
        diagonal + (left[i - 1] === right[j - 1] ? 0 : 1),
      )
      diagonal = above
    }
  }

  return row[right.length]
}

/**
 * Suggest the current word, not the entire sentence:
 * 1. prefix matches get the strongest score;
 * 2. likely next words are offered after a completed word;
 * 3. close spellings are included for typo tolerance;
 * 4. common-word frequency breaks ties.
 */
export function getWordSuggestions(value: string, limit = 3): string[] {
  const normalized = value.toLowerCase()
  const words = normalized.split(/\s+/).filter(Boolean)
  const current = normalized.endsWith(' ') ? '' : (words.at(-1) ?? '')
  const previous = normalized.endsWith(' ') ? (words.at(-1) ?? '') : (words.at(-2) ?? '')

  if (!current && nextWords[previous]) {
    return nextWords[previous].slice(0, limit).map((word) => word.toUpperCase())
  }

  if (!current) {
    return entries.slice(0, limit).map(({ word }) => word.toUpperCase())
  }

  return entries
    .map(({ word, frequency }) => {
      const prefix = word.startsWith(current)
      const editDistance = distance(current, word)
      const closeEnough =
        !prefix &&
        current.length >= 2 &&
        editDistance <= (current.length >= 3 ? 2 : 1)
      const score = prefix
        ? 1000 - (word.length - current.length) * 8 + frequency
        : closeEnough
          ? 500 - editDistance * 40 + frequency
          : -1
      return { word, score }
    })
    .filter(({ score }) => score >= 0)
    .sort((left, right) => right.score - left.score)
    .slice(0, limit)
    .map(({ word }) => word.toUpperCase())
}

/**
 * Fetch broader suggestions from the backend Gemini integration.
 *
 * The request deliberately contains only the active word and its immediate
 * predecessor, never the complete typed sentence.
 */
export async function fetchWordSuggestions(
  value: string,
  limit = 3,
  signal?: AbortSignal,
): Promise<string[]> {
  const normalized = value.toLowerCase()
  const words = normalized.split(/\s+/).filter(Boolean)
  const hasTrailingSpace = /\s$/.test(normalized)
  const current = hasTrailingSpace ? '' : (words.at(-1) ?? '')
  const previous = hasTrailingSpace ? (words.at(-1) ?? '') : (words.at(-2) ?? '')
  const cacheKey = current ? `prefix:${current}` : `next:${previous}`

  if (remoteCache.has(cacheKey)) {
    return remoteCache.get(cacheKey)?.slice(0, limit) ?? []
  }

  if (!current && !previous) return getWordSuggestions(value, limit)

  const context = [previous, current].filter(Boolean).join(' ')
  const response = await fetch('/api/suggest', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text: `${context}${hasTrailingSpace ? ' ' : ''}` }),
    signal,
  })

  if (!response.ok) throw new Error(`Suggestion service returned ${response.status}`)

  const body = (await response.json()) as { suggestions?: unknown }
  const remoteSuggestions = (Array.isArray(body.suggestions) ? body.suggestions : [])
    .map((word) => (typeof word === 'string' ? word.trim().toUpperCase() : ''))
    .filter((word): word is string => /^[A-Z][A-Z'-]*$/.test(word))
    .filter((word, index, list) => list.indexOf(word) === index)
    // Keep Gemini focused on everyday words. This prevents a valid but
    // unhelpful completion such as HOWDY or a technical term from appearing
    // in the assistive keyboard.
    .filter((word) => commonWordSet.has(word.toLowerCase()))
    .filter((word) => word.toLowerCase() !== previous)

  const localSuggestions = getWordSuggestions(value, limit)
  const suggestions = [...new Set([...remoteSuggestions, ...localSuggestions])].slice(0, limit)
  remoteCache.set(cacheKey, suggestions)
  return suggestions
}
