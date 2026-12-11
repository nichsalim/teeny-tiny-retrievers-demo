export type Item = {
  id: string
  index: number
  label: string
  name: string
  thumb: string
  rank?: number
  score?: number
  hit?: boolean
}

export type ResultBlock = {
  results: Item[]
  hit_at_1?: boolean
  hits?: number
  first_hit_rank?: number | null
}

export type Selection = { dataset: string; teacher: string; size: string }

export type Config = {
  placeholder: boolean
  datasets: Record<string, { title: string; short: string; role: string; count: number; classes: number }>
  teachers: Record<string, { title: string; checkpoint: string; objective: string }>
  sizes: Record<string, { title: string; arch: string; dim: number }>
  students: Record<
    string,
    { teacher: string; size: string; dim: number; params: number | null; onnx_mb: number | null; live: boolean }
  >
  metrics: Record<string, Record<string, { recall_at_1: number; recall_at_10: number; queries: number }>>
  links: { report?: string; code?: string }
}

export type UploadSearch = {
  mode: "upload"
  photos: number
  student: ResultBlock
  timing_ms: { preprocess: number; inference: number; search: number }
}

export type ExampleSearch = {
  mode: "gallery"
  query: Item
  teacher: ResultBlock
  student: ResultBlock
  timing_ms: { search: number }
}

export type BoardState = {
  results: string[]
  saved: string[]
}

const STORAGE_KEY = "whiteboard-board-v2"
const SELECTION_KEY = "whiteboard-selection-v2"
const MAX_EDGE = 768
const ID_PATTERN = /^[a-z]+\/\d+$/

function emptyState(): BoardState {
  return { results: [], saved: [] }
}

function ids(value: unknown): string[] {
  if (!Array.isArray(value)) return []
  return value.filter((item): item is string => typeof item === "string" && ID_PATTERN.test(item))
}

export function readState(): BoardState {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (!raw) return emptyState()
    const parsed = JSON.parse(raw) as Partial<BoardState>
    return { results: ids(parsed.results), saved: ids(parsed.saved) }
  } catch {
    return emptyState()
  }
}

function writeState(state: BoardState): BoardState {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state))
  } catch {
    // storage can be full or blocked; the board still works for this visit
  }
  return state
}

export function readSelection(): Partial<Selection> {
  try {
    return JSON.parse(localStorage.getItem(SELECTION_KEY) || "{}") as Partial<Selection>
  } catch {
    return {}
  }
}

export function writeSelection(selection: Selection) {
  try {
    localStorage.setItem(SELECTION_KEY, JSON.stringify(selection))
  } catch {
    // not essential
  }
}

/** Gallery photos are static files: web/public/gallery/{dataset}/{index}.jpg */
export function imageUrl(id: string) {
  const base = (import.meta.env.VITE_IMAGE_BASE || "/gallery").replace(/\/$/, "")
  return `${base}/${id}.jpg`
}

async function readError(response: Response) {
  try {
    const body = (await response.json()) as { detail?: unknown }
    if (typeof body.detail === "string") return body.detail
  } catch {
    // not JSON
  }
  return `The server answered ${response.status}.`
}

async function getJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init)
  if (!response.ok) throw new Error(await readError(response))
  return (await response.json()) as T
}

export function fetchConfig() {
  return getJson<Config>("/api/config")
}

export async function fetchExamples(dataset: string, count: number, seed: number) {
  const body = await getJson<{ items: Item[] }>(
    `/api/examples?dataset=${encodeURIComponent(dataset)}&count=${count}&seed=${seed}`,
  )
  return body.items
}

async function shrinkPhoto(file: File): Promise<File> {
  const bitmap = await createImageBitmap(file)
  const scale = Math.min(1, MAX_EDGE / Math.max(bitmap.width, bitmap.height))
  const width = Math.max(1, Math.round(bitmap.width * scale))
  const height = Math.max(1, Math.round(bitmap.height * scale))
  const canvas = document.createElement("canvas")
  canvas.width = width
  canvas.height = height
  const context = canvas.getContext("2d")
  if (!context) {
    bitmap.close()
    return file
  }
  context.drawImage(bitmap, 0, 0, width, height)
  bitmap.close()
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.85))
  if (!blob) return file
  const stem = file.name.replace(/\.[^.]+$/, "") || "query"
  return new File([blob], `${stem}.jpg`, { type: "image/jpeg" })
}

export async function searchPhotos(files: File[], selection: Selection) {
  const prepared = await Promise.all(files.map(shrinkPhoto))
  const body = new FormData()
  prepared.forEach((file) => body.append("files", file))
  body.append("dataset", selection.dataset)
  body.append("teacher", selection.teacher)
  body.append("size", selection.size)
  const result = await getJson<UploadSearch>("/api/search", { method: "POST", body })
  saveResults(result.student.results.map((item) => item.id))
  return result
}

export async function searchExample(index: number, selection: Selection) {
  const result = await getJson<ExampleSearch>("/api/search/gallery", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...selection, index }),
  })
  saveResults(result.student.results.map((item) => item.id))
  return result
}

function saveResults(results: string[]) {
  const state = readState()
  state.results = results
  writeState(state)
}

export function savePhotos(list: string[]) {
  const state = readState()
  for (const id of list) {
    if (!state.saved.includes(id)) state.saved.push(id)
  }
  return writeState(state)
}

export function removeSaved(id: string) {
  const state = readState()
  state.saved = state.saved.filter((item) => item !== id)
  return writeState(state)
}
