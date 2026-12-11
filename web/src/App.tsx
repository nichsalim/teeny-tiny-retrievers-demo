import { useCallback, useEffect, useState } from "react"

import {
  fetchConfig,
  fetchExamples,
  imageUrl,
  readSelection,
  readState,
  removeSaved,
  savePhotos,
  searchExample,
  searchPhotos,
  type Config,
  type Item,
  type Selection,
} from "./api.js"
import Board from "./Board.js"
import Examples from "./Examples.js"
import QueryPanel, { type QueryPhoto } from "./QueryPanel.js"
import { downloadSheet } from "./sheet.js"

type Panel = "none" | "query" | "examples"

// The demo runs one model: the first student that is deployed live (the ViT-Base distilled from MAE).
function studentSelection(config: Config): Selection {
  const saved = readSelection()
  const live = Object.entries(config.students).filter(([, student]) => student.live)
  const [teacher, size] = (live[0]?.[0] ?? Object.keys(config.students)[0]).split("_")
  const dataset = saved.dataset && config.datasets[saved.dataset] ? saved.dataset : Object.keys(config.datasets)[0]
  return { dataset, teacher, size }
}

export default function App() {
  const [config, setConfig] = useState<Config | null>(null)
  const [selection, setSelection] = useState<Selection | null>(null)
  const [panel, setPanel] = useState<Panel>("none")
  const [examples, setExamples] = useState<Item[]>([])
  const [exampleSeed, setExampleSeed] = useState(0)
  const [names, setNames] = useState<Record<string, string>>({})
  const [queries, setQueries] = useState<QueryPhoto[]>([])
  const [results, setResults] = useState<string[]>([])
  const [saved, setSaved] = useState<string[]>([])
  const [view, setView] = useState<"results" | "saved">("results")
  const [peek, setPeek] = useState(false)
  const [larger, setLarger] = useState(false)
  const [clearing, setClearing] = useState(false)
  const [selected, setSelected] = useState(() => new Set<string>())
  const [lightbox, setLightbox] = useState<string | null>(null)
  const [zoom, setZoom] = useState(1)
  const [busy, setBusy] = useState(false)
  const [saving, setSaving] = useState(false)
  const [sheetBusy, setSheetBusy] = useState(false)
  const [error, setError] = useState("")

  useEffect(() => {
    const state = readState()
    setResults(state.results)
    setSaved(state.saved)
    fetchConfig()
      .then((loaded) => {
        setConfig(loaded)
        setSelection(studentSelection(loaded))
      })
      .catch((reason: Error) => setError(`The search server is not answering: ${reason.message}`))
  }, [])

  useEffect(() => {
    if (!selection) return
    fetchExamples(selection.dataset, 12, exampleSeed)
      .then(setExamples)
      .catch((reason: Error) => setError(reason.message))
  }, [selection?.dataset, exampleSeed]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    setZoom(1)
  }, [lightbox])

  useEffect(() => {
    if (!lightbox) return undefined
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") setLightbox(null)
    }
    window.addEventListener("keydown", onKey)
    return () => window.removeEventListener("keydown", onKey)
  }, [lightbox])

  const togglePanel = useCallback(
    (which: Panel) => {
      if (busy) return
      setPeek(false)
      setLarger(false)
      setView("results")
      setPanel((current) => (current === which ? "none" : which))
    },
    [busy],
  )

  function addFiles(files: File[]) {
    const next = files.map((file) => ({ key: crypto.randomUUID(), file, url: URL.createObjectURL(file) }))
    setQueries((current) => [...current, ...next])
    setError("")
  }

  function removeQuery(key: string) {
    setQueries((current) => {
      const target = current.find((query) => query.key === key)
      if (target) URL.revokeObjectURL(target.url)
      return current.filter((query) => query.key !== key)
    })
  }

  function clearQueries() {
    queries.forEach((query) => URL.revokeObjectURL(query.url))
    setQueries([])
    setError("")
  }

  function showResults(items: Item[]) {
    setNames((current) => {
      const next = { ...current }
      items.forEach((item) => (next[item.id] = item.name))
      return next
    })
    setResults(items.map((item) => item.id))
    setSelected(new Set())
    setView("results")
    setPeek(false)
    setLightbox(null)
    setPanel("none")
  }

  async function retrieve() {
    if (!selection || queries.length === 0 || busy) return
    setBusy(true)
    setError("")
    try {
      const search = await searchPhotos(queries.map((query) => query.file), selection)
      showResults(search.student.results)
    } catch (reason) {
      setError(`Search failed: ${(reason as Error).message} Your photos are still in Query.`)
    } finally {
      setBusy(false)
    }
  }

  async function runExample(item: Item) {
    if (!selection || busy) return
    setBusy(true)
    setError("")
    try {
      const search = await searchExample(item.index, selection)
      showResults(search.student.results)
    } catch (reason) {
      setError(`Search failed: ${(reason as Error).message}`)
    } finally {
      setBusy(false)
    }
  }

  function toggleSelected(id: string) {
    setSelected((current) => {
      const next = new Set(current)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  function keep(list: string[]) {
    if (list.length === 0 || saving) return
    setSaving(true)
    setError("")
    try {
      setSaved(savePhotos(list).saved)
      setSelected(new Set())
    } catch {
      setError("Could not save the selection")
    } finally {
      setSaving(false)
    }
  }

  async function makeSheet() {
    if (saved.length === 0 || sheetBusy) return
    setSheetBusy(true)
    setError("")
    try {
      await downloadSheet(saved, imageUrl)
    } catch {
      setError("Could not make one picture")
    } finally {
      setSheetBusy(false)
    }
  }

  function backToBoard() {
    setLightbox(null)
    setPeek(false)
    setLarger(false)
    setView("results")
  }

  function clearSaved() {
    if (saved.length === 0 || clearing) return
    setClearing(true)
    let next = saved
    for (const id of saved) next = removeSaved(id).saved
    setSaved(next)
    if (lightbox && saved.includes(lightbox)) setLightbox(null)
    setClearing(false)
  }

  function dropSaved(id: string) {
    setSaved(removeSaved(id).saved)
    if (lightbox === id) setLightbox(null)
  }

  const showingSaved = view === "saved"
  const lightboxIsResult = lightbox !== null && results.includes(lightbox)
  const lightboxName = lightbox ? names[lightbox] : undefined
  const showIntro = !showingSaved && results.length === 0 && !busy && panel === "none"
  const ready = Boolean(config && selection)

  return (
    <main className="app">
      {config?.placeholder ? (
        <p className="banner">Placeholder model: drawn shapes and random weights, not the trained student yet.</p>
      ) : null}

      {showingSaved ? (
        <Board ids={saved} center={false} onOpen={setLightbox} onRemove={dropSaved} emptyLabel="Nothing saved yet." />
      ) : (
        <Board
          ids={results}
          center
          selected={selected}
          onOpen={setLightbox}
          onSave={(id) => keep([id])}
          onToggleSelect={toggleSelected}
        />
      )}

      {showIntro ? (
        <section className="intro">
          <h1>Teeny-tiny product search</h1>
          <p>Show it a product photo and a small distilled model fills the board with the most similar products.</p>
          <div className="intro-actions">
            <button type="button" className="solid" onClick={() => togglePanel("examples")} disabled={!ready}>
              Try an example
            </button>
            <button type="button" onClick={() => togglePanel("query")} disabled={!ready}>
              Upload photos
            </button>
          </div>
        </section>
      ) : null}

      <div className="chrome">
        {showingSaved && saved.length > 0 ? (
          <button type="button" className="solid" onClick={makeSheet} disabled={sheetBusy}>
            {sheetBusy ? "Making" : "One picture"}
          </button>
        ) : null}
        {!showingSaved && selected.size > 0 ? (
          <button type="button" className="solid" onClick={() => keep([...selected])} disabled={saving}>
            {saving ? "Saving" : "Save"}
          </button>
        ) : null}
        {!showingSaved ? (
          <>
            <button type="button" aria-pressed={panel === "examples"} onClick={() => togglePanel("examples")}>
              Examples
            </button>
            <button type="button" aria-pressed={panel === "query"} onClick={() => togglePanel("query")}>
              Query
            </button>
          </>
        ) : null}
        <button
          type="button"
          aria-pressed={peek || larger || showingSaved}
          onClick={() => {
            setLightbox(null)
            if (larger || showingSaved) {
              backToBoard()
              return
            }
            if (!peek) {
              setPanel("none")
              setPeek(true)
              return
            }
            setPeek(false)
          }}
        >
          Saved
        </button>
      </div>

      {peek && !larger && !showingSaved ? (
        <section className="panel" aria-label="Saved photos">
          <div className="saved-peek">
            {saved.length === 0 ? <p>Nothing saved yet.</p> : null}
            {saved.map((id) => (
              <button key={id} type="button" className="thumb" onClick={() => setLightbox(id)}>
                <img src={imageUrl(id)} alt="" />
              </button>
            ))}
          </div>
          <div className="panel-actions">
            <button type="button" onClick={clearSaved} disabled={saved.length === 0 || clearing}>
              {clearing ? "Clearing" : "Clear"}
            </button>
            <button
              type="button"
              className="solid"
              onClick={() => {
                setPeek(false)
                setLarger(true)
              }}
              disabled={saved.length === 0}
            >
              Larger
            </button>
          </div>
        </section>
      ) : null}

      {larger ? (
        <div className="stage" onClick={backToBoard}>
          <section className="stage-sheet" aria-label="Saved photos, larger" onClick={(event) => event.stopPropagation()}>
            <Board ids={saved} center={false} onOpen={setLightbox} onRemove={dropSaved} emptyLabel="Nothing saved yet." />
            {saved.length > 0 ? (
              <div className="panel-actions stage-actions">
                <button type="button" className="solid" onClick={makeSheet} disabled={sheetBusy}>
                  {sheetBusy ? "Making" : "One picture"}
                </button>
              </div>
            ) : null}
          </section>
        </div>
      ) : null}

      {error && panel !== "query" ? <p className="toast">{error}</p> : null}

      {panel === "query" ? (
        <QueryPanel
          queries={queries}
          busy={busy}
          error={error}
          onAdd={addFiles}
          onRemove={removeQuery}
          onClear={clearQueries}
          onRetrieve={() => void retrieve()}
        />
      ) : null}

      {panel === "examples" ? (
        <Examples
          items={examples}
          busy={busy}
          onPick={(item) => void runExample(item)}
          onShuffle={() => setExampleSeed((seed) => seed + 1)}
        />
      ) : null}

      {lightbox ? (
        <div className="lightbox" onClick={() => setLightbox(null)}>
          <figure
            onClick={(event) => event.stopPropagation()}
            onWheel={(event) => {
              event.preventDefault()
              const next = zoom * (event.deltaY > 0 ? 0.9 : 1.12)
              setZoom(Math.min(4, Math.max(1, next)))
            }}
          >
            <img src={imageUrl(lightbox)} alt={lightboxName ?? ""} style={{ transform: `scale(${zoom})` }} />
            {lightboxName ? <figcaption>{lightboxName}</figcaption> : null}
            {lightboxIsResult && !showingSaved ? (
              <button
                className={selected.has(lightbox) ? "mark on" : "mark"}
                type="button"
                aria-label={selected.has(lightbox) ? "Deselect photo" : "Select photo"}
                aria-pressed={selected.has(lightbox)}
                onClick={() => toggleSelected(lightbox)}
              />
            ) : null}
          </figure>
        </div>
      ) : null}
    </main>
  )
}
