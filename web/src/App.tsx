import { useCallback, useEffect, useMemo, useState } from "react"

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
  writeSelection,
  type Config,
  type ExampleSearch,
  type Item,
  type Selection,
  type UploadSearch,
} from "./api.js"
import Board from "./Board.js"
import Compare from "./Compare.js"
import Examples from "./Examples.js"
import ModelBar from "./ModelBar.js"
import QueryPanel, { type QueryPhoto } from "./QueryPanel.js"
import { downloadSheet } from "./sheet.js"

type LastSearch =
  | { kind: "upload"; search: UploadSearch; selection: Selection }
  | { kind: "example"; search: ExampleSearch; selection: Selection }

type Panel = "none" | "query" | "examples"

function defaultSelection(config: Config): Selection {
  const saved = readSelection()
  const dataset = saved.dataset && config.datasets[saved.dataset] ? saved.dataset : Object.keys(config.datasets)[0]
  const teacher = saved.teacher && config.teachers[saved.teacher] ? saved.teacher : Object.keys(config.teachers)[0]
  const sizes = Object.keys(config.sizes).filter((size) => config.students[`${teacher}_${size}`])
  const live = sizes.filter((size) => config.students[`${teacher}_${size}`].live)
  const size = saved.size && sizes.includes(saved.size) ? saved.size : live[0] || sizes[0]
  return { dataset, teacher, size }
}

export default function App() {
  const [config, setConfig] = useState<Config | null>(null)
  const [selection, setSelection] = useState<Selection | null>(null)
  const [panel, setPanel] = useState<Panel>("none")
  const [examples, setExamples] = useState<Item[]>([])
  const [exampleSeed, setExampleSeed] = useState(0)
  const [lastSearch, setLastSearch] = useState<LastSearch | null>(null)
  const [compareOpen, setCompareOpen] = useState(false)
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
        setSelection(defaultSelection(loaded))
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

  // Labels follow the search on screen, not the buttons, so they never describe a model that has not run yet.
  const shown = lastSearch?.selection ?? selection
  const labels = useMemo(() => {
    if (!config || !shown) return { teacher: "", student: "" }
    const teacher = config.teachers[shown.teacher]?.title ?? shown.teacher
    const size = config.sizes[shown.size]?.title ?? shown.size
    return { teacher: `${teacher} ViT-Base, frozen`, student: `${size} distilled from ${teacher}` }
  }, [config, shown])

  const resultInfo = useMemo(() => {
    const map: Record<string, Item> = {}
    if (lastSearch) lastSearch.search.student.results.forEach((item) => (map[item.id] = item))
    return map
  }, [lastSearch])

  const scores = useMemo(() => {
    const map: Record<string, number> = {}
    Object.values(resultInfo).forEach((item) => {
      if (item.score !== undefined) map[item.id] = item.score
    })
    return map
  }, [resultInfo])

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

  function showResults(ids: string[]) {
    setResults(ids)
    setSelected(new Set())
    setView("results")
    setPeek(false)
    setLightbox(null)
  }

  async function retrieve(current: Selection | null = selection) {
    if (!config || !current || queries.length === 0 || busy) return
    const student = config.students[`${current.teacher}_${current.size}`]
    if (!student?.live) {
      setError("This student size only works with the examples. Choose Tiny or Small to search your own photos.")
      return
    }
    setBusy(true)
    setError("")
    try {
      const search = await searchPhotos(queries.map((query) => query.file), current)
      setLastSearch({ kind: "upload", search, selection: current })
      setCompareOpen(false)
      showResults(search.student.results.map((item) => item.id))
      setPanel("none")
    } catch (reason) {
      setError(`Search failed: ${(reason as Error).message} Your photos are still in Query.`)
    } finally {
      setBusy(false)
    }
  }

  async function runExample(item: Item, current: Selection | null = selection) {
    if (!current || busy) return
    setBusy(true)
    setError("")
    try {
      const search = await searchExample(item.index, current)
      setLastSearch({ kind: "example", search, selection: current })
      showResults(search.student.results.map((result) => result.id))
      setPanel("none")
      setCompareOpen(true)
    } catch (reason) {
      setError(`Search failed: ${(reason as Error).message}`)
    } finally {
      setBusy(false)
    }
  }

  function changeSelection(next: Selection) {
    if (!config) return
    const sizes = Object.keys(config.sizes).filter((size) => config.students[`${next.teacher}_${size}`])
    const fixed = sizes.includes(next.size) ? next : { ...next, size: sizes[0] }
    setSelection(fixed)
    writeSelection(fixed)
    if (!lastSearch) return
    if (lastSearch.kind === "example" && fixed.dataset === lastSearch.selection.dataset) {
      void runExample(lastSearch.search.query, fixed)
    } else if (lastSearch.kind === "upload" && queries.length > 0) {
      void retrieve(fixed)
    } else {
      setLastSearch(null)
      setCompareOpen(false)
      showResults([])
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
  const lightboxInfo = lightbox ? resultInfo[lightbox] : undefined
  const showIntro = !showingSaved && results.length === 0 && !busy

  return (
    <main className="app">
      {config?.placeholder ? (
        <p className="banner">
          Placeholder models: drawn shapes and random weights, not the trained students yet.
        </p>
      ) : null}

      {showingSaved ? (
        <Board ids={saved} center={false} onOpen={setLightbox} onRemove={dropSaved} emptyLabel="Nothing saved yet." />
      ) : (
        <Board
          ids={results}
          center
          scores={scores}
          selected={selected}
          onOpen={setLightbox}
          onSave={(id) => keep([id])}
          onToggleSelect={toggleSelected}
        />
      )}

      {showIntro ? (
        <section className="intro">
          <h1>Teeny-tiny product search</h1>
          <p>
            Show it a photo and a small ViT student finds the most similar products. The student was trained only to copy the
            embeddings of a frozen foundation model, its teacher.
          </p>
          <div className="intro-actions">
            <button type="button" className="solid" onClick={() => togglePanel("examples")} disabled={!config}>
              Try an example
            </button>
            <button type="button" onClick={() => togglePanel("query")} disabled={!config}>
              Upload photos
            </button>
          </div>
          <p className="intro-note">Examples come with labels, so you can compare the student with its teacher.</p>
        </section>
      ) : null}

      {config && selection ? (
        <ModelBar config={config} selection={selection} onChange={changeSelection} disabled={busy} />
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

      {lastSearch && !showingSaved ? (
        <div className="status" role="status">
          {lastSearch.kind === "upload" ? (
            <span>
              {labels.student} searched {lastSearch.search.photos === 1 ? "1 photo" : `${lastSearch.search.photos} photos`}. Encoding
              took {lastSearch.search.timing_ms.inference.toFixed(0)} ms, ranking {lastSearch.search.timing_ms.search.toFixed(1)} ms.
            </span>
          ) : (
            <>
              <span>
                {labels.student}:{" "}
                {lastSearch.search.student.first_hit_rank
                  ? `first match at rank ${lastSearch.search.student.first_hit_rank}`
                  : "no match in the top 40"}
                .
              </span>
              <button type="button" aria-pressed={compareOpen} onClick={() => setCompareOpen((open) => !open)}>
                Teacher vs student
              </button>
            </>
          )}
        </div>
      ) : null}

      {compareOpen && lastSearch?.kind === "example" && !showingSaved ? (
        <Compare
          search={lastSearch.search}
          teacherLabel={labels.teacher}
          studentLabel={labels.student}
          teacherRecall={config?.metrics[lastSearch.selection.dataset]?.[`teacher:${lastSearch.selection.teacher}`]}
          studentRecall={
            config?.metrics[lastSearch.selection.dataset]?.[`student:${lastSearch.selection.teacher}_${lastSearch.selection.size}`]
          }
          onOpen={setLightbox}
          onClose={() => setCompareOpen(false)}
        />
      ) : null}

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

      {panel === "examples" && config && selection ? (
        <Examples
          items={examples}
          busy={busy}
          galleryName={config.datasets[selection.dataset]?.short ?? selection.dataset}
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
            <img src={imageUrl(lightbox)} alt={lightboxInfo?.name ?? ""} style={{ transform: `scale(${zoom})` }} />
            {lightboxInfo ? (
              <figcaption>
                {lightboxInfo.name}
                {lightboxInfo.score !== undefined ? `, similarity ${lightboxInfo.score.toFixed(3)}` : ""}
              </figcaption>
            ) : null}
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
