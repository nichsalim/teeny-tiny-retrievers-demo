import { useRef, useState } from "react"

const ACCEPT = ["image/jpeg", "image/png", "image/webp"]

export type QueryPhoto = {
  key: string
  file: File
  url: string
}

function isPhoto(file: File) {
  if (ACCEPT.includes(file.type)) return true
  return /\.(jpe?g|png|webp)$/i.test(file.name)
}

type QueryPanelProps = {
  queries: QueryPhoto[]
  busy: boolean
  error: string
  onAdd: (files: File[]) => void
  onRemove: (key: string) => void
  onClear: () => void
  onRetrieve: () => void
}

export default function QueryPanel({ queries, busy, error, onAdd, onRemove, onClear, onRetrieve }: QueryPanelProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)

  function addList(list: FileList | File[] | null) {
    if (!list) return
    const files = [...list].filter(isPhoto)
    if (files.length) onAdd(files)
  }

  return (
    <section className="panel" aria-label="Query whiteboard">
      <div
        className={dragging ? "drop dragging" : "drop"}
        onClick={() => inputRef.current?.click()}
        onDragOver={(event) => {
          event.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault()
          setDragging(false)
          addList(event.dataTransfer.files)
        }}
      >
        {queries.length === 0 ? <p>Click or drop photos</p> : null}
        {queries.map((query) => (
          <div className="thumb" key={query.key} onClick={(event) => event.stopPropagation()}>
            <img src={query.url} alt="" />
            <button type="button" aria-label="Remove photo" onClick={() => onRemove(query.key)}>
              ×
            </button>
          </div>
        ))}
      </div>
      <input
        ref={inputRef}
        type="file"
        accept="image/jpeg,image/png,image/webp"
        multiple
        hidden
        onChange={(event) => {
          addList(event.target.files)
          event.target.value = ""
        }}
      />
      {error ? <p className="panel-error">{error}</p> : null}
      <div className="panel-actions">
        <button type="button" onClick={onClear} disabled={queries.length === 0 || busy}>
          Clear
        </button>
        <button type="button" className="solid" onClick={onRetrieve} disabled={queries.length === 0 || busy}>
          {busy ? "Retrieving" : "Retrieve"}
        </button>
      </div>
    </section>
  )
}
