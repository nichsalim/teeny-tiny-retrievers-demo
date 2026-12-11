import { useEffect, useRef, useState } from "react"

import { imageUrl } from "./api.js"
import { layoutBoard } from "./layout.js"

function useAspects(ids: string[]) {
  const [aspects, setAspects] = useState<Record<string, number>>({})

  useEffect(() => {
    let cancelled = false
    ids.forEach((id) => {
      const image = new Image()
      image.onload = () => {
        if (cancelled || !image.naturalHeight) return
        setAspects((current) => ({ ...current, [id]: image.naturalWidth / image.naturalHeight }))
      }
      image.src = imageUrl(id)
    })
    return () => {
      cancelled = true
    }
  }, [ids])

  return aspects
}

type BoardProps = {
  ids: string[]
  center: boolean
  scores?: Record<string, number>
  selected?: Set<string>
  onOpen: (id: string) => void
  onSave?: (id: string) => void
  onToggleSelect?: (id: string) => void
  onRemove?: (id: string) => void
  emptyLabel?: string
}

export default function Board({ ids, center, scores, selected, onOpen, onSave, onToggleSelect, onRemove, emptyLabel }: BoardProps) {
  const frameRef = useRef<HTMLDivElement>(null)
  const clickRef = useRef(0)
  const [width, setWidth] = useState(0)
  const aspects = useAspects(ids)
  const ready = ids.length > 0 && ids.every((id) => aspects[id])

  useEffect(() => {
    const node = frameRef.current
    if (!node) return undefined
    const observer = new ResizeObserver(() => setWidth(node.clientWidth))
    observer.observe(node)
    setWidth(node.clientWidth)
    return () => observer.disconnect()
  }, [])

  const items = ids.map((id) => ({ id, aspect: aspects[id] || 1 }))
  const rows = width > 0 ? layoutBoard(items, Math.max(width - 36, 240), 176, { center }) : []

  useEffect(() => {
    if (!center || !ready) return
    const best = frameRef.current?.querySelector(`[data-id="${CSS.escape(ids[0])}"]`)
    best?.scrollIntoView({ block: "center", inline: "center" })
  }, [center, ids, ready, width])

  return (
    <div className="board-scroll" ref={frameRef}>
      <div className="board-pad">
        {ids.length === 0 && emptyLabel ? <p className="empty">{emptyLabel}</p> : null}
        {rows.map((row, rowIndex) => (
          <div className="photo-row" key={rowIndex} style={{ height: row.height }}>
            {row.items.map((item) => (
              <figure key={item.id} data-id={item.id} style={{ width: item.width, height: item.height }}>
                <button
                  className="photo"
                  type="button"
                  onClick={() => {
                    window.clearTimeout(clickRef.current)
                    clickRef.current = window.setTimeout(() => onOpen(item.id), 220)
                  }}
                  onDoubleClick={() => {
                    window.clearTimeout(clickRef.current)
                    onSave?.(item.id)
                  }}
                >
                  <img src={imageUrl(item.id)} alt="" />
                </button>
                {scores && scores[item.id] !== undefined ? <span className="tile-score">{scores[item.id].toFixed(3)}</span> : null}
                {onToggleSelect ? (
                  <button
                    className={selected?.has(item.id) ? "mark on" : "mark"}
                    type="button"
                    aria-label={selected?.has(item.id) ? "Deselect photo" : "Select photo"}
                    aria-pressed={selected?.has(item.id)}
                    onClick={() => onToggleSelect(item.id)}
                  />
                ) : null}
                {onRemove ? (
                  <button className="remove" type="button" aria-label="Remove from saved" onClick={() => onRemove(item.id)}>
                    ×
                  </button>
                ) : null}
              </figure>
            ))}
          </div>
        ))}
      </div>
    </div>
  )
}
