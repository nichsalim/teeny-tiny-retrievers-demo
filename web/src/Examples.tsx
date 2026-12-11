import { imageUrl, type Item } from "./api.js"

type ExamplesProps = {
  items: Item[]
  busy: boolean
  onPick: (item: Item) => void
  onShuffle: () => void
}

export default function Examples({ items, busy, onPick, onShuffle }: ExamplesProps) {
  return (
    <section className="panel" aria-label="Example photos">
      <p className="panel-note">Pick a product photo to search with.</p>
      <div className="example-grid">
        {items.map((item) => (
          <button
            key={item.id}
            type="button"
            className="example"
            disabled={busy}
            onClick={() => onPick(item)}
            aria-label={`Search with ${item.name}`}
          >
            <img src={imageUrl(item.id)} alt="" loading="lazy" />
          </button>
        ))}
      </div>
      <div className="panel-actions">
        <button type="button" onClick={onShuffle} disabled={busy}>
          Show others
        </button>
      </div>
    </section>
  )
}
