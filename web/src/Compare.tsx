import { imageUrl, type ExampleSearch, type ResultBlock } from "./api.js"

type Recall = { recall_at_1: number; recall_at_10: number; queries: number }

type CompareProps = {
  search: ExampleSearch
  teacherLabel: string
  studentLabel: string
  teacherRecall?: Recall
  studentRecall?: Recall
  onOpen: (id: string) => void
  onClose: () => void
}

const SHOWN = 10

function summary(block: ResultBlock) {
  const shown = block.results.slice(0, SHOWN)
  const hits = shown.filter((item) => item.hit).length
  const first = shown.find((item) => item.hit)?.rank
  if (!first) return `No match in the top ${SHOWN}`
  const lead = first === 1 ? "First result matches" : `First match at rank ${first}`
  return `${lead}, ${hits} of ${SHOWN} match`
}

function Strip({ title, model, block, recall, tone, onOpen }: {
  title: string
  model: string
  block: ResultBlock
  recall?: Recall
  tone: "teacher" | "student"
  onOpen: (id: string) => void
}) {
  return (
    <div className={`strip strip-${tone}`}>
      <div className="strip-head">
        <div>
          <h3>{title}</h3>
          <p>{model}</p>
        </div>
        <div className="strip-summary">
          <p>{summary(block)}</p>
          {recall ? (
            <p className="strip-recall">
              Whole gallery: Recall@1 {recall.recall_at_1.toFixed(3)}, Recall@10 {recall.recall_at_10.toFixed(3)} over{" "}
              {recall.queries.toLocaleString()} queries
            </p>
          ) : null}
        </div>
      </div>
      <ol className="strip-tiles">
        {block.results.slice(0, SHOWN).map((item) => (
          <li key={item.id} data-hit={item.hit ? "true" : "false"}>
            <button
              type="button"
              onClick={() => onOpen(item.id)}
              aria-label={`Rank ${item.rank}: ${item.name}, ${item.hit ? "same product as the query" : "a different product"}, similarity ${item.score?.toFixed(3)}`}
            >
              <span className="rank">{item.rank}</span>
              <img src={imageUrl(item.id)} alt="" loading="lazy" />
            </button>
            <span className="score">{item.score?.toFixed(3)}</span>
          </li>
        ))}
      </ol>
    </div>
  )
}

export default function Compare({ search, teacherLabel, studentLabel, teacherRecall, studentRecall, onOpen, onClose }: CompareProps) {
  return (
    <section className="compare" aria-label="Teacher and student side by side">
      <div className="compare-query">
        <img src={imageUrl(search.query.id)} alt={`Query: ${search.query.name}`} />
        <div>
          <p className="compare-title">Same query, two encoders</p>
          <p className="compare-name">{search.query.name}</p>
        </div>
        <button type="button" className="compare-close" onClick={onClose}>
          Close
        </button>
      </div>
      <Strip title="Teacher" model={teacherLabel} block={search.teacher} recall={teacherRecall} tone="teacher" onOpen={onOpen} />
      <Strip title="Student" model={studentLabel} block={search.student} recall={studentRecall} tone="student" onOpen={onOpen} />
      <p className="compare-key">
        <span className="key-item"><span className="swatch hit" />Same product or class as the query</span>
        <span className="key-item"><span className="swatch miss" />Different one</span>
        <span>Numbers are cosine similarity.</span>
      </p>
    </section>
  )
}
