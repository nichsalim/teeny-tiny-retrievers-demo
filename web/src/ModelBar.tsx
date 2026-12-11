import type { Config, Selection } from "./api.js"

type ModelBarProps = {
  config: Config
  selection: Selection
  onChange: (next: Selection) => void
  disabled: boolean
}

type Option = { value: string; label: string; note?: string }

function Segmented({ label, options, value, onPick, disabled }: {
  label: string
  options: Option[]
  value: string
  onPick: (value: string) => void
  disabled: boolean
}) {
  if (options.length === 1) {
    // Nothing to choose: show what is in use as plain text instead of a lone button.
    return (
      <div className="seg seg-static">
        <span className="seg-label">{label}</span>
        <span className="seg-value">{options[0].label}</span>
      </div>
    )
  }
  return (
    <div className="seg" role="radiogroup" aria-label={label}>
      <span className="seg-label">{label}</span>
      {options.map((option) => (
        <button
          key={option.value}
          type="button"
          role="radio"
          aria-checked={option.value === value}
          disabled={disabled}
          title={option.note}
          onClick={() => onPick(option.value)}
        >
          {option.label}
          {option.note ? <span className="seg-note">{option.note}</span> : null}
        </button>
      ))}
    </div>
  )
}

export default function ModelBar({ config, selection, onChange, disabled }: ModelBarProps) {
  const datasets = Object.entries(config.datasets).map(([value, d]) => ({ value, label: d.short }))
  const teachers = Object.entries(config.teachers).map(([value, t]) => ({ value, label: t.title }))
  const sizes = Object.entries(config.sizes)
    .filter(([value]) => config.students[`${selection.teacher}_${value}`])
    .map(([value, s]) => {
      const live = config.students[`${selection.teacher}_${value}`]?.live
      return { value, label: s.title.replace("ViT-", ""), note: live ? undefined : "examples only" }
    })

  return (
    <nav className="modelbar" aria-label="Gallery and models">
      <Segmented label="Gallery" options={datasets} value={selection.dataset} disabled={disabled}
        onPick={(dataset) => onChange({ ...selection, dataset })} />
      <Segmented label="Teacher" options={teachers} value={selection.teacher} disabled={disabled}
        onPick={(teacher) => onChange({ ...selection, teacher })} />
      <Segmented label="Student" options={sizes} value={selection.size} disabled={disabled}
        onPick={(size) => onChange({ ...selection, size })} />
    </nav>
  )
}
