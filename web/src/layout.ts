export type AspectItem = { aspect: number }

export type Placed<T> = T & { width: number; height: number }

export type Row<T> = { height: number; items: Placed<T>[] }

export type LayoutOptions = {
  center?: boolean
  gap?: number
  maxHeight?: number
}

export function arrangeCenter<T>(items: T[]): T[] {
  const count = items.length
  const slots = new Array<T>(count)
  const mid = (count - 1) / 2
  const positions = Array.from({ length: count }, (_, index) => index).sort((a, b) => {
    const distance = Math.abs(a - mid) - Math.abs(b - mid)
    return distance !== 0 ? distance : a - b
  })
  items.forEach((item, index) => {
    slots[positions[index]] = item
  })
  return slots
}

export function takeRow<T extends AspectItem>(items: T[], containerWidth: number, targetHeight: number, gap: number) {
  const chosen: T[] = []
  let width = 0
  for (const item of items) {
    const itemWidth = item.aspect * targetHeight
    const next = width + itemWidth + (chosen.length ? gap : 0)
    if (chosen.length > 0 && next > containerWidth) break
    chosen.push(item)
    width = next
  }
  if (chosen.length === 0 && items.length > 0) chosen.push(items[0])
  return chosen
}

export function sizeRow<T extends AspectItem>(
  items: T[],
  containerWidth: number,
  targetHeight: number,
  gap: number,
  maxHeight: number,
): Row<T> {
  const natural = items.map((item) => item.aspect * targetHeight)
  const sum = natural.reduce((total, value) => total + value, 0)
  const gaps = gap * Math.max(0, items.length - 1)
  const available = Math.max(containerWidth - gaps, 1)
  let scale = available / Math.max(sum, 1)
  if (targetHeight * scale > maxHeight) scale = maxHeight / targetHeight
  const height = targetHeight * scale
  return {
    height,
    items: items.map((item, index) => ({
      ...item,
      width: natural[index] * scale,
      height,
    })),
  }
}

export function layoutBoard<T extends AspectItem>(
  items: T[],
  containerWidth: number,
  targetHeight: number,
  options: LayoutOptions = {},
): Row<T>[] {
  const center = Boolean(options.center)
  const gap = options.gap ?? 8
  const maxHeight = options.maxHeight ?? targetHeight * 1.45
  const remaining = [...items]
  const above: Row<T>[] = []
  const middle: Row<T>[] = []
  const below: Row<T>[] = []
  let place: "middle" | "above" | "below" | "flow" = center ? "middle" : "flow"

  while (remaining.length > 0) {
    const chosen = takeRow(remaining, containerWidth, targetHeight, gap)
    remaining.splice(0, chosen.length)
    const ordered = center ? arrangeCenter(chosen) : chosen
    const row = sizeRow(ordered, containerWidth, targetHeight, gap, maxHeight)
    if (place === "middle") {
      middle.push(row)
      place = "above"
    } else if (place === "above") {
      above.push(row)
      place = "below"
    } else if (place === "below") {
      below.push(row)
      place = "above"
    } else {
      below.push(row)
    }
  }

  if (!center) return below
  return [...above.reverse(), ...middle, ...below]
}
