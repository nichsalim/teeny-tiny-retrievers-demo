import { layoutBoard } from "./layout.js"

function loadImage(url: string) {
  return new Promise<HTMLImageElement>((resolve, reject) => {
    const image = new Image()
    image.crossOrigin = "anonymous"
    image.onload = () => resolve(image)
    image.onerror = () => reject(new Error("Could not load a photo"))
    image.src = url
  })
}

export async function downloadSheet(ids: string[], urlFor: (id: string) => string) {
  const loaded = await Promise.all(
    ids.map(async (id) => {
      const image = await loadImage(urlFor(id))
      return { id, image, aspect: image.naturalWidth / image.naturalHeight }
    }),
  )
  const width = 1600
  const pad = 36
  const gap = 12
  const rows = layoutBoard(loaded, width - pad * 2, 280, { center: false, gap })
  const body = rows.reduce((total, row) => total + row.height, 0) + gap * Math.max(0, rows.length - 1)
  const canvas = document.createElement("canvas")
  canvas.width = width
  canvas.height = Math.ceil(body + pad * 2)
  const context = canvas.getContext("2d")
  if (!context) throw new Error("Could not make one picture")
  context.fillStyle = "#ffffff"
  context.fillRect(0, 0, canvas.width, canvas.height)

  let y = pad
  for (const row of rows) {
    const rowWidth = row.items.reduce((total, item) => total + item.width, 0) + gap * Math.max(0, row.items.length - 1)
    let x = (width - rowWidth) / 2
    for (const item of row.items) {
      context.drawImage(item.image, x, y, item.width, item.height)
      x += item.width + gap
    }
    y += row.height + gap
  }

  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/png"))
  if (!blob) throw new Error("Could not make one picture")
  const url = URL.createObjectURL(blob)
  const link = document.createElement("a")
  link.href = url
  link.download = "whiteboard-sheet.png"
  link.click()
  URL.revokeObjectURL(url)
}
