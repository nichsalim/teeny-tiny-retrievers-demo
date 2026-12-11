import { readdir, readFile } from "node:fs/promises"
import path from "node:path"
import { fileURLToPath } from "node:url"
import { put } from "@vercel/blob"

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..")
const imageDir = path.join(root, "web", "public", "gallery")
const token = process.env.BLOB_READ_WRITE_TOKEN
if (!token) {
  console.error("Set BLOB_READ_WRITE_TOKEN from the Vercel Blob store, then run this again.")
  process.exit(1)
}

const names = (await readdir(imageDir, { recursive: true }))
  .map((name) => name.split(path.sep).join("/"))
  .filter((name) => /\.jpe?g$/i.test(name))
  .sort()
if (names.length === 0) {
  console.error(`No JPEG files in ${imageDir}`)
  process.exit(1)
}

let prefix = ""
const concurrency = 8
let cursor = 0

async function uploadOne(name) {
  const body = await readFile(path.join(imageDir, name))
  const blob = await put(name, body, {
    access: "public",
    token,
    addRandomSuffix: false,
    allowOverwrite: true,
    contentType: "image/jpeg",
  })
  if (!prefix) prefix = blob.url.slice(0, blob.url.length - name.length - 1)
  console.log(name)
}

const workers = Array.from({ length: concurrency }, async () => {
  while (cursor < names.length) {
    const name = names[cursor]
    cursor += 1
    await uploadOne(name)
  }
})

await Promise.all(workers)
console.log(`\nUploaded ${names.length} photos.`)
console.log(`Set VITE_IMAGE_BASE=${prefix} on the Vercel project, then redeploy the frontend.`)
