import assert from "node:assert/strict"
import test from "node:test"

import { arrangeCenter, layoutBoard } from "./layout.ts"

test("best item sits in the middle of an odd row", () => {
  const placed = arrangeCenter(["best", "second", "third", "fourth", "fifth"])
  assert.equal(placed[2], "best")
  assert.deepEqual(placed, ["fourth", "second", "best", "third", "fifth"])
})

test("result rows grow outward from the center", () => {
  const items = Array.from({ length: 6 }, (_, index) => ({ id: index, aspect: 1 }))
  const rows = layoutBoard(items, 300, 100, { center: true, gap: 0, maxHeight: 100 })
  const ids = rows.map((row) => row.items.map((item) => item.id))
  assert.deepEqual(ids, [
    [4, 3, 5],
    [1, 0, 2],
  ])
  assert.equal(ids[1][1], 0)
})

test("saved rows keep save order from the start", () => {
  const items = Array.from({ length: 4 }, (_, index) => ({ id: index, aspect: 1 }))
  const rows = layoutBoard(items, 300, 100, { center: false, gap: 0, maxHeight: 100 })
  const ids = rows.flatMap((row) => row.items.map((item) => item.id))
  assert.deepEqual(ids, [0, 1, 2, 3])
  assert.equal(rows.length, 2)
})
