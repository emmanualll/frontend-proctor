// ─── ProctorSense Motion Detection Worker ───
// GMM Background Subtraction + Flash Detection
// Only analyzes area OUTSIDE the candidate's bounding box

const GMM_THRESHOLD     = 35
const LEARNING_RATE     = 0.02
const FLASH_STD_MULT    = 3
const ZONES             = 6
const MIN_MOTION_RATIO  = 0.025
const WARMUP_FRAMES     = 5

let gmmMeans    = null
let gmmVars     = null
let initialized = false
let frameCount  = 0
let canvasW     = 0
let canvasH     = 0

let zoneBrightnessHistory = []
let previousRGBA          = null  // store raw RGBA for "before" snapshot

// ─── Zone helpers ───────────────────────────────────────────
function getZoneIndex(x, y, w, h) {
  return Math.floor(y / (h / 2)) * 3 + Math.floor(x / (w / 3))
}

const ZONE_NAMES = [
  'top-left','top-center','top-right',
  'bottom-left','bottom-center','bottom-right'
]

// ─── Init GMM ───────────────────────────────────────────────
function initGMM(w, h) {
  const n = w * h
  gmmMeans  = new Float32Array(n).fill(128)
  gmmVars   = new Float32Array(n).fill(400)
  zoneBrightnessHistory = Array(ZONES).fill(null).map(() => [])
  canvasW = w; canvasH = h
  initialized = true
}

// ─── Grayscale ──────────────────────────────────────────────
function toGray(rgba, n) {
  const g = new Uint8Array(n)
  for (let i = 0; i < n; i++)
    g[i] = (77*rgba[i*4] + 150*rgba[i*4+1] + 29*rgba[i*4+2]) >> 8
  return g
}

// ─── Person mask (with padding) ─────────────────────────────
function buildMask(w, h, box) {
  const mask = new Uint8Array(w * h)
  
  // mask out center region — only analyze border 15%
  const borderX = Math.floor(w * 0.15)
  const borderY = Math.floor(h * 0.15)
  
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      // if pixel is in the center (not in border band) — mask it out
      if (x > borderX && x < w - borderX && y > borderY && y < h - borderY) {
        mask[y * w + x] = 1
      }
    }
  }

  // also mask out person bbox if provided
  if (box) {
    const sx = w / 640, sy = h / 640
    const px = Math.floor((box.x2 - box.x1) * sx * 0.08)
    const py = Math.floor((box.y2 - box.y1) * sy * 0.08)
    const x1 = Math.max(0, Math.floor(box.x1 * sx) - px)
    const y1 = Math.max(0, Math.floor(box.y1 * sy) - py)
    const x2 = Math.min(w, Math.ceil(box.x2 * sx) + px)
    const y2 = Math.min(h, Math.ceil(box.y2 * sy) + py)
    for (let y = y1; y < y2; y++)
      for (let x = x1; x < x2; x++)
        mask[y * w + x] = 1
  }

  return mask
}

// ─── GMM update → foreground mask ───────────────────────────
function runGMM(gray, mask) {
  const fg = new Uint8Array(gray.length)
  for (let i = 0; i < gray.length; i++) {
    if (mask[i]) continue
    const p = gray[i], m = gmmMeans[i], v = gmmVars[i]
    const d = p - m
    if ((d * d) / v < GMM_THRESHOLD) {
      gmmMeans[i] = m + LEARNING_RATE * d
      gmmVars[i]  = Math.max(25, v + LEARNING_RATE * (d*d - v))
    } else {
      fg[i] = 255
      gmmMeans[i] = m + LEARNING_RATE * 0.1 * d
    }
  }
  return fg
}

// ─── Simple 3×3 dilation ────────────────────────────────────
function dilate3(fg, w, h) {
  const out = new Uint8Array(fg.length)
  for (let y = 1; y < h-1; y++)
    for (let x = 1; x < w-1; x++)
      if (fg[(y-1)*w+x]||fg[(y+1)*w+x]||fg[y*w+x-1]||fg[y*w+x+1]||fg[y*w+x])
        out[y*w+x] = 255
  return out
}

// ─── Zone analysis + flash detection ────────────────────────
function analyzeZones(fg, gray, mask, w, h) {
  const mot = new Array(ZONES).fill(0)
  const bri = new Array(ZONES).fill(0)
  const cnt = new Array(ZONES).fill(0)

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y*w+x
      if (mask[i]) continue
      const z = getZoneIndex(x, y, w, h)
      cnt[z]++
      if (fg[i]) mot[z]++
      bri[z] += gray[i]
    }
  }

  const motRatio = mot.map((m,i) => cnt[i] ? m/cnt[i] : 0)
  const briAvg   = bri.map((b,i) => cnt[i] ? b/cnt[i] : 0)

  briAvg.forEach((b, i) => {
    const h = zoneBrightnessHistory[i]
    h.push(b)
    if (h.length > 20) h.shift()
  })

  const flashZones = briAvg.reduce((acc, b, i) => {
    const hist = zoneBrightnessHistory[i]
    if (hist.length < 6) return acc
    const prev  = hist.slice(0, -1)
    const mean  = prev.reduce((a,c) => a+c, 0) / prev.length
    const std   = Math.sqrt(prev.reduce((a,c) => a+(c-mean)**2, 0) / prev.length)
    if (std > 4 && b > mean + FLASH_STD_MULT * std)
      acc.push({ zone: i, name: ZONE_NAMES[i], spike: ((b-mean)/std).toFixed(1) })
    return acc
  }, [])

  const activeZones = motRatio
    .map((r,i) => ({ name: ZONE_NAMES[i], ratio: r }))
    .filter(z => z.ratio > 0.02)

  return { motRatio, flashZones, activeZones }
}

// ─── Build diff visualization ────────────────────────────────
// Returns RGBA Uint8ClampedArray with changed pixels highlighted
function buildDiffRGBA(beforeRGBA, afterRGBA, fg, mask, w, h) {
  // blend: show "after" frame, paint changed non-person pixels red
  const out = new Uint8ClampedArray(afterRGBA)
  for (let i = 0; i < w*h; i++) {
    if (mask[i] || !fg[i]) continue
    out[i*4]   = 255
    out[i*4+1] = 30
    out[i*4+2] = 30
    out[i*4+3] = 220
  }
  // draw person bbox outline in blue so proctor sees what was excluded
  return out
}

// ─── Main handler ────────────────────────────────────────────
self.onmessage = async (e) => {
  const { type, frame, personBox } = e.data
  if (type !== 'frame') return

  frameCount++
  console.log('motion worker received frame', frameCount)

  const bmp = await createImageBitmap(frame)
  const w = bmp.width, h = bmp.height

  if (!initialized || w !== canvasW || h !== canvasH) initGMM(w, h)

  const cvs = new OffscreenCanvas(w, h)
  const ctx = cvs.getContext('2d')
  ctx.drawImage(bmp, 0, 0)
  bmp.close()
  frame.close()

  const imgData   = ctx.getImageData(0, 0, w, h)
  const currentRGBA = new Uint8ClampedArray(imgData.data)

  const gray = toGray(currentRGBA, w * h)
  const mask = buildMask(w, h, personBox)
  const fg   = runGMM(gray, mask)
  const dil  = dilate3(fg, w, h)

  const { flashZones, activeZones } = analyzeZones(dil, gray, mask, w, h)

  const changedPx   = dil.reduce((s, v) => s + (v ? 1 : 0), 0)
  const motionRatio = changedPx / (w * h)

  const shouldReport = frameCount > WARMUP_FRAMES && motionRatio > MIN_MOTION_RATIO
console.log('border check:', { motionRatio: motionRatio.toFixed(4), changedPx, frameCount })
  if (shouldReport && previousRGBA) {
    // ── build three canvases: before · after · diff ──

    // BEFORE
    const bCvs = new OffscreenCanvas(w, h)
    bCvs.getContext('2d').putImageData(new ImageData(previousRGBA, w, h), 0, 0)
    const beforeBitmap = await createImageBitmap(bCvs)

    // AFTER (current frame, with person bbox drawn)
    const aCvs = new OffscreenCanvas(w, h)
    const aCtx = aCvs.getContext('2d')
    aCtx.putImageData(new ImageData(currentRGBA, w, h), 0, 0)
    // draw excluded region (person) as a subtle blue overlay
    if (personBox) {
      const sx = w/640, sy = h/640
      aCtx.strokeStyle = 'rgba(59,130,246,0.7)'
      aCtx.lineWidth   = 2
      aCtx.strokeRect(
        personBox.x1*sx, personBox.y1*sy,
        (personBox.x2-personBox.x1)*sx,
        (personBox.y2-personBox.y1)*sy
      )
    }
    const afterBitmap = await createImageBitmap(aCvs)

    // DIFF
    const diffRGBA = buildDiffRGBA(previousRGBA, currentRGBA, dil, mask, w, h)
    const dCvs = new OffscreenCanvas(w, h)
    dCvs.getContext('2d').putImageData(new ImageData(diffRGBA, w, h), 0, 0)
    const diffBitmap = await createImageBitmap(dCvs)

    postMessage({
      type        : 'motion',
      motionRatio : motionRatio.toFixed(3),
      changedPx,
      flashZones,
      activeZones,
      frameCount,
      beforeBitmap,
      afterBitmap,
      diffBitmap,
    }, [beforeBitmap, afterBitmap, diffBitmap])
  }

  // always update "previous" after warmup
  if (frameCount > WARMUP_FRAMES) {
    previousRGBA = new Uint8ClampedArray(currentRGBA)
  }
}