let signals = {
  framesAnalyzed: 0,
  faceAbsentCount: 0,
  multipleFacesCount: 0,
  gazeAwayCount: 0,
  phoneDetectedCount: 0
}

let currentRisk = 0
let samplingInterval = 2000
let activeIncidentId = null
let incidentStartTime = null


export function scoreWindow() {
  const total = signals.framesAnalyzed
  if (total === 0) return 0

  let score = 0

  const absentRatio = signals.faceAbsentCount / total
  if (absentRatio > 0.5) score += 40
  else if (absentRatio > 0.2) score += 20

  if (signals.multipleFacesCount > 2) score += 35

  const phoneRatio = signals.phoneDetectedCount / total
  if (phoneRatio > 0.3) score += 40
  else if (phoneRatio > 0.1) score += 20

  const gazeRatio = signals.gazeAwayCount / total
  if (gazeRatio > 0.6) score += 25
  else if (gazeRatio > 0.3) score += 10

  return Math.min(score, 100)
}

export function buildReasons() {
  const reasons = []
  const total = signals.framesAnalyzed
  if (total === 0) return reasons

  const absentRatio = signals.faceAbsentCount / total
  if (absentRatio > 0.5)
    reasons.push(`Face absent in ${Math.round(absentRatio * 100)}% of frames`)

  if (signals.multipleFacesCount > 2)
    reasons.push(`Multiple faces detected ${signals.multipleFacesCount} times`)

  const gazeRatio = signals.gazeAwayCount / total
  if (gazeRatio > 0.4)
    reasons.push(`Gaze away ${Math.round(gazeRatio * 100)}% of time`)

  return reasons
}

export function updateSamplingRate() {
  if (currentRisk < 30) samplingInterval = 2000
  else if (currentRisk < 60) samplingInterval = 1000
  else if (currentRisk < 80) samplingInterval = 500
  else samplingInterval = 200
  console.log("sampling rate:", samplingInterval + "ms")
}

function checkForFlag() {
  if (currentRisk > 60) {
    if (!activeIncidentId) {
      activeIncidentId = Date.now()
      incidentStartTime = performance.now() * 1000  // ← set here only
      
      const list = document.getElementById("incidents-list")
      const empty = document.getElementById("empty-state")
      if (empty) empty.remove()

      const msg = {
        id: activeIncidentId,
        name: getIncidentName(),
        timestamp: incidentStartTime,
        belief: currentRisk / 100,
        proof: null
      }

      const card = window.createIncidentCard(msg, true)
      list.insertBefore(card, list.firstChild)
      document.getElementById("incident-count").textContent = ++window._incidentCount || 1
      document.getElementById("incident-count").style.display = "inline"
      console.warn("⚠️ FLAG RAISED:", { riskScore: currentRisk, reasons: buildReasons() })
    }
  } else if (currentRisk < 30 && activeIncidentId) {
    const card = document.getElementById(`card-${activeIncidentId}`)
    if (card) {
      window.closeIncidentCard(card, {
        id: activeIncidentId,
        startedAt: incidentStartTime,  // ← use saved start time
        timestamp: performance.now() * 1000,
        belief: currentRisk / 100,
        proof: null
      })
    }
    activeIncidentId = null
  }
}

export function updateSignals(results) {
  signals.framesAnalyzed++
  const total = signals.framesAnalyzed || 1

  results.forEach(r => {
    if (r.condition === 'PERSON_MISSING' && r.state !== 'OK') signals.faceAbsentCount++
    if (r.condition === 'EXTRA_PERSON'   && r.state !== 'OK') signals.multipleFacesCount++
    if (r.condition === 'PHONE'          && r.state !== 'OK') signals.phoneDetectedCount++
  })

  console.log("signals updated:", signals)

  window.setBeliefBar('bar-person', 'val-person', signals.faceAbsentCount / total)
  window.setBeliefBar('bar-multi', 'val-multi', signals.multipleFacesCount / total)
  window.setBeliefBar('bar-phone', 'val-phone', signals.phoneDetectedCount / total)

 window.setPill('pill-person', signals.faceAbsentCount / total > 0.3)
window.setPill('pill-multi', signals.multipleFacesCount > 0)
window.setPill('pill-phone', signals.phoneDetectedCount / total > 0.1)
}

export function updateRiskScore(windowScore) {
  if (windowScore > 0) {
    // behavior is bad - add more each consecutive window
    currentRisk = Math.min(100, currentRisk + windowScore * 0.5)
  } else {
    // behavior is normal - decay slowly
    currentRisk = currentRisk * 0.6
  }
  
  currentRisk = Math.round(currentRisk)
  console.log("current risk score:", currentRisk)
  updateSamplingRate()
  checkForFlag()
}
export function getIncidentName() {
  const total = signals.framesAnalyzed || 1
  if (signals.faceAbsentCount / total > 0.3) return "no_person_visible"
  if (signals.phoneDetectedCount / total > 0.1) return "cell_phone_visible"
  if (signals.multipleFacesCount > 2) return "multiple_persons"
  return "no_person_visible"
}

// score window every 10 seconds
setInterval(() => {
  const windowScore = scoreWindow()
  console.log("window score:", windowScore)
  updateRiskScore(windowScore)

  // reset AFTER scoring
  signals = {
    framesAnalyzed: 0,
    faceAbsentCount: 0,
    multipleFacesCount: 0,
    gazeAwayCount: 0,
    phoneDetectedCount: 0  // add here too

  }
}, 10000)



window._signals = signals
window._currentRisk = () => currentRisk

window._setSignals = (key, val) => { signals[key] = val }