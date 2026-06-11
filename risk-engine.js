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
let suspicionStartTime = null
let lastSuspiciousTime = null
let lastPhoneZone = null
let lastPersonZones = []
let positionHistory = []
let conditionDurations = {
  phoneVisible: 0,
  personAbsent: 0,
  multiPerson: 0,
  candidateAtEdge: 0
}
let lastBehavioralFlagTime = null
let behavioralClearStartedAt = null
const BEHAVIORAL_COOLDOWN = 60000
const BEHAVIORAL_RESOLVE_GRACE = 8000
const SCORE_INTERVAL_MS = 5000
let activeBehavioralFlag = false
let lastBehavioralFlagId = null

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
}

function getCandidateBaseline() {
  if (positionHistory.length < 10) return null
  const centerCount = positionHistory.filter(p => p.zone === 'center').length
  return centerCount / positionHistory.length
}

function getCandidateMovement() {
  if (positionHistory.length < 5) return null
  const recent = positionHistory.slice(-5)
  const older = positionHistory.slice(-15, -5)
  if (older.length === 0) return null
  const olderCenterRatio = older.filter(p => p.zone === 'center').length / older.length
  const recentEdgeRatio = recent.filter(p => p.zone !== 'center').length / recent.length
  if (olderCenterRatio > 0.6 && recentEdgeRatio > 0.5) {
    const edgeZone = recent.find(p => p.zone !== 'center')?.zone
    return `Candidate moved from center to ${edgeZone} of frame`
  }
  return null
}

function generateFlagContext() {
  const total = signals.framesAnalyzed || 1
  const absentRatio = signals.faceAbsentCount / total
  const phoneRatio = signals.phoneDetectedCount / total
  const movement = getCandidateMovement()

  if (phoneRatio > 0.3 && absentRatio > 0.3) {
    return {
      type: "CRITICAL", emoji: "🔴", severity: "HIGH",
      description: `Phone detected${lastPhoneZone ? " at " + lastPhoneZone : ""} while candidate absent — correlated threat`,
      correlated: true
    }
  }
  if (signals.multipleFacesCount > 2 && phoneRatio > 0.1) {
    return {
      type: "CRITICAL", emoji: "🔴", severity: "HIGH",
      description: "Multiple persons and device detected simultaneously — correlated threat",
      correlated: true
    }
  }
  if (movement && phoneRatio > 0.1) {
    return {
      type: "CRITICAL", emoji: "🔴", severity: "HIGH",
      description: `${movement} while phone visible — correlated threat`,
      correlated: true
    }
  }
  if (phoneRatio > 0.3) {
    return {
      type: "DEVICE", emoji: "🟠", severity: "HIGH",
      description: `Phone visible${lastPhoneZone ? " at " + lastPhoneZone + " of frame" : ""} for ${conditionDurations.phoneVisible} seconds`,
      correlated: false
    }
  }
  if (signals.multipleFacesCount > 2) {
    const zone = lastPersonZones[1] ? " at " + lastPersonZones[1] + " of frame" : ""
    return {
      type: "PRESENCE", emoji: "🟡", severity: "MEDIUM",
      description: `Second person detected${zone} for ${conditionDurations.multiPerson} consecutive seconds`,
      correlated: false
    }
  }
  if (absentRatio > 0.5) {
    return {
      type: "PRESENCE", emoji: "🟡", severity: "MEDIUM",
      description: `Candidate absent from frame for ${conditionDurations.personAbsent} seconds`,
      correlated: false
    }
  }
  if (movement) {
    return {
      type: "BEHAVIORAL", emoji: "🔵", severity: "LOW",
      description: movement,
      correlated: false
    }
  }
  if (conditionDurations.candidateAtEdge >= 8) {
    return {
      type: "BEHAVIORAL", emoji: "🔵", severity: "LOW",
      description: `Candidate positioned at ${lastPersonZones[0] || 'edge'} of frame for ${Math.round(conditionDurations.candidateAtEdge)} seconds — not centered`,
      correlated: false
    }
  }
  return {
    type: "ANOMALY", emoji: "⚪", severity: "LOW",
    description: "Suspicious behavioral pattern detected",
    correlated: false
  }
}

export function checkForFlag() {
  if (currentRisk > 60) {
    if (!activeIncidentId) {
      activeIncidentId = Date.now()
      const context = generateFlagContext()
      incidentStartTime = performance.now() * 1000

      const list = document.getElementById("incidents-list")
      const empty = document.getElementById("empty-state")
      if (empty) empty.remove()

      const msg = {
        id: activeIncidentId,
        name: getIncidentName(),
        flagType: context.type,
        emoji: context.emoji,
        description: context.description,
        correlated: context.correlated,
        timestamp: incidentStartTime,
        startTime: suspicionStartTime || window.realTime(),
        belief: currentRisk / 100,
        proof: null,
        severity: context.severity
      }

      const card = window.createIncidentCard(msg, true)
      list.insertBefore(card, list.firstChild)
      window.addFlag(msg)
      document.getElementById("incident-count").textContent = ++window._incidentCount || 1
      document.getElementById("incident-count").style.display = "inline"
    }
  } else if (currentRisk < 30 && activeIncidentId && !activeBehavioralFlag) {
    const card = document.getElementById(`card-${activeIncidentId}`)
    if (card) {
      window.closeIncidentCard(card, {
        id: activeIncidentId,
        startedAt: suspicionStartTime || window.realTime(),
        timestamp: lastSuspiciousTime || window.realTime(),
        belief: currentRisk / 100,
        proof: null
      })
      window.removeFlag(activeIncidentId)
    }
    activeIncidentId = null
  }
}

export function updateSignals(results, phoneRawConf = 0, phoneZone = null, personZones = [], rawPersonCount = 0) {
  signals.framesAnalyzed++
  const total = signals.framesAnalyzed || 1

const extraPersonActive = rawPersonCount > 1 || results.some(r => r.condition === 'EXTRA_PERSON' && r.state !== 'OK')
const anyPersonDetected = rawPersonCount >= 1  
const phoneActive = phoneRawConf > 0.35

  results.forEach(r => {
    if (r.condition === 'PERSON_MISSING' && r.state !== 'OK' && !extraPersonActive && !phoneActive && !anyPersonDetected) signals.faceAbsentCount++
    if (r.condition === 'EXTRA_PERSON' && r.state !== 'OK') signals.multipleFacesCount++
    if (phoneRawConf > 0.35) signals.phoneDetectedCount++

  })

  if (phoneZone) lastPhoneZone = phoneZone
  if (personZones.length > 0) lastPersonZones = personZones

  if (lastPersonZones.length > 0) {
    positionHistory.push({ zone: lastPersonZones[0], time: window.realTime() })
    if (positionHistory.length > 30) positionHistory.shift()
  }

  if (signals.phoneDetectedCount > 0) conditionDurations.phoneVisible += (samplingInterval / 1000)
  else conditionDurations.phoneVisible = 0

  if (signals.faceAbsentCount > 0) conditionDurations.personAbsent += (samplingInterval / 1000)
  else conditionDurations.personAbsent = 0

  if (signals.multipleFacesCount > 0) conditionDurations.multiPerson += (samplingInterval / 1000)
  else conditionDurations.multiPerson = 0

  const currentZone = personZones.length > 0 ? personZones[0] : 'center'
  if (currentZone !== 'center') conditionDurations.candidateAtEdge += (samplingInterval / 1000)
  else conditionDurations.candidateAtEdge = 0

  const isSuspicious = signals.faceAbsentCount > 0 ||
    signals.phoneDetectedCount > 0 ||
    signals.multipleFacesCount > 0
  if (isSuspicious) lastSuspiciousTime = window.realTime()

  window.setBeliefBar('bar-person', 'val-person', signals.faceAbsentCount / total)
  window.setBeliefBar('bar-multi', 'val-multi', signals.multipleFacesCount / total)
  window.setBeliefBar('bar-phone', 'val-phone', signals.phoneDetectedCount / total)
  window.setPill('pill-person', signals.faceAbsentCount / total > 0.3)
  window.setPill('pill-multi', signals.multipleFacesCount > 0)
  window.setPill('pill-phone', signals.phoneDetectedCount / total > 0.1)
  console.log("signals:", JSON.stringify(signals), "risk:", currentRisk)
}

export function updateRiskScore(windowScore) {
  if (windowScore > 0) {
    currentRisk = Math.min(100, Math.max(windowScore, currentRisk + windowScore * 0.35))
  } else {
    currentRisk = currentRisk * 0.72
    if (currentRisk < 10) suspicionStartTime = null
  }

  currentRisk = Math.round(currentRisk)

  if (currentRisk >= 30 && !suspicionStartTime) {
    suspicionStartTime = window.realTime()
  }

  const now = Date.now()
  const cooldownPassed = !lastBehavioralFlagTime || (now - lastBehavioralFlagTime > BEHAVIORAL_COOLDOWN)
  const baseline = getCandidateBaseline()
  const isAbnormal = baseline !== null && baseline > 0.7

  if (conditionDurations.candidateAtEdge >= 15 && isAbnormal) {
    behavioralClearStartedAt = null
    if (!activeIncidentId && cooldownPassed) {
      const context = generateFlagContext()
      if (context.type === 'BEHAVIORAL') {
        lastBehavioralFlagTime = now
        triggerBehavioralFlag(context)
      }
    }
  } else if (activeBehavioralFlag) {
    if (!behavioralClearStartedAt) behavioralClearStartedAt = now
    if (now - behavioralClearStartedAt >= BEHAVIORAL_RESOLVE_GRACE) {
      resolveBehavioralFlag()
    }
  }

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

export function triggerBehavioralFlag(context) {
  if (activeIncidentId) return
  activeIncidentId = Date.now()
  incidentStartTime = performance.now() * 1000
  activeBehavioralFlag = true
  lastBehavioralFlagId = activeIncidentId

  const list = document.getElementById("incidents-list")
  const empty = document.getElementById("empty-state")
  if (empty) empty.remove()

  const msg = {
    id: activeIncidentId,
    name: "no_person_visible",
    flagType: context.type,
    emoji: context.emoji,
    description: context.description,
    correlated: context.correlated,
    timestamp: incidentStartTime,
    startTime: suspicionStartTime || window.realTime(),
    belief: currentRisk / 100,
    proof: null,
    severity: context.severity
  }

  const card = window.createIncidentCard(msg, true)
  list.insertBefore(card, list.firstChild)
  window.addFlag(msg)
}

function resolveBehavioralFlag() {
  const id = lastBehavioralFlagId
  if (!id) return
  const card = document.getElementById(`card-${id}`)
  if (card) {
    window.closeIncidentCard(card, {
      id,
      startedAt: suspicionStartTime || window.realTime(),
      timestamp: window.realTime(),
      belief: currentRisk / 100,
      proof: null
    })
  }
  window.removeFlag(id)
  activeBehavioralFlag = false
  behavioralClearStartedAt = null
  activeIncidentId = null
  lastBehavioralFlagId = null
}

setInterval(() => {
  const windowScore = scoreWindow()
  updateRiskScore(windowScore)
  signals = {
    framesAnalyzed: 0,
    faceAbsentCount: 0,
    multipleFacesCount: 0,
    gazeAwayCount: 0,
    phoneDetectedCount: 0
  }
}, SCORE_INTERVAL_MS)

window._signals = signals
window._currentRisk = () => currentRisk
window._getRisk = () => currentRisk
window._setSignals = (key, val) => { signals[key] = val }
window._positionHistory = () => positionHistory
window._conditionDurations = () => conditionDurations
window._getCandidateMovement = getCandidateMovement