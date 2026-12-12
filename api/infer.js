// ZeroGPU inference proxy. No client-supplied URLs, tokens or persistent review data.
'use strict'

const VARIANT = (process.env.SELA_VARIANT || 'C').trim().toUpperCase()
const SETTINGS = new Map([['C','calibrated'],['H','prototype'],['J','augment']])
const MODEL = 'M11 IndoBERT P2 + AspectGate (' + (SETTINGS.has(VARIANT) ? VARIANT : 'C') + ')'
const ASPECTS = ['rasa_produk', 'harga_nilai', 'pelayanan', 'tempat_suasana',
  'akses_fasilitas', 'kemasan_pengiriman']
const STATES = new Set(['TIDAK_DISEBUT', 'POSITIF', 'NEGATIF', 'NETRAL', 'CAMPURAN'])
const MAX_BYTES = 32768
const recent = []
let active = 0

function configuration() {
  if (!SETTINGS.has(VARIANT)) return null
  const origin = (process.env.SELA_SPACE || '').trim().replace(/\/$/, '')
  if (!/^https:\/\/[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.hf\.space$/.test(origin)) return null
  const token = (process.env.HF_SPACE_READ_TOKEN || '').trim()
  if (process.env.SELA_PRIVATE === '1' && !token) return null
  if (token && !/^hf_[A-Za-z0-9_-]+$/.test(token)) return null
  return {
    endpoint: origin + '/gradio_api/call/predict',
    headers: token ? {Authorization: 'Bearer ' + token} : {}
  }
}

async function readInput(req) {
  if (Number(req.headers['content-length']) > MAX_BYTES) return null
  let data = req.body
  if (data === undefined) {
    const chunks = []
    let size = 0
    for await (const chunk of req) {
      size += Buffer.byteLength(chunk)
      if (size > MAX_BYTES) return null
      chunks.push(Buffer.from(chunk))
    }
    data = Buffer.concat(chunks)
  }
  if (Buffer.isBuffer(data)) data = new TextDecoder('utf-8', {fatal: true}).decode(data)
  if (typeof data === 'string') {
    if (Buffer.byteLength(data) > MAX_BYTES) return null
    data = JSON.parse(data)
  }
  if (!data || typeof data !== 'object' || Array.isArray(data) ||
      Object.keys(data).some(k => !['text', 'consent', 'setting'].includes(k)) ||
      data.consent !== true || ('setting' in data && data.setting !== SETTINGS.get(VARIANT)) ||
      typeof data.text !== 'string' || data.text.length > 3000 ||
      /[\u0000\uD800-\uDFFF]/u.test(data.text)) return null
  return data.text.trim() || null
}

function prediction(frame) {
  const lines = frame.split(/\r?\n/)
  const type = lines.find(line => line.startsWith('event:'))?.slice(6).trim()
  if (type === 'error') throw Error('Upstream error')
  if (type !== 'complete') return null
  const payload = JSON.parse(lines.filter(line => line.startsWith('data:'))
    .map(line => line.slice(5).trimStart()).join('\n'))
  const [raw] = payload
  const value = typeof raw === 'string' ? JSON.parse(raw) : raw
  if (value?.model !== MODEL || !ASPECTS.every(a => STATES.has(value.predictions?.[a]))) {
    throw Error('Invalid model response')
  }
  return {model: MODEL, predictions: Object.fromEntries(ASPECTS.map(a => [a, value.predictions[a]]))}
}

async function readEvents(response) {
  const decoder = new TextDecoder()
  let rest = '', size = 0
  for await (const chunk of response.body) {
    size += chunk.byteLength
    if (size > 65536) throw Error('Event limit')
    rest += decoder.decode(chunk, {stream: true})
    const frames = rest.split(/\r?\n\r?\n/)
    rest = frames.pop()
    for (const frame of frames) {
      const result = prediction(frame)
      if (result) return result
    }
  }
  const result = prediction(rest + decoder.decode())
  if (!result) throw Error('No completed event')
  return result
}

module.exports = async function handler(req, res) {
  res.setHeader('Content-Type', 'application/json; charset=utf-8')
  res.setHeader('Cache-Control', 'no-store')
  res.setHeader('X-Content-Type-Options', 'nosniff')
  const send = (status, body) => {
    res.statusCode = status
    return res.end(JSON.stringify(body))
  }
  const config = configuration()
  if (req.method === 'GET') return send(200, {configured: Boolean(config), model: MODEL})
  if (req.method !== 'POST') {
    res.setHeader('Allow', 'GET, POST')
    return send(405, {error: 'Gunakan GET atau POST.'})
  }
  if (!config) return send(503, {error: 'Layanan daring belum dikonfigurasi. Pilih M02 untuk analisis lokal.'})
  if (req.headers['sec-fetch-site'] === 'cross-site' ||
      (req.headers.origin && req.headers.origin !== 'https://' + req.headers.host)) {
    return send(403, {error: 'Gunakan formulir Sela di situs ini.'})
  }
  if (!/^application\/json(?:\s*;|$)/i.test(req.headers['content-type'] || '')) {
    return send(415, {error: 'Gunakan JSON.'})
  }
  const text = await readInput(req).catch(() => null)
  if (!text) return send(400, {error: 'Masukkan 1 hingga 3.000 karakter dan setujui pengiriman untuk satu prediksi.'})

  // A local burst limit per warm instance, independent of the Space's own quota.
  const now = Date.now()
  while (recent.length && recent[0] <= now - 60000) recent.shift()
  if (active >= 4 || recent.length >= 30) return send(429, {error: 'Antrean penuh. Coba lagi dalam satu menit.'})
  active++
  recent.push(now)
  const signal = AbortSignal.timeout(85000)
  try {
    const {endpoint, headers} = config
    const submit = await fetch(endpoint, {
      method: 'POST', headers: {...headers, 'Content-Type': 'application/json'},
      body: JSON.stringify({data: [text]}), signal, redirect: 'error', cache: 'no-store'
    })
    if (submit.status === 429) return send(429, {error: 'Kuota Hugging Face sedang terbatas. Pilih M02 atau coba lagi nanti.'})
    if (!submit.ok) throw Error('Space unavailable')
    const {event_id: event} = await submit.json()
    if (typeof event !== 'string' || !/^[A-Za-z0-9_-]{1,96}$/.test(event)) throw Error('Invalid event')
    const stream = await fetch(endpoint + '/' + event, {
      headers: {...headers, Accept: 'text/event-stream'}, signal, redirect: 'error', cache: 'no-store'
    })
    if (!stream.ok) throw Error('Stream unavailable')
    return send(200, await readEvents(stream))
  } catch {
    if (signal.aborted) return send(504, {error: 'Waktu tunggu habis. Coba lagi nanti atau pilih M02.'})
    return send(503, {error: 'Hugging Face belum dapat memberi hasil. Coba lagi nanti atau pilih M02.'})
  } finally {
    active--
  }
}
