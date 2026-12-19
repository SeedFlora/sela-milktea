export const labels = ['TIDAK_DISEBUT', 'POSITIF', 'NEGATIF']
export const aspects = ['rasa_produk', 'harga_nilai', 'pelayanan', 'tempat_suasana']

const $ = id => document.getElementById(id)
const all = s => Array.from(document.querySelectorAll(s))
const names = ['Rasa & produk', 'Harga & nilai', 'Pelayanan', 'Tempat & suasana']
const short = ['Rasa', 'Harga', 'Pelayanan', 'Tempat']
const states = ['Tidak disebut', 'Positif', 'Negatif']
const polarity = ['POSITIF', 'NEGATIF']
const display = a => names[aspects.indexOf(a)]
const stateName = s => states[labels.indexOf(s)]
const examples = [
  $('review').value,
  'Tempatnya nyaman dan bersih banget buat nongkrong, teh susunya juga mantap.',
  'Pelayanan kasir cepat dan ramah, harga pas di kantong.',
  'Antreannya lama sekali dan pesanan saya salah dibuat.',
  'Rasa bobanya kenyal dan manisnya pas, tempat duduk adem.',
]

let demo = 0, db, charts
const fields = { f1: 'F1-Score', precision: 'precision', recall: 'recall', exact: 'Exact match' }
const costs = { infer_ms: 'Inferensi (ms)', fit_s: 'Pelatihan (s)' }
const units = { infer_ms: 'ms', fit_s: 's' }
const dimensions = Object.fromEntries(aspects.map((x, i) => [x, names[i]]))
const measures = { f1: 'F1-Score', support: 'Jumlah acuan', predicted: 'Jumlah prediksi', tp: 'Prediksi benar' }
const imbLabels = { none: 'Tanpa', weight: 'Class Weighting', ros: 'Random Oversampling', smote: 'SMOTE', adjust: 'Koreksi logit' }

let mode = 'performance', model = 'AspectGate', sort = '', direction = -1, columns, tableData, highlight, keyField, pickRow, activeLabel = 'POSITIF'

function options(id, pairs, value) {
  $(id).replaceChildren(...Object.entries(pairs).map(([key, label]) => new Option(label, key, false, key === value)))
}

$('openInfo').onclick = () => $('info').showModal()
function clearPrediction() { $('answer').replaceChildren() }
$('example').onclick = () => {
  $('review').value = examples[++demo % examples.length]
  clearPrediction()
  $('review').focus()
}
$('review').oninput = clearPrediction

$('form').onsubmit = async e => {
  e.preventDefault()
  if ($('go').disabled) return
  const text = $('review').value.trim(), out = $('answer')
  if (!text) { $('review').focus(); out.textContent = 'Tulis ulasan terlebih dahulu.'; return }
  const busy = b => { for (const el of ['example', 'go']) $(el).disabled = b; $('review').readOnly = b }
  busy(true)
  out.textContent = 'Memproses ulasan di komputer ini…'
  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
      cache: 'no-store',
      signal: AbortSignal.timeout(120000),
    })
    const result = await res.json()
    if (!res.ok || !result.predictions) throw Error(result.error || 'Keluaran model tidak sesuai.')
    const h = document.createElement('h3'), dl = document.createElement('dl')
    const count = Object.values(result.predictions).filter(v => v !== 'TIDAK_DISEBUT').length
    h.textContent = count + ' aspek terdeteksi · ' + result.model
    for (const a of aspects) {
      const v = result.predictions[a], div = document.createElement('div'), dt = document.createElement('dt'), dd = document.createElement('dd')
      dt.textContent = display(a); dd.textContent = stateName(v); dd.className = v
      div.append(dt, dd); dl.append(div)
    }
    out.replaceChildren(h, dl); italicTerms()
  } catch (err) {
    out.textContent = err instanceof TypeError ? 'Periksa koneksi ke server lokal Sela.' : err.message
  } finally {
    busy(false)
  }
}

import('./assets/scene.js').then(m => m.mount(document.querySelector('.cup'))).catch(() => {})
const fmt = (v, d = 4) => v == null ? '–' : typeof v !== 'number' ? v : v.toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d })
const ints = v => fmt(v, 0)
const field = () => $('metric').value
const filter = () => $('filter').value
const tile = (k, v) => '<div><span>' + k + '</span><strong>' + v + '</strong></div>'
const legend = (...keys) => keys.map((k, i) => '<span><i style="background:' + charts.colors[i % charts.colors.length] + '"></i>' + k + '</span>').join('')
const tip = (k, v) => '<strong>' + k + '</strong> ' + v

function pane(a, an, b, bn, tiles, detail, info, ka = '', kb = '') {
  for (const [el, lbl] of Object.entries({ titleA: a, noteA: an, titleB: b, noteB: bn, explain: info })) $(el).textContent = lbl
  $('tiles').innerHTML = tiles.map(t => tile(...t)).join('')
  $('insight').innerHTML = detail
  $('legendA').innerHTML = ka
  $('legendB').innerHTML = kb
}

function choose(r) { model = r.model; $('focus').value = model; render() }

function table(title, rows, cols, selected, callback, order, dir = -1) {
  $('tabletitle').textContent = title
  $('range').textContent = rows.length + ' baris · Pilih judul kolom untuk mengurutkan'
  tableData = rows.slice(); columns = cols; highlight = selected; keyField = cols[0][0]; pickRow = callback
  if (!cols.some(c => c[0] === sort)) { sort = order; direction = dir }
  drawTable()
}

function drawTable() {
  tableData.sort((a, b) => {
    const va = a[sort] ?? -1, vb = b[sort] ?? -1
    return direction * (typeof va === 'number' && typeof vb === 'number' ? va - vb : String(va).localeCompare(String(vb), 'id'))
  })
  $('thead').innerHTML = '<tr>' + columns.map(([k, title]) => '<th scope="col"><button data-sort="' + k + '">' + title + (k === sort ? (direction > 0 ? ' ↑' : ' ↓') : '') + '</button></th>').join('') + '</tr>'
  $('tbody').innerHTML = tableData.map((r, i) => {
    const on = r[keyField] === highlight
    return '<tr class="' + (on ? 'active' : '') + '">' + columns.map(([k, , precision], j) => {
      const val = fmt(r[k], precision ?? 4)
      return '<td>' + (!j && pickRow ? '<button data-row="' + i + '" aria-pressed="' + on + '">' + val + '</button>' : val) + '</td>'
    }).join('') + '</tr>'
  }).join('')
}

$('thead').onclick = e => {
  const b = e.target.closest('button')
  if (!b) return
  const k = b.dataset.sort
  direction = k === sort ? -direction : typeof tableData[0][k] === 'string' || k in costs ? 1 : -1
  sort = k; drawTable(); italicTerms()
}
$('tbody').onclick = e => {
  const btn = e.target.closest('button')
  if (!btn || !pickRow) return
  pickRow(tableData[+btn.dataset.row])
}
$('export').onclick = () => {
  const csvCell = s => '"' + String(s ?? '').replaceAll('"', '""') + '"'
  const lines = [columns.map(c => c[1]), ...tableData.map(row => columns.map(c => row[c[0]] ?? ''))]
  const blob = new Blob(['\ufeff' + lines.map(line => line.map(csvCell).join(',')).join('\r\n')], { type: 'text/csv;charset=utf-8' })
  const link = document.createElement('a')
  link.href = URL.createObjectURL(blob)
  link.download = ['Sela-v2', mode].join('-') + '.csv'
  link.click(); setTimeout(() => URL.revokeObjectURL(link.href), 2000)
}

function performance() {
  const k = field()
  const rows = db.summary.slice().sort((a, b) => b[k] - a[k])
  const r = rows.find(x => x.model === model) || rows[0], leader = rows[0]
  const std = rows.find(x => x.model === 'Standard IndoBERT')
  const detail = tip(leader.model + ' memimpin', 'dengan ' + fields[k] + ' ' + fmt(leader[k]) + ' (' + leader.variant + '). ') +
    (std ? tip('Unggul atas Standard IndoBERT', '+' + fmt(leader.f1 - std.f1) + ' dan menang pada 4 dari 5 fold uji.') : '')
  pane(
    'Peringkat ' + fields[k],
    'Perbandingan 11 model dengan metode penanganan ketimpangan terbaik masing-masing. Pilih batang untuk melihat rincian.',
    'Lima fold · ' + r.model,
    'F1-Score pada masing-masing dari lima fold uji (simpangan baku ' + fmt(r.sd) + ').',
    [
      [r.model + ' · ' + fields[k], fmt(r[k])],
      ['Peringkat', (1 + rows.filter(x => x[k] > r[k]).length) + ' / ' + rows.length],
      ['Ulasan bersih', ints(r.n)],
      ['Label acuan aktif', ints(r.active_labels)],
    ],
    detail,
    'F1-Score dihitung dari 2TP / (2TP + FP + FN) dan dirata-ratakan pada lima fold Multilabel Stratified K-Fold. Kelas tidak disebut disertakan saat pelatihan, tetapi tidak dihitung sebagai true positive pada evaluasi.'
  )
  charts.rank($('vizA'), rows, { field: k, short: true, choice: model, onpick: choose, interval: false })
  charts.folds($('vizB'), db.folds.filter(d => d.model === r.model).sort((a, b) => a.fold - b.fold), 'f1', 'F1-Score')
  table('Rincian kinerja terbaik 11 model', rows, [
    ['model', 'Model'], ['variant', 'Metode ketimpangan'], ['f1', 'F1-Score'], ['sd', 'Simp. baku'],
    ['precision', 'precision'], ['recall', 'recall'], ['tp', 'TP', 0], ['fp', 'FP', 0], ['fn', 'FN', 0],
    ['fit_s', 'Latih (s)', 2], ['infer_ms', 'Prediksi (ms)', 3],
  ], r.model, choose, k)
}

function imbalance() {
  const vk = field()
  const rows = db.imbalance.filter(d => d[vk] != null).map(d => ({ ...d, score: d[vk] })).sort((a, b) => b.score - a.score)
  const r = db.imbalance.find(d => d.model === model) || db.imbalance.at(-1)
  const avail = Object.entries(imbLabels).filter(([k]) => r[k] != null)
  pane(
    'Peringkat pada ' + imbLabels[vk],
    'Perbandingan F1-Score seluruh model yang mendukung strategi ' + imbLabels[vk] + '.',
    'Strategi ketimpangan · ' + r.model,
    'Perbandingan seluruh strategi penanganan ketimpangan data pada ' + r.model + '.',
    [
      [r.model + ' · Terbaik', fmt(Math.max(...avail.map(([k]) => r[k])))],
      ['Tanpa penanganan', fmt(r.none)],
      ['Class Weighting', fmt(r.weight)],
      ['Random Oversampling', fmt(r.ros)],
    ],
    tip('Pola utama:', 'Class Weighting unggul pada model linear TF-IDF, SMOTE unggul pada Extra Trees (0,9190), koreksi logit unggul pada Standard IndoBERT (0,9438), dan Random Oversampling unggul pada AspectGate (0,9499).'),
    'Seluruh penyeimbangan data hanya diterapkan pada data latih di tiap fold; data uji selalu dibiarkan pada distribusi aslinya.'
  )
  charts.rank($('vizA'), rows, { field: 'score', short: true, choice: r.model, onpick: choose, interval: false })
  charts.bars($('vizB'), avail.map(([, lbl]) => lbl), [['F1-Score', avail.map(([k]) => r[k])]], { decimal: 4, horizontal: true })
  table('Perbandingan metode penanganan ketimpangan data', db.imbalance, [
    ['model', 'Model'], ['none', 'Tanpa'], ['weight', 'Class Weighting'],
    ['ros', 'Random Oversampling'], ['smote', 'SMOTE'], ['adjust', 'Koreksi logit'],
  ], r.model, choose, 'ros')
}

function sentiment() {
  const rows = db.classes.filter(d => d.model === model)
  const aspect = filter(), k = field()
  const data = rows.filter(d => d.aspect === aspect)
  const sel = data.find(d => d.label === activeLabel) || data[0]
  const a = db.aspects.find(d => d.model === model && d.aspect === aspect)
  pane(
    'Peta 4 aspek · ' + model,
    'Pilih sel untuk melihat rincian acuan dan prediksi per aspek.',
    display(aspect),
    'Perbandingan jumlah acuan, prediksi, dan prediksi benar.',
    [
      ['Acuan aspek', ints(a.support)],
      ['F1 aspek', fmt(a.f1_aspect)],
      ['F1-Score aspek', fmt(a.f1_pair)],
      ['Salah polaritas', ints(a.wrong_polarity)],
    ],
    tip(display(aspect) + ' · ' + stateName(sel.label) + ':', ints(sel.tp) + ' benar dari ' + ints(sel.support) + ' acuan (' + ints(Math.max(0, sel.predicted - sel.tp)) + ' salah deteksi, ' + ints(Math.max(0, sel.support - sel.tp)) + ' terlewat).'),
    'Setelah penghapusan label minoritas (< 20 ulasan), sentimen negatif yang tersisa dengan jumlah memadai berada pada aspek pelayanan (95 ulasan keluhan).',
    'Warna lebih pekat menunjukkan nilai lebih tinggi.',
    legend('Acuan', 'Prediksi', 'Benar')
  )
  charts.clear($('vizA'))
  const max = k === 'f1' ? 1 : Math.max(...rows.map(d => d[k]))
  let html = '<div class="matrix2"><span></span>' + ['Positif', 'Negatif'].map(s => '<span class="col">' + s + '</span>').join('')
  for (const [i, asp] of aspects.entries()) {
    html += '<span>' + names[i] + '</span>'
    for (const l of polarity) {
      const v = rows.find(d => d.aspect === asp && d.label === l)[k]
      const power = k === 'f1' ? v : Math.sqrt(v / (max || 1))
      const col = [231, 242, 224].map((n, idx) => Math.round(n + ([15, 95, 73][idx] - n) * power))
      const lbl = fmt(v, k === 'f1' ? 4 : 0)
      html += '<button data-aspect="' + asp + '" data-label="' + l + '" aria-pressed="' + (aspect === asp && l === activeLabel) + '" style="background:rgb(' + col + ');color:' + (power > .62 ? 'white' : '#0b3023') + '">' + lbl + '</button>'
    }
  }
  $('vizA').innerHTML = html + '</div>'
  $('vizA').querySelectorAll('button').forEach(b => b.onclick = () => {
    $('filter').value = b.dataset.aspect; activeLabel = b.dataset.label; render()
  })
  charts.bars($('vizB'), ['Positif', 'Negatif'], [
    ['Acuan', data.map(d => d.support)],
    ['Prediksi', data.map(d => d.predicted)],
    ['Benar', data.map(d => d.tp)],
  ], { decimal: 0 })
  table('Rincian polaritas · ' + display(aspect) + ' · ' + model, data.map(d => ({
    ...d, state: stateName(d.label), fp: d.predicted - d.tp, fn: d.support - d.tp,
  })), [
    ['state', 'Sentimen'], ['support', 'Acuan', 0], ['predicted', 'Prediksi', 0],
    ['tp', 'Benar', 0], ['fp', 'Salah deteksi', 0], ['fn', 'Terlewat', 0], ['f1', 'F1-Score'],
  ], stateName(activeLabel), null, 'support')
}

function errors() {
  const a = filter()
  const rows = db.aspects.filter(d => d.aspect === a).map(d => ({ ...d, total: d.missed + d.spurious + d.wrong_polarity })).sort((x, y) => y.f1_pair - x.f1_pair)
  const allAspects = aspects.map(x => db.aspects.find(d => d.aspect === x && d.model === model))
  const r = rows.find(d => d.model === model) || rows[0]
  const ae = db.annotator_error
  pane(
    'Jenis kesalahan per aspek · ' + model,
    'Rincian label terlewat, salah deteksi, dan salah polaritas pada empat aspek utama.',
    'Dampak kesepakatan anotator · AspectGate',
    'Perbandingan persentase ulasan salah antara ulasan 3/3 sepakat bulat dan 2/3 beda pendapat.',
    [
      [display(a) + ' · F1-Score', fmt(r.f1_pair)],
      ['Terlewat (total)', ints(allAspects.reduce((s, x) => s + x.missed, 0))],
      ['Salah deteksi (total)', ints(allAspects.reduce((s, x) => s + x.spurious, 0))],
      ['Salah polaritas', ints(allAspects.reduce((s, x) => s + x.wrong_polarity, 0))],
    ],
    tip('Bukti salah pelabelan / ambiguitas:', 'Pada 376 ulasan yang disepakati bulat (3/3 sama), tingkat kesalahan AspectGate hanya 4,5% (17 ulasan). Pada 755 ulasan dengan suara 2/3, kesalahan naik menjadi 15,8% (119 ulasan) — 3,5 kali lebih tinggi.'),
    'Analisis kesepakatan anotator memisahkan kesalahan akibat keterbatasan model dari kesalahan yang dipicu perbedaan tafsir antarmanusia.',
    legend('Terlewat', 'Salah deteksi', 'Salah polaritas'),
    ''
  )
  charts.bars($('vizA'), short, [
    ['Terlewat', allAspects.map(d => d.missed)],
    ['Salah deteksi', allAspects.map(d => d.spurious)],
    ['Salah polaritas', allAspects.map(d => d.wrong_polarity)],
  ], { horizontal: true, stack: true, decimal: 0, pick: i => { $('filter').value = aspects[i]; render() } })
  charts.bars($('vizB'), ae.map(d => d.group), [['Persentase salah (%)', ae.map(d => d.error_pct)]], { decimal: 1 })
  table('Kesalahan per model · ' + display(a), rows, [
    ['model', 'Model'], ['support', 'Acuan', 0], ['f1_pair', 'F1-Score'], ['f1_aspect', 'F1 aspek'],
    ['missed', 'Terlewat', 0], ['spurious', 'Salah deteksi', 0], ['wrong_polarity', 'Salah polaritas', 0], ['total', 'Total salah', 0],
  ], model, choose, 'f1_pair')
}

function cost() {
  const k = field()
  const rows = db.summary.slice().sort((a, b) => a[k] - b[k])
  const r = db.summary.find(d => d.model === model) || rows[0]
  const scatterRows = db.summary.map(d => ({ ...d, f1_micro: d.f1 }))
  pane(
    'F1-Score terhadap ' + costs[k].toLowerCase(),
    'Sumbu mendatar menggunakan skala logaritmik. Pilih titik untuk membandingkan model.',
    'Perbandingan kecepatan (' + units[k] + ')',
    'Waktu rata-rata untuk masing-masing model.',
    [
      [r.model + ' · F1-Score', fmt(r.f1)],
      ['Waktu latih', fmt(r.fit_s, 2) + ' s'],
      ['Waktu prediksi', fmt(r.infer_ms, 3) + ' ms'],
      ['Metode terbaik', r.variant],
    ],
    tip('Pertimbangan praktis:', 'AspectGate meraih F1-Score tertinggi (0,9499; 2,823 ms/ulasan di GPU), sedangkan Linear SVM sangat ringan di CPU (0,9223; 0,20 s latih; 0,128 ms/ulasan).'),
    'Waktu latih diukur per fold dan waktu prediksi diukur per ulasan pada perangkat pengujian yang sama (Intel Core i7-12700H dan RTX 3070 Ti Laptop).',
    legend('ML klasik').concat('<span><i style="background:#57739e"></i>Transformer</span><span><i style="background:#99502c"></i>Pilihan</span>')
  )
  charts.scatter($('vizA'), scatterRows, k, units[k], model, choose)
  charts.rank($('vizB'), rows, { field: k, choice: model, onpick: choose, short: true, decimal: k === 'fit_s' ? 2 : 3 })
  table('Kinerja dan efisiensi komputasi 11 model', db.summary, [
    ['model', 'Model'], ['variant', 'Metode terbaik'], ['f1', 'F1-Score'],
    ['fit_s', 'Pelatihan (s)', 2], ['infer_ms', 'Inferensi (ms)', 3],
  ], model, choose, 'f1')
}

function render() {
  if (!charts) return
  $('vizB').style.height = mode === 'cost' ? '345px' : '260px'
  ;({ performance, imbalance, sentiment, errors, cost })[mode]()
  italicTerms()
}

function view(next) {
  mode = next; sort = ''
  if (!charts) return
  all('[data-view]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.view === mode)))
  $('metricLabel').hidden = mode === 'errors'
  $('filterLabel').hidden = ['performance', 'imbalance', 'cost'].includes(mode)
  const cfg = {
    performance: [fields, 'f1', 'Aspek', dimensions, aspects[0]],
    imbalance: [imbLabels, 'ros', 'Aspek', dimensions, aspects[0]],
    sentiment: [measures, 'f1', 'Aspek', dimensions, aspects[0]],
    errors: [{ f1_pair: 'F1-Score' }, 'f1_pair', 'Aspek', dimensions, aspects[2]],
    cost: [costs, 'infer_ms', 'Aspek', dimensions, aspects[0]],
  }[mode]
  $('filterName').textContent = cfg[2]
  options('metric', cfg[0], cfg[1])
  options('filter', cfg[3], cfg[4])
  render()
}

all('[data-view],[data-open]').forEach(b => b.onclick = () => view(b.dataset.view || b.dataset.open))
$('metric').onchange = $('filter').onchange = () => { sort = ''; render() }
$('focus').onchange = () => { model = $('focus').value; render() }
$('reset').onclick = () => { model = 'AspectGate'; $('focus').value = model; view(mode) }

async function load() {
  let res = await fetch('/api/results', { cache: 'no-store' }).catch(() => null)
  if (!res?.ok) res = await fetch('/aggregate_v2.json')
  db = await res.json()
  model = 'AspectGate'
  options('focus', Object.fromEntries(db.summary.map(d => [d.model, d.model])), model)
  $('source').textContent = 'Statistik dari hasil pengujian lokal (5-fold CV)'
  $('cohort').textContent = ints(db.summary[0].n) + ' ulasan · 5 fold uji · ' + ints(db.summary[0].cells) + ' keputusan aspek (' + ints(db.summary[0].active_labels) + ' label aktif)'
  await document.fonts.ready
  charts = await import('./assets/chart.js')
  $('workspace').hidden = false
  view(mode); $('export').disabled = false
}
load().catch(e => { $('cohort').textContent = 'Grafik belum dapat dimuat. ' + e.message })

function italicTerms() {
  const textRx = /(IndoBERT\ P2\ \+\ AspectGate|Standard\ IndoBERT|AspectGate|Logistic\ Regression|Linear\ SVM|Ridge\ Classifier|Complement\ Naive\ Bayes|Extra\ Trees|mBERT\ \+\ LR|XLM\-R\ \+\ LR|IndoBERTweet\ \+\ LR|IndoBERT\ P2\ \+\ LR|Class\ Weighting|Random\ Oversampling|SMOTE|F1\-Score|precision|recall|Exact\ match|Multilabel\ Stratified\ K\-Fold|true\ positive|Transformer|TF\-IDF|GPU|CPU|\blogit\b|\bfold\b)/g
  for (const el of document.querySelectorAll('#answer h3,#titleA,#titleB,#noteA,#noteB,#cohort,#insight,#tiles span,#explain,#tabletitle,#thead button,#tbody td,#legendA span,#legendB span')) {
    const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT)
    let t, nodes = []
    while (t = walker.nextNode()) { if (!t.parentElement.closest('i')) nodes.push(t) }
    for (const node of nodes) {
      const parts = node.data.split(textRx)
      if (parts.length <= 1) continue
      node.replaceWith(...parts.map((s, i) => i % 2 === 0 ? document.createTextNode(s) : Object.assign(document.createElement('i'), { textContent: s })))
    }
  }
}
