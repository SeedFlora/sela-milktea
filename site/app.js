import {classifier,labels,aspects} from './svm.mjs'

const $=id=>document.getElementById(id)
const all=s=>Array.from(document.querySelectorAll(s))
const names=['Rasa produk','Harga & nilai','Pelayanan','Tempat & suasana','Akses & fasilitas','Kemasan & pengiriman']
const short=['Rasa','Harga','Pelayanan','Tempat','Akses','Kemasan']
const states=['Tidak disebut','Positif','Negatif','Netral','Campuran']
const polarity=labels.slice(1)
const display=a=>names[aspects.indexOf(a)]
const stateName=s=>states[labels.indexOf(s)]
const examples=[$('review').value,'Kursinya nyaman dan banyak colokan, tapi tehnya kemanisan.','Harga pas di kantong, sayang tutup gelasnya bocor saat sampai.','Kasirnya ramah, pesanan cepat datang, dan rasa tehnya pas.','Bobanya enak, tapi susunya terasa hambar.']
let demo=0,predict,db,charts
const coding={augmented:'M11 · AspectGate J',calibrated:'M11 · AspectGate C',adjusted:'M11 · AspectGate E',winner:'M10 · IndoBERT',semantic:'M11 · AspectGate B',weighted:'M11 · AspectGate D',svm:'M02 · SVM'}
function options(id,pairs,value){
  $(id).replaceChildren(...Object.entries(pairs).map(([key,label])=>new Option(label,key,false,key===value)))
}
$('openInfo').onclick=()=>$('info').showModal()
function clearPrediction(){
  $('consent').checked=false
  $('answer').replaceChildren()
}
function changeEngine(){
  const remote=$('setting').value==='hf'
  $('localNote').hidden=remote
  $('remoteNote').hidden=!remote
  $('consent').required=remote
  clearPrediction()
}
window.addEventListener('pageshow',()=>{$('consent').checked=false})
$('example').onclick=()=>{
  $('review').value=examples[++demo%examples.length]
  clearPrediction()
  $('review').focus()
}
$('review').oninput=clearPrediction
$('setting').onchange=changeEngine
$('form').onsubmit=async e=>{
  e.preventDefault()
  if($('go').disabled)return
  const text=$('review').value.trim(),setting=$('setting').value,out=$('answer')
  if(!text){$('review').focus();out.textContent='Tulis ulasan terlebih dahulu.';return}
  if(setting==='hf'&&!$('consent').checked){
    $('consent').focus()
    out.textContent='Setujui pengiriman satu ulasan atau pilih M02 untuk analisis di peramban.'
    return
  }
  const busy=b=>{for(const el of ['example','go','setting','consent'])$(el).disabled=b;$('review').readOnly=b}
  busy(true)
  out.textContent=setting==='hf'?'Menunggu prediksi Hugging Face. Pemuatan awal dapat memerlukan sekitar satu menit.':
    setting==='svm'?'Menganalisis teks di peramban…':'Memproses ulasan. Pemuatan awal model lokal dapat memerlukan beberapa detik.'
  try{
    let result
    if(setting==='svm'){
      if(!predict) {
        const res=await fetch('/assets/svm.json')
        if(!res.ok)throw Error('Bobot SVM belum dibuat. Gunakan scripts/export_svm.py dengan data berizin atau coba demo di sela-aspectgate.vercel.app.')
        const chunks=await res.json()
        const bytes=Uint8Array.from(atob(chunks.join('')),c=>c.charCodeAt(0))
        if(bytes.length<128)throw Error('Bobot SVM tidak lengkap. Muat ulang halaman.')
        predict=classifier(bytes.buffer)
      }
      result=predict(text)
    }else if(setting==='hf'){
      const controller=new AbortController()
      const timer=setTimeout(()=>controller.abort(),92000)
      try{
        const res=await fetch('/api/infer',{method:'POST',headers:{'Content-Type':'application/json'},
          body:JSON.stringify({text,consent:true}),signal:controller.signal,redirect:'error',cache:'no-store'})
        const data=await res.json().catch(()=>null)
        if(!res.ok||!data?.predictions)throw Error(data?.error||'Layanan daring belum siap. Coba lagi nanti atau pilih M02.')
        result=data
      }catch(err){
        if(controller.signal.aborted)throw Error('Waktu tunggu habis. Coba lagi nanti atau pilih M02.')
        throw err
      }finally{clearTimeout(timer)}
    }else{
      if(!db?.local||!['localhost','127.0.0.1'].includes(location.hostname))throw Error('Gunakan SVM pada versi web.')
      const response=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text,setting})})
      result=await response.json()
      if(!response.ok)throw Error(result.error)
    }
    const h=document.createElement('h3'),dl=document.createElement('dl')
    const count=Object.values(result.predictions).filter(v=>v!==labels[0]).length
    h.textContent=count+' aspek terdeteksi · '+result.model
    for(const a of aspects) {
      const v=result.predictions[a],div=document.createElement('div'),dt=document.createElement('dt'),dd=document.createElement('dd')
      dt.textContent=display(a);dd.textContent=stateName(v);dd.className=v;div.append(dt,dd);dl.append(div)
    }
    out.replaceChildren(h,dl)
    if(out.getBoundingClientRect().bottom>innerHeight)out.scrollIntoView({block:'nearest'})
  }catch(err){out.textContent=err instanceof TypeError?'Periksa koneksi ke aplikasi, lalu coba lagi.':err.message}
  finally{$('consent').checked=false;busy(false)}
}

import('./assets/scene.js').then(m=>m.mount(document.querySelector('.cup'))).catch(()=>{})
const fmt=(v,d=4)=>typeof v!=='number'?v:v.toLocaleString('id-ID',{minimumFractionDigits:d,maximumFractionDigits:d})
const ints=v=>fmt(v,0)
const pct=v=>fmt(100*v,1)+'%'
const id=d=>d.model.slice(0,3)
const fields={f1_micro:'F1 mikro',f1_macro:'F1 makro',f1_aspect:'F1 aspek',p_micro:'Presisi',r_micro:'Sensitivitas',exact:'Cocok penuh'}
const scope={all:'Semua ulasan',product_confirmed:'Produk terkonfirmasi',shop_context_only:'Konteks gerai',multi:'Dua aspek atau lebih',all_six_valid:'Enam label sah'}
const costs={infer_ms:'Inferensi (ms)',fit_s:'Pelatihan (s)',ram_mib:'RAM (MiB)',gpu_mib:'GPU (MiB)'}
const units={infer_ms:'ms',fit_s:'s',ram_mib:'MiB',gpu_mib:'MiB'}
const dimensions={...Object.fromEntries(aspects.map((x,i)=>[x,names[i]]))}
const measures={f1:'F1 pasangan',support:'Jumlah acuan',predicted:'Jumlah prediksi',tp:'Prediksi benar'}
const variants=['A · Kueri bebas','B · Nama aspek','C · B + koreksi','D · B + bobot','E · D + koreksi']
let mode='performance',model,sort='',direction=-1,columns,tableData,highlight,keyField,pickRow,activeLabel='CAMPURAN'
const field=()=>$('metric').value,filter=()=>$('filter').value
const tile=(k,v)=>'<div><span>'+k+'</span><strong>'+v+'</strong></div>'
const legend=(...keys)=>keys.map((k,i)=>'<span><i style="background:'+charts.colors[i]+'"></i>'+k+'</span>').join('')
const tip=(k,v)=>'<strong>'+k+'</strong> '+v
function pane(a,an,b,bn,tiles,detail,info,ka='',kb=''){
  for(const [element,label] of Object.entries({titleA:a,noteA:an,titleB:b,noteB:bn,explain:info}))$(element).textContent=label
  $('tiles').innerHTML=tiles.map(t=>tile(...t)).join('')
  $('insight').innerHTML=detail
  $('legendA').innerHTML=ka
  $('legendB').innerHTML=kb
}
function choose(r){model=r.model;$('focus').value=model;render()}
function table(title,rows,cols,selected,callback,order,dir=-1){
  $('tabletitle').textContent=title
  $('range').textContent=rows.length+' baris · Pilih judul kolom untuk mengurutkan'
  tableData=rows.slice();columns=cols;highlight=selected;keyField=cols[0][0];pickRow=callback
  if(!cols.some(c=>c[0]===sort)){sort=order;direction=dir}
  drawTable()
}
function drawTable(){
  tableData.sort((a,b)=>direction*(typeof a[sort]==='number'?a[sort]-b[sort]:String(a[sort]).localeCompare(String(b[sort]),'id')))
  $('thead').innerHTML='<tr>'+columns.map(([k,title])=>'<th scope="col" aria-sort="'+(k!==sort?'none':direction>0?'ascending':'descending')+'"><button data-sort="'+k+'">'+title+(k===sort?(direction>0?' ↑':' ↓'):'')+'</button></th>').join('')+'</tr>'
  $('tbody').innerHTML=tableData.map((r,i)=>{
    const on=r[keyField]===highlight
    return '<tr class="'+(on?'active':'')+'">'+columns.map(([k,,precision],j)=>{
      const val=fmt(r[k],precision??4)
      return '<td>'+(!j&&pickRow?'<button data-row="'+i+'" aria-pressed="'+on+'">'+val+'</button>':val)+'</td>'
    }).join('')+'</tr>'
  }).join('')
}
$('thead').onclick=e=>{
  const b=e.target.closest('button')
  if(!b)return
  const k=b.dataset.sort
  direction=k===sort?-direction:typeof tableData[0][k]==='string'||k in costs?1:-1
  sort=k;drawTable();$('thead').querySelector('[data-sort="'+k+'"]').focus({preventScroll:true})
}
$('tbody').onclick=e=>{
  const btn=e.target.closest('button')
  if(!btn||!pickRow)return
  const row=tableData[+btn.dataset.row]
  pickRow(row)
  $('tbody').querySelector('[aria-pressed=true]')?.focus({preventScroll:true})
}
$('export').onclick=()=>{
  const csvCell=s=>'"'+String(s).replaceAll('"','""')+'"'
  const lines=[columns.map(c=>c[1]),...tableData.map(row=>columns.map(c=>row[c[0]]))]
  const blob=new Blob(['\ufeff'+lines.map(line=>line.map(csvCell).join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'})
  const link=document.createElement('a')
  link.href=URL.createObjectURL(blob)
  link.download=['Sela',mode,filter(),mode==='sentiment'?model.slice(0,3):''].filter(Boolean).join('-')+'.csv'
  link.click();setTimeout(()=>URL.revokeObjectURL(link.href),2000)
}
function performance(){
  const k=field(),group=filter(),full=group==='all',ci=full&&k==='f1_micro'
  const rows=(full?db.summary:db.subsets.filter(d=>d.scope===group)).map(r=>({...r,...(full?db.bootstrap.find(b=>b.model===r.model):{})})).sort((a,b)=>b[k]-a[k])
  const r=rows.find(r=>r.model===model),leader=rows[0],m=id(r)
  const errors=['Benar','Positif palsu','Terlewat']
  let detail=tip(id(leader)+' memimpin', 'dengan '+fields[k]+' '+fmt(leader[k])+'. ')
  if(ci) {
    const cmp=m==='M11'?rows.find(x=>id(x)==='M10'):r
    detail+=tip('Selisih M11 terhadap '+id(cmp),fmt(cmp.delta_M11)+' (IK 95% '+fmt(cmp.delta_low)+' hingga '+fmt(cmp.delta_high)+'). ')+(cmp.delta_low<=0&&cmp.delta_high>=0?'Interval mencakup nol.':'')
  }else detail+=m+' memiliki '+ints(r.tp)+' pasangan benar dari '+ints(r.tp+r.fn)+' dalam acuan.'
  pane('Peringkat '+fields[k],(ci?'Garis hitam menunjukkan interval kepercayaan 95%. ':'')+'Pilih batang untuk melihat rincian.',
    full?'Lima lipatan · '+m:'Kesalahan pasangan · '+m,
    full?fields[k]+' untuk tiap lipatan uji. Garis menghubungkan lima pengukuran terpisah.':'Jumlah keputusan pada '+scope[group].toLowerCase()+'.',
    [[m+' · '+fields[k],fmt(r[k])],['Peringkat',(1+rows.filter(x=>x[k]>r[k]).length)+' / '+rows.length],[k==='exact'?'Ulasan lengkap':'Ulasan',ints(k==='exact'?r.n_exact:r.n)],['Pasangan acuan',ints(r.tp+r.fn)]],
    detail,'Skor dihitung dari gabungan prediksi uji. F1 mikro memakai seluruh pasangan aktif. F1 makro merata-ratakan pasangan dengan dukungan acuan. F1 aspek mengabaikan polaritas. Cocok penuh hanya memakai ulasan dengan enam label sah. Selang F1 mikro dan selisih berpasangan dihitung dari 5.000 pengambilan sampel ulang. Subkelompok dapat bertumpang tindih. M11 di sini memakai varian E.')
  charts.rank($('vizA'),rows,{field:k,choice:model,onpick:choose,interval:ci})
  if(full)charts.folds($('vizB'),db.folds.filter(d=>d.model===model).sort((a,b)=>a.fold-b.fold),k,fields[k])
  else charts.bars($('vizB'),errors,[['Pasangan',[r.tp,r.fp,r.fn]]],{decimal:0,horizontal:true})
  table('Rincian kinerja · '+scope[group],rows,[['model','Model'],...Object.entries(fields),['n_exact','Ulasan lengkap',0],['tp','Benar',0],['fp','Positif palsu',0],['fn','Terlewat',0],...(full?[['low','IK mikro bawah'],['high','IK mikro atas']]:[])],model,choose,k)
}
function sentiment(){
  const rows=db.classes.filter(d=>d.model===model&&d.label!==labels[0])
  const aspect=filter(),k=field(),data=rows.filter(d=>d.aspect===aspect).sort((a,b)=>labels.indexOf(a.label)-labels.indexOf(b.label))
  const sel=data.find(d=>d.label===activeLabel)
  const a=db.aspects.find(d=>d.model===model&&d.aspect===aspect)
  const picked=model.slice(0,3)
  const explain=tip(display(aspect)+' · '+stateName(activeLabel)+'.',ints(sel.tp)+' benar dari '+ints(sel.support)+' pasangan acuan. '+ints(sel.predicted-sel.tp)+' positif palsu dan '+ints(sel.support-sel.tp)+' terlewat.')
  pane('Peta 24 pasangan · '+picked,'Pilih sel untuk melihat hitungan acuan dan prediksi per aspek.',display(aspect),'Jumlah pasangan menurut polaritas. Pilih batang untuk menelusuri kesalahan.',
    [['Acuan aspek',ints(a.support)],['F1 aspek',fmt(a.f1_aspect)],['F1 pasangan',fmt(a.f1_pair)],['Salah polaritas',ints(a.wrong_polarity)]],explain,
    'F1 pasangan bernilai nol bila tidak ada temuan yang benar. Kelas tidak disebut dikeluarkan dari matriks. Perubahan aspek memperbarui rincian dan tabel. Jumlah positif palsu dihitung dari prediksi dikurangi temuan benar. Satu salah polaritas menimbulkan satu positif palsu dan satu pasangan terlewat.',
    'Warna lebih pekat menunjukkan '+measures[k].toLowerCase()+' lebih tinggi.',legend('Acuan','Prediksi','Benar'))
  charts.clear($('vizA'))
  const max=k==='f1'?1:Math.max(...rows.map(d=>d[k]))
  let html='<div class="matrix"><span></span>'+states.slice(1).map(s=>'<span class="col">'+s+'</span>').join('')
  for(const [i,a] of aspects.entries()){
    html+='<span>'+short[i]+'</span>'
    for(const l of polarity) {
      const v=rows.find(d=>d.aspect===a&&d.label===l)[k],power=k==='f1'?v:Math.sqrt(v/(max||1))
      const col=[231,242,224].map((n,i)=>Math.round(n+([15,95,73][i]-n)*power))
      const label=fmt(v,k==='f1'?2:0),txt=display(a)+', '+stateName(l)+', '+measures[k]+' '+label
      html+='<button aria-label="'+txt+'" title="'+txt+'" data-aspect="'+a+'" data-label="'+l+'" aria-pressed="'+(aspect===a&&l===activeLabel)+'" style="background:rgb('+col+');color:'+(power>.62?'white':'#0b3023')+'">'+label+'</button>'
    }
  }
  $('vizA').innerHTML=html+'</div>'
  const selectLabel=l=>{activeLabel=l;render()}
  $('vizA').querySelectorAll('button').forEach(b=>b.onclick=()=>{
    $('filter').value=b.dataset.aspect;selectLabel(b.dataset.label)
    $('vizA').querySelector('[aria-pressed=true]').focus({preventScroll:true})
  })
  charts.bars($('vizB'),states.slice(1),[['Acuan',data.map(d=>d.support)],['Prediksi',data.map(d=>d.predicted)],['Benar',data.map(d=>d.tp)]],{decimal:0,pick:i=>selectLabel(polarity[i])})
  table('Polaritas · '+display(aspect)+' · '+picked,data.map(d=>({...d,state:stateName(d.label),model:picked,aspect:display(aspect),fp:d.predicted-d.tp,fn:d.support-d.tp})),[['state','Sentimen'],['model','Model'],['aspect','Aspek'],['support','Acuan',0],['predicted','Prediksi',0],['tp','Benar',0],['fp','Positif palsu',0],['fn','Terlewat',0],['f1','F1']],stateName(activeLabel),r=>selectLabel(r.label),'support')
}
function errors(){
  const a=filter(),k=field(),m=model.slice(0,3)
  const rows=db.aspects.filter(d=>d.aspect===a).map(d=>({...d,total:d.missed+d.spurious+d.wrong_polarity})).sort((a,b)=>b[k]-a[k])
  const r=rows.find(d=>d.model===model),best=rows[0]
  const allAspects=aspects.map(x=>db.aspects.find(d=>d.aspect===x&&d.model===model))
  const head=k==='f1_pair'?'F1 pasangan':'F1 aspek'
  pane(head+' · '+display(a),'Pilih model pada grafik untuk melihat pola kesalahannya di enam aspek.',
    'Jenis kesalahan · '+m,'Pilih batang untuk memperbarui aspek di grafik peringkat.',
    [[m+' · '+head,fmt(r[k])],['Aspek terlewat',ints(r.missed)],['Aspek berlebih',ints(r.spurious)],['Salah polaritas',ints(r.wrong_polarity)]],
    tip(id(best)+' memimpin untuk '+display(a).toLowerCase()+'.',m+' mengenali '+ints(r.support-r.missed)+' dari '+ints(r.support)+' penyebutan. Dari jumlah yang dikenali, '+ints(r.support-r.missed-r.wrong_polarity)+' juga mendapat polaritas yang tepat.'),
    'Aspek yang tidak dikenali dihitung sebagai terlewat. Aspek berlebih muncul dalam prediksi tetapi tidak ada pada acuan. Salah polaritas berarti penyebutan aspek dikenali, tetapi sentimennya keliru. Ketiga kategori ini terpisah. Jumlah kesalahan bergantung pada banyaknya ulasan per aspek.',
    '',legend('Terlewat','Berlebih','Salah polaritas'))
  charts.rank($('vizA'),rows,{field:k,choice:model,onpick:choose})
  charts.bars($('vizB'),short,[['Terlewat',allAspects.map(d=>d.missed)],['Berlebih',allAspects.map(d=>d.spurious)],['Salah polaritas',allAspects.map(d=>d.wrong_polarity)]],{horizontal:true,stack:true,decimal:0,pick:i=>{$('filter').value=aspects[i];render()}})
  table('Kesalahan per model · '+display(a),rows,[['model','Model'],['support','Acuan',0],['f1_aspect','F1 aspek'],['f1_pair','F1 pasangan'],['missed','Terlewat',0],['spurious','Berlebih',0],['wrong_polarity','Salah polaritas',0],['total','Total kesalahan',0]],model,choose,k)
}
function cost(){
  const k=field(),weight=filter(),rows=db.summary.slice().sort((a,b)=>b[weight]-a[weight])
  const r=rows.find(d=>d.model===model),u=units[k],m=id(r)
  pane('F1 mikro dan '+costs[k].toLowerCase(),'Sumbu mendatar menunjukkan biaya'+(['infer_ms','fit_s'].includes(k)?' pada skala logaritmik':'')+'. Pilih titik untuk membandingkan model.',
    'Peringkat indeks biaya dan manfaat','Indeks lebih tinggi menunjukkan kombinasi mutu dan efisiensi yang lebih baik.',
    [[m+' · F1 mikro',fmt(r.f1_micro)],[costs[k],fmt(r[k],2)],['Indeks CBI',fmt(r[weight])],['Peringkat CBI',rows.indexOf(r)+1+' / 11']],
    tip(id(rows[0])+' memimpin indeks', 'dengan skor '+fmt(rows[0][weight])+'. '+m+' memerlukan '+fmt(r[k],3)+' '+u+' untuk ukuran terpilih.'),
    'Perhitungan CBI membagi sisa bobot setelah F1 mikro secara merata pada efisiensi waktu latih, inferensi, serta jumlah puncak RAM dan memori GPU. Biaya diubah dengan log(1 + biaya) lalu dinormalisasi terhadap 11 model. Waktu inferensi berasal dari pemrosesan berkelompok, bukan waktu tunggu aplikasi. GPU nol berarti tidak ada alokasi tensor GPU yang diukur.',
    legend('ML klasik').concat('<span><i style="background:#57739e"></i>Transformer</span><span><i style="background:#99502c"></i>Pilihan</span>'))
  charts.scatter($('vizA'),db.summary,k,u,model,choose)
  charts.rank($('vizB'),rows,{field:weight,choice:model,onpick:choose,short:false})
  table('Biaya dan efisiensi',rows,[['model','Model'],['f1_micro','F1 mikro'],...Object.entries(costs).map(([key,n])=>[key,n,3]),['cbi_50','CBI 50%'],['cbi','CBI 70%'],['cbi_90','CBI 90%']],model,choose,weight)
}

const stageOrder=['learned_queries','semantic_queries','semantic_queries_adjusted','balanced','balanced_adjusted']
const extraNames={C:'Acuan',E:'M11 utama',F:'Kontrastif',G:'Asimetris',H:'Prototipe',I:'Ambang',J:'Augmentasi',K:'Gabungan',L:'Sementara'}
const extraFields={f1_macro:'F1 makro',rare_macro:'F1 makro label langka',f1_aspect:'F1 aspek',f1_micro:'F1 mikro'}
let extensions
const seriesLabel=document.createElement('label')
seriesLabel.hidden=true
seriesLabel.innerHTML='Kelompok uji<select id="variantSeries"><option value="base">A–E · Ablasi</option><option value="extra">F–L · Eksplorasi</option></select>'
$('metricLabel').before(seriesLabel)
const seriesChoice=$('variantSeries')
seriesChoice.onchange=async()=>{
  if(seriesChoice.value==='base'){view('variants');return}
  const option=seriesChoice.options[1]
  if(!extensions){
    option.text='Memuat eksplorasi…'
    try{
      const response=await fetch('/extensions.json',{signal:AbortSignal.timeout(7000)})
      if(!response.ok)throw Error()
      const data=await response.json()
      const required=[...Object.keys(extraFields),'mixed_tp','mixed_fp','d_macro_C','low_C','high_C']
      if(!Array.isArray(data)||data.length!==Object.keys(extraNames).length)throw Error()
      extensions=Object.entries(extraNames).map(([stage,label])=>{
        const row=data.find(r=>r.stage===stage)
        if(!row||required.some(k=>!Number.isFinite(row[k])))throw Error()
        return {...row,desc:stage+' · '+label}
      })
    }catch{
      if(mode==='variants'&&seriesChoice.value==='extra'){
        seriesChoice.value='base'
        $('noteA').textContent='Data F–L belum tersedia. Grafik tetap menampilkan ablasi A–E.'
      }
      return
    }finally{option.text='F–L · Eksplorasi'}
  }
  if(mode!=='variants'||seriesChoice.value!=='extra')return
  options('metric',extraFields,'f1_macro')
  options('filter',Object.fromEntries(extensions.map(r=>[r.stage,r.desc])),'J')
  sort=''
  render()
}
function exploratoryView(){
  const r=extensions.find(d=>d.stage===filter()),k=field(),stages=extensions.map(d=>d.stage)
  const select=i=>{$('filter').value=stages[i];render()}
  pane('Eksplorasi F–L · '+extraFields[k],'C menjadi acuan dan E mewakili M11 utama. Pilih batang untuk meninjau satu varian.',
    'Sentimen campuran','Jumlah temuan benar dan positif palsu pada enam aspek.',
    [[r.stage+' · F1 makro',fmt(r.f1_macro)],['F1 mikro',fmt(r.f1_micro)],['Makro label langka',fmt(r.rare_macro)],['Campuran benar',ints(r.mixed_tp)]],
    tip(r.desc+'.',r.stage==='C'?'Acuan untuk selisih F1 makro.':'Selisih F1 makro terhadap C sebesar '+fmt(r.d_macro_C)+' dengan IK 95% dari '+fmt(r.low_C)+' hingga '+fmt(r.high_C)+'.'),
    'Eksperimen F–L mengeksplorasi perubahan pada AspectGate setelah evaluasi utama. Hasilnya terpisah dari perbandingan 11 model dan ablasi A–E. F1 makro label langka memakai pasangan dengan kurang dari 20 contoh acuan. Selisih selalu menggunakan F1 makro varian dikurangi F1 makro C. L masih bersifat sementara.',
    legend(extraFields[k]),legend('Benar','Positif palsu'))
  charts.bars($('vizA'),stages,[[extraFields[k],extensions.map(d=>d[k])]],{decimal:4,percent:true,pick:select})
  charts.bars($('vizB'),stages,[['Benar',extensions.map(d=>d.mixed_tp)],['Positif palsu',extensions.map(d=>d.mixed_fp)]],{decimal:0,horizontal:true,pick:select})
  table('Eksplorasi F–L bersama acuan C dan E',extensions,[['desc','Varian'],...Object.entries(extraFields),['mixed_tp','Campuran benar',0],['mixed_fp','Positif palsu campuran',0],['d_macro_C','Δ makro vs C'],['low_C','IK bawah'],['high_C','IK atas']],r.desc,d=>select(stages.indexOf(d.stage)),'desc',1)
}
function variantsView(){
  if(seriesChoice.value==='extra'&&extensions&&extraNames[filter()])return exploratoryView()
  const k=field(),v=filter(),i=Number(v)
  const data=stageOrder.map((stage,j)=>({...db.ablation.find(d=>d.stage===stage),desc:variants[j]}))
  const r=data[i],stage=variants[i][0]
  const counts=db.polarity.filter(d=>d.stage===stage).sort((a,b)=>labels.indexOf(a.label)-labels.indexOf(b.label))
  const mixed=counts.find(d=>d.label==='CAMPURAN'),control=data[stageOrder.indexOf(r.control)]
  const note=i?tip('Dibandingkan varian '+control.desc[0]+',','perubahan F1 mikro sebesar '+fmt(r.f1_micro-control.f1_micro)+' dengan IK 95% dari '+fmt(r.step_low)+' hingga '+fmt(r.step_high)+'.'):'Varian A menggunakan kueri yang dipelajari tanpa penanda nama aspek. Varian ini menjadi titik awal pengujian.'
  pane('Dampak perubahan arsitektur','Pilih sepasang batang untuk menelusuri satu varian.','Polaritas · varian '+stage,'Jumlah temuan benar dan dua jenis kesalahan.',
    [['F1 mikro '+stage,fmt(r.f1_micro)],['F1 makro '+stage,fmt(r.f1_macro)],['Campuran benar',mixed.tp+' / '+mixed.support],['Positif palsu campuran',ints(mixed.fp)]],
    note,'Varian B memasukkan nama aspek. C mengoreksi skor polaritas dari B dengan frekuensi kelas data latih. D menambahkan bobot pelatihan pada B. E mengoreksi skor D. Hasil bersifat eksploratif dan kelima varian tidak menambah jumlah 11 model utama. Temuan benar menuntut aspek dan polaritas tepat.',
    legend('F1 mikro',$( 'metric').selectedOptions[0].text),legend('Benar','Positif palsu','Terlewat'))
  const change=j=>{$('filter').value=String(j);render()}
  charts.bars($('vizA'),variants.map(t=>t[0]),[['F1 mikro',data.map(d=>d.f1_micro)],[$('metric').selectedOptions[0].text,data.map(d=>d[k])]],{decimal:4,percent:true,pick:change})
  charts.bars($('vizB'),states.slice(1),[['Benar',counts.map(d=>d.tp)],['Positif palsu',counts.map(d=>d.fp)],['Terlewat',counts.map(d=>d.fn)]],{stack:true,decimal:0,horizontal:true})
  table('Lima setelan AspectGate',data.slice(),[['desc','Varian'],['f1_micro','F1 mikro'],['f1_macro','F1 makro'],['f1_aspect','F1 aspek'],...polarity.map(l=>['recall_'+l,'Sens. '+stateName(l)])],r.desc,d=>change(variants.indexOf(d.desc)),'desc',1)
}
function agreement(){
  const phase=field(),a=filter()
  const source=db.agreement.filter(d=>d.phase===phase)
  const rows=aspects.map((aspect,j)=>{
    const find=task=>source.find(d=>d.task===task&&d.aspect===aspect)
    const r=find('state'),p=find('presence')
    return {...r,name:short[j],presence:p.alpha,unanimousPresence:p.unanimous,others:r.n_three-r.unanimous}
  })
  const r=rows.find(d=>d.aspect===a),cohort=source.find(d=>d.task==='nominal')
  pane('Kesepakatan tiga penilai','Alfa Krippendorff untuk penyebutan aspek dan keadaan sentimen.',display(a),'Kesepakatan penuh pada ulasan dengan tiga penilaian yang sah.',
    [['Ulasan fase',ints(cohort.n)],['Alfa cakupan',fmt(cohort.alpha)],['Alfa keadaan',fmt(r.alpha)],['Bulat dari tiga',pct(r.unanimous/r.n_three)]],
    tip('Alfa keadaan '+r.name.toLowerCase(),'memiliki IK 95% dari '+fmt(r.low)+' hingga '+fmt(r.high)+'. '+ints(r.n_three)+' dari '+ints(r.n)+' ulasan memiliki tiga penilaian aspek yang sah.'),
    'Kesepakatan dihitung sebelum pemilihan mayoritas dan deduplikasi. Alfa memperhitungkan kesepakatan yang dapat terjadi secara kebetulan. Nilai penyebutan menggabungkan semua polaritas, sedangkan keadaan membedakan lima kemungkinan. Interval berasal dari 2.000 pengambilan sampel ulang. Fase percontohan tidak digunakan untuk melatih model.',
    legend('Disebut','Keadaan'),legend('Sepakat penuh','Lainnya'))
  const select=r=>{$('filter').value=r.aspect;render()}
  charts.bars($('vizA'),short,[['Disebut',rows.map(d=>d.presence)],['Keadaan',rows.map(d=>d.alpha)]],{horizontal:true,pick:i=>select(rows[i])})
  charts.bars($('vizB'),['Disebut','Keadaan'],[['Sepakat penuh',[r.unanimousPresence,r.unanimous]],['Lainnya',[r.n_three-r.unanimousPresence,r.others]]],{stack:true,decimal:0,horizontal:true})
  table('Kesepakatan · '+$('metric').selectedOptions[0].text,rows.slice(),[['name','Aspek'],['n','Dapat dinilai',0],['n_three','Tiga penilai',0],['unanimous','Sepakat penuh',0],['presence','Alfa disebut'],['alpha','Alfa keadaan'],['low','IK keadaan bawah'],['high','IK keadaan atas']],r.name,select,'alpha')
}
function render(){
  if(!charts)return
  $('vizB').style.height=mode==='cost'?'345px':'260px'
  ;({performance,sentiment,errors,cost,variants:variantsView,agreement})[mode]()
}
function view(next,reset=false){
  const currentAspect=!reset&&['sentiment','errors','agreement'].includes(mode)?filter():null
  mode=next;sort='';activeLabel='CAMPURAN'
  if(!charts)return
  all('[data-view]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.view===mode)))
  const current=document.querySelector('[data-view][aria-pressed=true]')
  if(current.offsetLeft+current.offsetWidth>innerWidth||current.getBoundingClientRect().x<0)current.parentNode.scrollLeft=current.offsetLeft-current.parentNode.offsetLeft
  $('focusLabel').hidden=['variants','agreement'].includes(mode)
  seriesLabel.hidden=mode!=='variants'
  seriesChoice.value='base'
  const [metrics,k,title,filters,g]={
    performance:[fields,'f1_micro','Cakupan ulasan',scope,'all'],
    sentiment:[measures,'f1','Aspek',dimensions,currentAspect||aspects[0]],
    errors:[{f1_pair:'F1 pasangan',f1_aspect:'F1 aspek'},'f1_pair','Aspek',dimensions,currentAspect||aspects[0]],
    cost:[costs,'infer_ms','Bobot F1 mikro',{cbi_50:'50%',cbi:'70%',cbi_90:'90%'},'cbi'],
    variants:[{f1_macro:'F1 makro',recall_CAMPURAN:'Sensitivitas campuran',recall_NEGATIF:'Sensitivitas negatif',f1_aspect:'F1 aspek'},'f1_macro','Varian',variants,'4'],
    agreement:[{UTAMA:'Fase utama',PILOT:'Percontohan'},'UTAMA','Aspek',dimensions,currentAspect||aspects[0]]
  }[mode]
  $('filterName').textContent=title
  options('metric',metrics,k);options('filter',filters,g)
  render()
}
all('[data-view],[data-open]').forEach(b=>b.onclick=()=>view(b.dataset.view||b.dataset.open))
$('metric').onchange=$('filter').onchange=()=>{sort='';render()}
$('focus').onchange=()=>{model=$('focus').value;render()}
$('reset').onclick=()=>{model=db.summary.at(-1).model;$('focus').value=model;view(mode,true)}
async function load(){
  let res=await fetch('/api/results').catch(()=>null)
  if(res?.status===503)throw Error('Tabel lokal tidak lengkap. Periksa folder results.')
  if(!res?.ok||!res.headers.get('content-type')?.includes('json'))res=await fetch('/aggregate.json')
  db=await res.json()
  db.summary.sort((a,b)=>a.model.localeCompare(b.model))
  if(db.source==='local'&&db.local&&['localhost','127.0.0.1'].includes(location.hostname)){
    coding.winner=db.summary[db.winner-1].model
    options('setting',Object.fromEntries(Object.entries(coding).filter(([k])=>k==='svm'||db.settings.includes(k))),'svm')
  }else if(db.source!=='local'&&location.protocol==='https:'){
    // Configuration discovery only. No review leaves the page until explicit consent and submit.
    fetch('/api/infer',{cache:'no-store',redirect:'error'})
      .then(r=>r.ok&&r.headers.get('content-type')?.includes('json')?r.json():null)
      .then(info=>{
        const variant=/^M11 IndoBERT P2 \+ AspectGate \(([CHJ])\)$/.exec(info?.model)?.[1]
        if(info?.configured===true&&variant)$('setting').append(new Option('M11 · '+variant+' daring','hf'))
      })
      .catch(()=>{})
  }
  model=db.summary.at(-1).model
  options('focus',Object.fromEntries(db.summary.map(d=>[d.model,d.model])),model)
  $('source').textContent='Sumber statistik · '+({local:'Hasil lokal',bundled:'Salinan agregat',supabase:'Supabase'}[db.source]||'Salinan agregat')
  $('cohort').textContent=ints(db.summary[0].n)+' ulasan · 5 lipatan uji · '+ints(db.summary[0].cells)+' keputusan aspek berlabel mayoritas'
  await document.fonts.ready
  charts=await import('./assets/chart.js')
  $('workspace').hidden=false
  view(mode);$('export').disabled=false
}
load().catch(e=>{$('cohort').textContent='Grafik belum dapat dimuat. '+e.message})
