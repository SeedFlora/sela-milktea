export const labels = ['TIDAK_DISEBUT','POSITIF','NEGATIF','NETRAL','CAMPURAN']
export const aspects = ['rasa_produk','harga_nilai','pelayanan','tempat_suasana','akses_fasilitas','kemasan_pengiriman']

function fingerprint(s) {
  let a=2166136261, b=5381
  for (const ch of s) {
    const n=ch.codePointAt(0)
    a=Math.imul(a^n,16777619)>>>0
    b=(Math.imul(b,33)+n)>>>0
  }
  return a+':'+b
}
function* terms(text) {
  const words=text.match(/[\p{L}\p{N}_]{2,}/gu)||[]
  yield* words
  for(let i=1;i<words.length;i++) yield words[i-1]+' '+words[i]
}
function* chars(text) {
  for(const word of text.match(/\S+/gu)||[]) {
    const padded=Array.from(' '+word+' ')
    for(let n=3;n<=5;n++) {
      if(padded.length<=n) {yield padded.join('');break}
      for(let i=0;i+n<=padded.length;i++) yield padded.slice(i,i+n).join('')
    }
  }
}
export function classifier(buffer) {
  const [w,c]=new Uint32Array(buffer,0,2), n=w+c
  if(buffer.byteLength!==128+132*n) throw Error('Berkas SVM tidak lengkap.')
  const bias=new Float32Array(buffer,8,30), keys=new Uint32Array(buffer,128,n*2)
  const idf=new Float32Array(buffer,128+n*8,n), weights=new Float32Array(buffer,128+n*12,n*30)
  const channel=[new Map(),new Map()]
  for(let i=0;i<n;i++)channel[+(i>=w)].set(keys[i*2]+':'+keys[i*2+1],i)
  return function predict(review) {
    const scores=Float64Array.from(bias), text=review.toLowerCase()
    for(const [idx,gen] of [terms,chars].entries()) {
      const counts=new Map()
      for(const token of gen(text)) {
        const id=channel[idx].get(fingerprint(token))
        if(id!==undefined)counts.set(id,(counts.get(id)||0)+1)
      }
      let sum=0
      for(const [id,count] of counts) {
        const value=(1+Math.log(count))*idf[id]
        counts.set(id,value)
        sum+=value*value
      }
      for(const [id,v] of counts)for(let j=0;j<30;j++)scores[j]+=v/Math.sqrt(sum)*weights[id*30+j]
    }
    const predictions={}
    aspects.forEach((a,k)=>{
      const s=scores.slice(5*k,5*k+5)
      predictions[a]=labels[s.indexOf(Math.max(...s))]
    })
    return {model:'M02 TF-IDF + SVM',predictions}
  }
}
