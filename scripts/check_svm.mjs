import {readFileSync} from 'node:fs'
import {classifier,labels} from '../site/svm.mjs'
const chunks=JSON.parse(readFileSync(new URL('../site/assets/svm.json',import.meta.url),'utf8'))
const bytes=Buffer.from(chunks.join(''),'base64')
const classify=classifier(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length))
const [reviews,gold]=JSON.parse(readFileSync(0,'utf8'))
let errors=0
reviews.forEach((review,i)=>Object.values(classify(review).predictions).forEach((state,j)=>{
  if(labels.indexOf(state)!==gold[i][j])errors++
}))
console.log(reviews.length*6,'states checked,',errors,'mismatches')
process.exitCode=Number(errors>0)
