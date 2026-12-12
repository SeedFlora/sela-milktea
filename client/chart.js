import * as ec from 'echarts/core'
import {BarChart,ScatterChart,CustomChart,LineChart} from 'echarts/charts'
import {GridComponent,TooltipComponent} from 'echarts/components'
import {CanvasRenderer} from 'echarts/renderers'
import {LabelLayout} from 'echarts/features'
ec.use([BarChart,ScatterChart,CustomChart,LineChart,GridComponent,TooltipComponent,CanvasRenderer,LabelLayout])

const ink='#123e30',aqua='#136d55',light='#98bead',rust='#99502c',grid='#dce3dc'
const fmt=(n,d=3)=>n.toLocaleString('id-ID',{maximumFractionDigits:d,minimumFractionDigits:d})
const tick=v=>v.toLocaleString('id-ID',{maximumFractionDigits:3})
const axis={axisTick:{show:false},axisLine:{show:false},axisLabel:{color:'#486357',fontFamily:'DM',fontSize:12},splitLine:{lineStyle:{color:grid}}}
const num={...axis,type:'value',min:0,splitNumber:4,axisLabel:{...axis.axisLabel,formatter:tick,hideOverlap:true}}
const categories=names=>({...axis,type:'category',data:names,splitLine:{show:false},axisLabel:{...axis.axisLabel,interval:0,color:ink}})
export const colors=[aqua,'#d48b44','#57739e','#a33546']
const mounted=new Map()
export function clear(node) {
  const old=mounted.get(node)
  if(old) {old.resize.disconnect();old.chart.dispose();mounted.delete(node)}
  node.replaceChildren()
}
function draw(node,options,callback) {
  clear(node)
  const chart=ec.init(node,null,{renderer:'canvas',devicePixelRatio:Math.min(devicePixelRatio,2)})
  const resize=new ResizeObserver(()=>chart.resize())
  resize.observe(node)
  mounted.set(node,{chart,resize})
  const {tip,...spec}=options
  chart.setOption({
    color:colors,animationDuration:matchMedia('(prefers-reduced-motion:reduce)').matches?0:240,
    animationEasing:'cubicOut',textStyle:{fontFamily:'DM',color:ink},
    tooltip:{show:true,trigger:'item',confine:true,backgroundColor:ink,borderWidth:0,padding:[10,14],
      textStyle:{fontFamily:'DM',fontSize:13,color:'#fffdf7'},formatter:tip,transitionDuration:0,renderMode:'richText'},
    ...spec
  })
  if(callback)chart.on('click',e=>callback(e.dataIndex,e.seriesIndex))
}
export function rank(node,rows,{field,choice,onpick,interval,decimal=4,id='model',short=false}) {
  const small=node.clientWidth<460
  const labels=rows.map(d=>d[id])
  const vals=rows.map(d=>d[field])
  const series=[{type:'bar',barMaxWidth:17,barMinHeight:1,
    label:{show:true,position:'right',distance:interval?18:6,color:ink,formatter:p=>fmt(p.value,decimal)},
    data:rows.map(d=>({value:d[field],itemStyle:{color:choice===d[id]?aqua:light,borderRadius:[0,4,4,0]}}))}]
  if(interval)series.push({
    type:'custom',silent:true,z:6,encode:{x:[0,1],y:2},
    data:rows.map((r,i)=>[r.low,r.high,i]),
    renderItem(params,api) {
      const [x,y]=api.coord([api.value(0),api.value(2)]),right=api.coord([api.value(1),api.value(2)])[0]
      const line=(x1,y1,x2,y2)=>({type:'line',shape:{x1,y1,x2,y2},style:{stroke:'#082d23',lineWidth:1.6}})
      return {type:'group',children:[line(x,y,right,y),line(x,y-4,x,y+4),line(right,y-4,right,y+4)]}
    }
  })
  draw(node,{grid:{top:2,bottom:28,left:0,right:interval?65:55,containLabel:true,outerBoundsMode:'none'},
    xAxis:{...num,max:Math.max(...rows.map(d=>interval?d.high:d[field]))*1.025||1,
      axisLabel:{...num.axisLabel,showMaxLabel:false}},
    yAxis:{...categories(labels),inverse:true,axisLabel:{...axis.axisLabel,interval:0,color:ink,
      formatter:v=>small&&!short?v.split(' ')[0]:v.replace('IndoBERT P2 + AspectGate','AspectGate').replace('TF-IDF + ','')}},
    series,tip:p=>labels[p.dataIndex]+'\n'+fmt(vals[p.dataIndex],decimal)+(interval?'\nIK 95%  '+fmt(rows[p.dataIndex].low,4)+' – '+fmt(rows[p.dataIndex].high,4):'')},i=>onpick(rows[i]))
}
export function bars(node,names,series,{decimal=3,pick,stack=false,horizontal=false,percent=false}={}) {
  const values={...num,max:percent?1:undefined}
  const cats={...categories(names),inverse:horizontal}
  draw(node,{grid:{left:0,right:16,bottom:4,top:8,containLabel:true,outerBoundsMode:'none'},
    xAxis:horizontal?values:cats,yAxis:horizontal?cats:values,
    series:series.map(([name,data],i)=>({name,type:'bar',barMaxWidth:32,data,
      itemStyle:{color:colors[i],borderRadius:stack?0:horizontal?[0,3,3,0]:[3,3,0,0]},
      stack:stack?'total':undefined})),
    tip:p=>names[p.dataIndex]+'\n'+series.map(([name,d])=>name+'  '+fmt(d[p.dataIndex],decimal)).join('\n')
  },pick)
}
export function folds(node,rows,field,name) {
  const values=rows.map(d=>d[field])
  draw(node,{grid:{top:27,left:0,right:10,bottom:4,containLabel:true,outerBoundsMode:'none'},
    xAxis:categories(rows.map(d=>'L'+d.fold)),
    yAxis:{...num,interval:.05,min:Math.max(0,Math.floor((Math.min(...values)-.015)*20)/20),max:Math.min(1,Math.ceil((Math.max(...values)+.02)*20)/20)},
    series:[{type:'line',data:values,symbol:'circle',symbolSize:10,lineStyle:{width:2.6},label:{show:true,position:'top',color:ink,formatter:p=>fmt(p.value)}}],
    tip:p=>'Lipatan '+rows[p.dataIndex].fold+' · '+(field==='exact'?rows[p.dataIndex].n_exact:rows[p.dataIndex].n_test)+' ulasan\n'+name+'  '+fmt(p.value,4)
  })
}
export function scatter(node,rows,field,unit,choice,onpick) {
  const small=node.clientWidth<390
  const log=['fit_s','infer_ms'].includes(field)
  const xs=rows.map(d=>d[field])
  draw(node,{grid:{top:24,left:0,right:24,bottom:14,containLabel:true,outerBoundsMode:'none'},
    xAxis:{...num,type:log?'log':'value',logBase:2,min:log?.25:0,max:log?(field==='fit_s'?64:4):Math.max(...xs)*1.1,axisLabel:{...num.axisLabel,showMaxLabel:log}},
    yAxis:{...num,min:.60,max:.80,interval:.05},
    series:[{type:'scatter',symbolSize:(d,p)=>rows[p.dataIndex].model===choice?18:13,
      label:{show:true,color:ink,position:'top',formatter:p=>p.name.slice(0,3),fontSize:small?10:12},
      labelLayout:{hideOverlap:true},data:rows.map((d,i)=>({name:d.model,value:[d[field],d.f1_micro],
        label:{show:!small||d.model===choice||[1,3,4,5,8,9].includes(i),position:['left','top','bottom','top','top','top','bottom','right','top','top','bottom'][i]},
        itemStyle:{opacity:.95,color:d.model===choice?rust:(d.model.slice(0,3)<'M06'?aqua:'#57739e'),borderColor:'#fffdf7',borderWidth:1}}))}],
    tip:p=>p.name+'\nF1 mikro  '+fmt(p.value[1],4)+'\n'+fmt(p.value[0])+' '+unit
  },i=>onpick(rows[i]))
}
