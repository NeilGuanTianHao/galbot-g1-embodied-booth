import {Input,MP4,UrlSource,VideoSampleSink,type VideoSample} from 'mediabunny'

type View={key:string,url:string,start:number,canvas:HTMLCanvasElement}
type Run={last:number,map:(key:string,index:number)=>number,first:number,rate:number,playing:boolean,signal:AbortSignal,onFrame:(n:number)=>void}
type Source={input:Input,sink:Promise<VideoSampleSink>,offset:number,view:View}

// Seek to a position strictly inside the requested frame, then verify the actual PTS.
function open(view:View,fps:number):Source{
 const input=new Input({formats:[MP4],source:new UrlSource(view.url,{
  maxCacheSize:16*1024*1024,parallelism:1,getRetryDelay:n=>n<2 ? .3 : null,
  requestInit:{credentials:'same-origin',mode:'same-origin'}
 })})
 const sink=input.getPrimaryVideoTrack().then(async track=>{
  if(!track||!await track.canDecode())throw Error('浏览器无法解码 '+view.key+'，请使用支持 AV1 和 WebCodecs 的 Chrome 或 Edge')
  return new VideoSampleSink(track)
 })
 return {input,sink,offset:Math.round(view.start*fps),view}
}

function nextPaint(target:number,signal:AbortSignal){
 return new Promise<void>(resolve=>{
  const done=()=>{cancelAnimationFrame(handle);signal.removeEventListener('abort',done);resolve()}
  const tick=(now:number)=>{if(now>=target||signal.aborted)done();else handle=requestAnimationFrame(tick)}
  let handle=requestAnimationFrame(tick)
  signal.addEventListener('abort',done,{once:true})
 })
}

export class FrameSync{
 private sources:Source[]
 private ready:Promise<VideoSampleSink[]>
 constructor(views:View[],private fps:number,private length:number){
  if(typeof VideoDecoder==='undefined')throw Error('当前浏览器不支持 WebCodecs，请通过本机回环地址使用新版 Chrome 或 Edge')
  this.sources=views.map(v=>open(v,fps))
  this.ready=Promise.all(this.sources.map(s=>s.sink))
 }
 close(){for(const s of this.sources)s.input.dispose()}

 async run({last,map,first,rate,playing,signal,onFrame}:Run){
  const sinks=await this.ready
  if(signal.aborted)return
  const fps=this.fps,period=1000/(rate*fps)
  const length=this.length
  const streams=playing?sinks.map((sink,i)=>{
   const source=this.sources[i]
   function* times(){
    for(let j=first;j<=last;j++){
     const index=map(source.view.key,j)
     if(index>=0&&index<length)yield (source.offset+index+.2)/fps
    }
   }
   return sink.samplesAtTimestamps(times())
  }):[]
  let target=0
  try{
   for(let index=first;index<=last&&!signal.aborted;index++){
    const frames=await Promise.allSettled(sinks.map(async(sink,i)=>{
     const mapped=map(this.sources[i].view.key,index)
     if(mapped<0||mapped>=length)return null
     const expected=this.sources[i].offset+mapped
     const sample=playing?(await streams[i].next()).value:await sink.getSample((expected+.2)/fps)
     if(!sample)throw Error(this.sources[i].view.key+' 缺少第 '+index+' 帧')
     return sample
    }))
    try{
     if(signal.aborted)return
     const group=frames.map((result,i)=>{
      if(result.status==='rejected')throw result.reason
      if(!result.value)return null
      const sample:VideoSample=result.value
      const s=this.sources[i],position=sample.timestamp*fps-s.offset
      const expected=map(s.view.key,index)
      if(!Number.isFinite(position)||Math.abs(position-expected)>.05){
       throw Error(s.view.key+' 时间戳不匹配，预期帧 '+expected+'，实际 '+position.toFixed(2))
      }
      return {sample,canvas:s.view.canvas,position:Math.round(position)}
     })
     // No camera advances until every decoder has the same episode-relative frame.
     await nextPaint(target,signal)
     if(signal.aborted)return
     const now=performance.now()
     target=(!target||now-target>period?now:target)+period
     for(const [i,entry] of group.entries()){
      if(!entry){
       const c=this.sources[i].view.canvas
       c.getContext('2d',{alpha:false})!.clearRect(0,0,c.width,c.height)
       c.dataset.frame=String(index);c.dataset.pts='';c.dataset.source=''
       continue
      }
      const {sample,canvas,position}=entry
      if(canvas.width!==sample.displayWidth)canvas.width=sample.displayWidth
      if(canvas.height!==sample.displayHeight)canvas.height=sample.displayHeight
      sample.draw(canvas.getContext('2d',{alpha:false})!,0,0,canvas.width,canvas.height)
      canvas.dataset.frame=String(index)
      canvas.dataset.source=String(position)
      canvas.dataset.pts=String(sample.timestamp)
     }
     onFrame(index)
    }finally{
     for(const r of frames)if(r.status==='fulfilled')r.value?.close()
    }
    if(!playing)break
   }
  }finally{
   await Promise.allSettled(streams.map(s=>s.return()))
  }
 }
}
