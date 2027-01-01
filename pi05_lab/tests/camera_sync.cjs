// Read-only checks. Optionally test a staged bundle against the live loopback media API.
const {chromium}=require('playwright'),path=require('path'),assert=require('node:assert/strict')
;(async()=>{
 const b=await chromium.launch()
 try{
  const p=await b.newPage({viewport:{width:1480,height:1040}})
  const errors=[]
  p.setDefaultTimeout(16000)
  p.on('pageerror',e=>errors.push(e.message))
  if(process.argv[3])await p.route('**/*',r=>{
   const u=new URL(r.request().url())
   if(u.pathname.startsWith('/api/'))return r.continue()
   return r.fulfill({path:path.join(process.argv[3],u.pathname==='/'?'index.html':u.pathname)})
  })
  const url='http://127.0.0.1:7860/'
  const cat=await (await p.request.get(url+'api/v1/studio/catalog')).json()
  const cap=cat.captures.find(c=>c.repo==='test/202612171024')
  assert.ok(cap)
  const btn=name=>p.getByRole('button',{name,exact:true})
  const waitFrame=async i=>p.waitForFunction(i=>{
   const c=[...document.querySelectorAll('.st-cams canvas')]
   return c.length===3&&c.every(v=>Number(v.dataset.frame)===i)
  },i)
  const seek=async i=>{
   await p.locator('.st-range').evaluate((el,n)=>{
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,n)
    el.dispatchEvent(new Event('input',{bubbles:true}))
   },i)
   await waitFrame(i)
  }
  const audit=async(ep,raw=false)=>{
   const samples=await p.locator('.st-cams canvas').evaluateAll(els=>els.map(c=>({...c.dataset})))
   assert.equal(new Set(samples.map(s=>s.frame)).size,1)
   for(const s of samples){
    const source=+s.source
    if(raw)assert.equal(s.frame,s.source)
    if(s.source!==''){
     assert.ok(source>=0&&source<ep.length)
     assert.ok(Math.abs((+s.pts-ep.videos[s.camera].start)*cap.fps-source)<.05)
    }else assert.equal(s.pts,'')
   }
   return samples.map(s=>s.source)
  }
  await p.goto(url+'#studio')
  await p.locator('#st-queue tr').filter({hasText:cap.repo}).first().getByRole('button',{name:'审核',exact:true}).click()
  for(const i of [0,6,7,15,25]){
   const ep=cap.episodes[i]
   await p.getByLabel('轨迹',{exact:true}).selectOption({index:i})
   await waitFrame(0)
   await seek(54)
   const src=await audit(ep)
   if(ep.timing?.apply){
    assert.notEqual(src[0],src[1])
    await btn('原始时间轴').click()
    await p.waitForFunction(()=>[...document.querySelectorAll('.st-cams canvas')].every(c=>c.dataset.source==='54'))
    await audit(ep,true)
    await btn('运动估算对齐').click()
    await p.waitForFunction(()=>document.querySelector('.st-cams canvas').dataset.source!=='54')
   }
   await p.evaluate(()=>{
    const c=[...document.querySelectorAll('.st-cams canvas')]
    window.checks=[]
    window.watcher=new MutationObserver(()=>window.checks.push(c.map(v=>v.dataset.frame)))
    c.forEach(v=>window.watcher.observe(v,{attributes:true,attributeFilter:['data-frame']}))
   })
   await p.getByLabel('倍速').selectOption(i===7?'2':'1')
   await btn('播放 / 暂停').click()
   await p.waitForFunction(()=>+document.querySelector('.st-range').value>=124)
   await btn('播放 / 暂停').click()
   const checks=await p.evaluate(()=>{window.watcher.disconnect();return window.checks})
   assert.ok(checks.length>=69&&checks.every(row=>new Set(row).size===1))
   await audit(ep)
   if(ep.timing?.apply){
    const [,last]=await p.locator('.timing-box > p').evaluate(el=>el.innerText.match(/\d+/g).map(Number))
    await seek(last-4)
    await btn('播放 / 暂停').click()
    await waitFrame(last)
    await p.waitForTimeout(250)
    assert.equal(await p.locator('.st-range').inputValue(),String(last))
    assert.ok((await audit(ep)).every(Boolean))
   }
   await seek(ep.length-1)
   const end=await audit(ep)
   if(ep.timing?.apply&&ep.timing.lag>0)assert.equal(end[0],'')
   await btn('原始时间轴').click()
   await p.waitForFunction(()=>[...document.querySelectorAll('.st-cams canvas')].every(c=>c.dataset.source===c.dataset.frame))
   await audit(ep,true)
   await seek(77)
   await btn('下一帧').click()
   await waitFrame(78)
   await audit(ep,true)
   console.log('PASS EP',i,'frame 54 sources',src,'end',end,'group paints',checks.length)
  }
  await p.getByLabel('轨迹',{exact:true}).selectOption({index:7})
  await waitFrame(0)
  await seek(232)
  await p.locator('.timing-box summary').click()
  await p.screenshot({path:process.argv[2]+'/sync-7.png',fullPage:true})
  await p.getByLabel('微调 observation.images.left_hand').fill('9')
  await p.waitForFunction(()=>document.querySelectorAll('.st-cams canvas')[1].dataset.source>=241)
  await audit(cap.episodes[7])
  await p.getByLabel('轨迹',{exact:true}).selectOption({index:14})
  await p.getByText(/映射帧数/).first().waitFor()
  assert.equal(await p.locator('.st-cams canvas').count(),0)
  assert.deepEqual(errors,[])
  console.log('PASS manual trim and broken episode guard')
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
