const {chromium}=require('playwright'),assert=require('node:assert/strict')
;(async()=>{
 const b=await chromium.launch()
 try {
  const p=await b.newPage({viewport:{width:1480,height:1040}})
  const errors=[]
  p.on('pageerror',e=>errors.push(e.message))
  p.on('response',r=>{if(r.status()>=400)errors.push(r.url()+' '+r.status())})
  p.setDefaultTimeout(15000)
  const url='http://127.0.0.1:7860/'
  const cat=await (await p.request.get(url+'api/v1/studio/catalog')).json()
  const captures=cat.captures.filter(c=>c.source==='mcap')
  assert.ok(captures.length)
  for(const cap of captures){
   assert.equal(cap.purpose,'unverified')
   await p.goto(url+'#studio')
   await p.reload()
   await p.locator('#st-queue tr').filter({hasText:cap.repo}).first().getByRole('button',{name:'审核',exact:true}).click()
   const check=async i=>p.waitForFunction(i=>{
    const c=[...document.querySelectorAll('.st-cams canvas')]
    return c.length===3 && c.every(v=>v.dataset.frame===String(i)&&v.dataset.source===String(i)&&Math.abs(v.dataset.pts*30-i)<.05)
   },i)
   await check(0)
   for(const i of [54,cap.episodes[0].length-1]){
    await p.locator('.st-range').evaluate((el,n)=>{
     Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,n)
     el.dispatchEvent(new Event('input',{bubbles:true}))
    },i)
    await check(i)
   }
   console.log(cap.repo,'PASS',cap.episodes[0].length)
  }
  assert.deepEqual(errors,[])
 } finally {await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
